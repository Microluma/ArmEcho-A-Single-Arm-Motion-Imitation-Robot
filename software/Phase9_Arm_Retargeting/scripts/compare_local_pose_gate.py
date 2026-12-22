"""Offline A/B replay of a short torso cache and an independent wrist visibility check."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from analyze_validation_session import CONFIDENCE, measurements, read_session
from human_arm import read_frames
from pose_gate import (MAX_CACHE_S, MAX_PALM_DISTANCE, MAX_SHOULDER_DRIFT_DEG,
                       new_signals)

# Hand-reviewed inclusive core ranges. Ambiguous onset/release frames are excluded.
REVIEWED_COVERS = ((1099, 1109), (1155, 1161), (1206, 1211))


def starts(mask):
    return np.flatnonzero(mask & ~np.r_[False, mask[:-1]])


def pause_stats(stages, status, wrist, signal, displacement_scale):
    # Exclude initialization and the intentionally prompted occlusion segment.
    valid = status == "tracking"
    ordinary = (stages != "occlusion") & (status != "calibrating")
    if valid.any():
        ordinary[:np.flatnonzero(valid)[0]] = False
    bad = ordinary & ~valid
    hand_blocked = np.isin(wrist, ["wrist_low_confidence", "wrist_overlap", "wrist_reacquiring"])
    core = np.zeros(len(status), dtype=bool)
    episode_counts = []
    for begin, end in REVIEWED_COVERS:
        core[begin:end+1] = True
        episode_counts.append({"first_frame": begin, "last_frame": end,
                               "leaked_valid_frames": int(valid[begin:end+1].sum()),
                               "wrist_flagged_frames": int(hand_blocked[begin:end+1].sum()),
                               "total_frames": end - begin + 1})
    recovery = []
    for i in starts(valid)[1:]:
        previous = np.flatnonzero(valid[:i])
        j = previous[-1]
        jump = np.linalg.norm(signal[i] - signal[j]) * 1000 * displacement_scale
        recovery.append({"frame_id": int(i), "jump_mm": float(jump)})
    jumps = [d["jump_mm"] for d in recovery]
    return {
        "ordinary_pause_frames": int(bad.sum()),
        "ordinary_pause_episodes": len(starts(bad)),
        "reviewed_core_total": int(core.sum()),
        "reviewed_core_missed_frames": int((core & valid).sum()),
        "reviewed_core_wrist_flagged": int((core & hand_blocked).sum()),
        "reviewed_cover_details": episode_counts,
        "effective_target_recoveries": len(recovery),
        "recovery_jump_p95_mm": float(np.percentile(jumps, 95)) if jumps else None,
        "recovery_jump_max_mm": float(max(jumps)) if jumps else None,
        "recovery": recovery,
    }


def plot(out, t, stages, old, new, states, torso, wrist):
    fig, ax = plt.subplots(4, 1, figsize=(12, 8), sharex=True, layout="constrained")
    for i, label in enumerate(("Right", "Forward", "Up")):
        ax[i].plot(t, old[:, i] * 1000, color="#6d79a0", lw=.9, ls="--", label="Baseline")
        ax[i].plot(t, new[:, i] * 1000, color="#168168", lw=1.1, label="Torso cache + wrist gate")
        ax[i].set_ylabel(f"{label} (mm)")
        ax[i].grid(alpha=.18)
    ax[0].legend(ncol=2)
    for y, (mask, color) in enumerate(((states[0] != "tracking", "#7c87a3"), (states[1] != "tracking", "#267f70"),
                                       (torso == "torso_cached", "#c78c32"), (wrist != "visible", "#b74f42"))):
        ax[3].fill_between(t, y, y+.60, where=mask, step="mid", color=color)
    ax[3].set(yticks=np.arange(4)+.3, yticklabels=["Old hold", "New hold", "Cached torso", "Wrist gate"],
              xlabel="Source video time (s)")
    for a in ax:
        for i in starts(np.r_[True, stages[1:] != stages[:-1]]):
            a.axvline(t[i], color="#9daab4", lw=.65)
        for begin, end in REVIEWED_COVERS:
            a.axvspan(t[begin], t[end], color="#bf735f", alpha=.13)
    fig.savefig(out, dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    session = parser.parse_args().session
    out = session / "hip_recovery"
    frames, t, stages = read_session(session)
    with (out / "pose_hints.jsonl").open() as f:
        hints = list(read_frames(f))
    for frame, hint in zip(frames, hints, strict=True):
        if frame["source_time_ms"] != hint["source_time_ms"]:
            raise RuntimeError("Hand hints and original timestamps differ")
        for name, value in frame["landmarks"].items():
            np.testing.assert_allclose(hint["landmarks"][name]["xyz_m"], value["xyz_m"], atol=1e-6, rtol=0)
    video = cv2.VideoCapture(str(session / "original.avi"))
    scale = np.array([video.get(cv2.CAP_PROP_FRAME_WIDTH), video.get(cv2.CAP_PROP_FRAME_HEIGHT)], dtype=np.float32)
    video.release()
    if np.any(scale <= 0):
        raise RuntimeError("Could not read the camera image size")
    old, _, confidence, old_status = measurements(frames)
    new, new_status, torso, wrist, _ = new_signals(frames, hints, t, scale)
    settings_path = Path(__file__).resolve().parents[1] / "config/position_preview.yaml"
    displacement_scale = yaml.safe_load(settings_path.read_text())["displacement_scale"]
    stats = {
        "baseline": pause_stats(stages, old_status, np.full(len(t), "visible"), old, displacement_scale),
        "updated": pause_stats(stages, new_status, wrist, new, displacement_scale),
        "cache_budget_s": MAX_CACHE_S, "torso_cache_frames": int((torso == "torso_cached").sum()),
        "max_shoulder_rotation_deg": MAX_SHOULDER_DRIFT_DEG, "image_hand_margin_in_shoulder_widths": MAX_PALM_DISTANCE,
        "new_status_counts": dict(Counter(new_status.tolist())),
    }
    (out / "gate_comparison.json").write_text(json.dumps(stats, indent=2) + "\n")
    with (out / "wrist_xyz.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("frame_id", "time_s", "stage", "status", "right_m", "forward_m", "up_m", "wrist_confidence",
                         "torso_source", "wrist_gate"))
        for i, xyz in enumerate(new):
            writer.writerow((i, t[i], stages[i], new_status[i], *[x if np.isfinite(x) else "" for x in xyz],
                             confidence[i], torso[i], wrist[i]))
    plot(out / "gate_comparison.png", t, stages, old, new, (old_status, new_status), torso, wrist)
    for key in ("baseline", "updated"):
        print(key, json.dumps({k: v for k, v in stats[key].items() if k != "recovery"}))
    print("total cache frames", stats["torso_cache_frames"], "states", stats["new_status_counts"])


if __name__ == "__main__":
    main()
