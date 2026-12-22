"""Review guided camera recordings and flag candidates in the wrist signal."""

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

from human_arm import DiagnosticPreview, EDGES, measure_arm, read_frames
from pose_gate import (CLEAN_FRAMES, MAX_CACHE_S, MAX_PALM_DISTANCE, MAX_SHOULDER_DRIFT_DEG,
                       has_hand_hints, track_signals)

CONFIDENCE = .60
ARM = ("right_shoulder", "right_elbow", "right_wrist")
CUES = {"still": "Still", "lateral": "Right / left", "vertical": "Up / down",
        "depth": "Forward / back", "circles": "Continuous arm circles", "occlusion": "Short occlusion"}


def read_session(folder):
    with (folder / "pose_frames.jsonl").open(encoding="utf-8") as f:
        frames = list(read_frames(f))
    meta = json.loads((folder / "capture.json").read_text())
    t_ms = np.array([frame["source_time_ms"] for frame in frames])
    np.testing.assert_array_equal(t_ms, meta["frame_time_ms"])
    t = t_ms / 1000
    stages = np.full(len(t), "", dtype="<U16")
    for stage in meta["stages"]:
        selected = (t >= stage["start_s"]) & (t < stage["end_s"])
        if np.any(stages[selected] != ""):
            raise ValueError("Capture stages overlap")
        stages[selected] = stage["id"]
    if np.any(stages == ""):
        raise ValueError("A frame is outside the capture stages")
    return frames, t, stages


def measurements(frames):
    signal = np.full((len(frames), 3), np.nan)
    lengths = np.full((len(frames), 2), np.nan)
    quality, status = [], []
    neutral = DiagnosticPreview(12)
    for i, frame in enumerate(frames):
        arm = measure_arm(frame, "right", CONFIDENCE)
        obs = neutral.update(arm)
        status.append(obs["status"])
        wrist = frame["landmarks"].get("right_wrist")
        quality.append(min(wrist["presence"], wrist["visibility"]) if wrist else 0.)
        if obs["status"] == "tracking":
            signal[i] = obs["displacement_m"]
            p = arm["points_body_m"]
            lengths[i] = [np.linalg.norm(p[b] - p[a]) for a, b in zip(ARM[:-1], ARM[1:], strict=True)]
    return signal, lengths, np.array(quality), np.array(status)


def find_hints(folder, frames):
    """Use session-level 2D hand hints when present, else the session frames themselves."""
    candidate = folder / "hip_recovery/pose_hints.jsonl"
    if not candidate.is_file():
        return frames, "session_frames"
    with candidate.open(encoding="utf-8") as stream:
        hints = list(read_frames(stream))
    if len(hints) != len(frames) or any(
            hint["source_time_ms"] != frame["source_time_ms"]
            for hint, frame in zip(hints, frames, strict=True)):
        raise ValueError("pose_hints.jsonl does not match the session frames")
    return hints, "hip_recovery/pose_hints.jsonl"


def archived_image_size(folder):
    """Frame size recorded in capture.json or preview_summary.json, if valid."""
    for name in ("capture.json", "preview_summary.json"):
        path = folder / name
        if not path.is_file():
            continue
        try:
            value = json.loads(path.read_text()).get("image_size")
            size = np.asarray(value, dtype=np.float32)
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            continue
        if size.shape == (2,) and np.isfinite(size).all() and np.all(size > 0):
            return size
    return None


def image_scale(folder, hints=None):
    """Capture image size for the 2D palm-overlap test, or None when unavailable.

    Prefer the source video when present, then the size recorded in
    capture.json / preview_summary.json.  When neither is available and the
    hints carry 2D hand detail, raise instead of silently disabling the wrist
    overlap gate and producing a different set of metrics.
    """
    folder = Path(folder)
    video = cv2.VideoCapture(str(folder / "original.avi"))
    if video.isOpened():
        scale = np.array([video.get(cv2.CAP_PROP_FRAME_WIDTH), video.get(cv2.CAP_PROP_FRAME_HEIGHT)],
                         dtype=np.float32)
        video.release()
        if np.all(scale > 0):
            return scale
    else:
        video.release()
    archived = archived_image_size(folder)
    if archived is not None:
        return archived
    if hints is not None and has_hand_hints(hints):
        raise RuntimeError(
            f"Cannot determine image size for {folder}: original.avi is missing and "
            "capture.json/preview_summary.json have no image_size. Restore the video or "
            "record image_size in capture.json; otherwise the 2D wrist-overlap gate would "
            "be silently disabled.")
    return None


def find_candidates(t, stages, signal, lengths, status):
    valid = status == "tracking"
    finite_pairs = valid[:-1] & valid[1:]
    resumes = np.flatnonzero(np.r_[False, ~valid[:-1]] & valid)
    resumes = [int(i) for i in resumes if status[i - 1] != "calibrating"]
    speeds = np.r_[np.nan, np.linalg.norm(np.diff(signal, axis=0), axis=1) / np.diff(t)]
    quiet = speeds[(stages == "still") & np.isfinite(speeds)]
    fast_limit = max(.50, 3 * np.percentile(quiet, 95)) if len(quiet) else .50
    arm_typical = np.nanmedian(lengths[stages == "still"], axis=0)
    if not np.isfinite(arm_typical).all():
        arm_typical = np.nanmedian(lengths, axis=0)
    ratios = np.abs(lengths - arm_typical) / arm_typical
    spikes, fast = [], []
    for i in range(1, len(t) - 1):
        if not np.all(valid[i - 1:i + 2]):
            continue
        before, centre, after = signal[i - 1:i + 2]
        chord = before + (after - before) * ((t[i] - t[i-1]) / (t[i+1] - t[i-1]))
        deviation = np.linalg.norm(chord - centre)
        returns = (centre - before) @ (after - centre) < 0
        if deviation >= .045 and returns:
            spikes.append({"frame_id": i, "time_s": float(t[i]), "stage": stages[i],
                           "deviation_mm": float(1000 * deviation),
                           "body_segment_outlier": bool(np.any(ratios[i] > .20))})
        if i >= 2 and np.all(finite_pairs[i-2:i+1]):
            top = np.diff(signal[i-2:i+2], axis=0)
            if (np.min(speeds[i-1:i+2]) >= fast_limit and
                    (top[:-1] * top[1:]).sum(axis=1).min() > 0):
                fast.append(i)
    return {"fast_threshold_m_s": float(fast_limit), "spike_candidates": spikes,
            "fast_sustained_frame_ids": fast, "recovery_frame_ids": resumes,
            "baseline_segment_length_m": arm_typical.tolist()}


def render_curves(out, t, stages, signal, status, quality, events):
    fig, axes = plt.subplots(4, 1, figsize=(13, 8.5), sharex=True, layout="constrained")
    for i, label in enumerate(("Right", "Forward", "Up")):
        axes[i].plot(t, signal[:, i] * 1000, color=("#4b77a0", "#24866c", "#ac692a")[i])
        axes[i].set_ylabel(f"{label} (mm)")
    axes[-1].plot(t, quality, color="#7753a0")
    axes[-1].axhline(CONFIDENCE, lw=1, ls="--", color="#7753a0")
    axes[-1].set(ylabel="Wrist confidence", ylim=(-.03, 1.05), xlabel="Capture clock (s)")
    boundaries = np.flatnonzero(np.r_[True, stages[1:] != stages[:-1]])
    for a, ax in enumerate(axes):
        ax.fill_between(t, 0, 1, where=(status != "tracking"), transform=ax.get_xaxis_transform(),
                        step="mid", alpha=.20, color="#979fa9")
        for b in boundaries:
            ax.axvline(t[b], color="#8692a0", lw=.7)
            if a == 0:
                ax.text(t[b]+.1, .96, CUES.get(stages[b], stages[b]), transform=ax.get_xaxis_transform(),
                        fontsize=8, va="top")
        for event in events["spike_candidates"]:
            ax.axvline(event["time_s"], color="#bc5143", lw=.65, alpha=.8)
        for i in events["recovery_frame_ids"]:
            ax.axvline(t[i], color="#149b77", lw=1.15, ls=":")
        ax.grid(alpha=.17)
    axes[0].set_title("Body-relative wrist · red: spike candidates · green dotted: reacquisition")
    fig.savefig(out, dpi=145)
    plt.close(fig)


def timeline(width, height, t, signal, stages):
    dark = np.full((height, width, 3), (27, 32, 38), dtype=np.uint8)
    x = np.rint(125 + t / t[-1] * (width - 143)).astype(int)
    palette = ((210, 174, 76), (132, 202, 66), (67, 178, 246))
    edges = np.flatnonzero(np.r_[True, stages[1:] != stages[:-1]])
    for i in edges:
        cv2.line(dark, (int(x[i]), 21), (int(x[i]), height - 9), (74, 86, 98), 1)
        cv2.putText(dark, CUES.get(stages[i], stages[i]), (int(x[i])+4, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, .36, (190, 199, 210), 1, cv2.LINE_AA)
    for axis, (label, ink) in enumerate(zip(("Right", "Forward", "Up"), palette, strict=True)):
        middle = 49 + 47 * axis
        cv2.line(dark, (125, middle), (width - 18, middle), (65, 76, 89), 1)
        cv2.putText(dark, label, (15, middle + 4), cv2.FONT_HERSHEY_SIMPLEX, .53, ink, 1, cv2.LINE_AA)
        values = signal[:, axis]
        valid = np.flatnonzero(np.isfinite(values[:-1]) & np.isfinite(values[1:]))
        scale = max(.05, np.nanmax(np.abs(values)))
        y = np.rint(middle - 19 * np.nan_to_num(values) / scale).astype(int)
        for i in valid:
            cv2.line(dark, (int(x[i]), int(y[i])), (int(x[i+1]), int(y[i+1])), ink, 1, cv2.LINE_AA)
    return dark, x


def render_overlay(folder, frames, t, stages, signal, status, events):
    capture = cv2.VideoCapture(str(folder / "original.avi"))
    if not capture.isOpened():
        raise RuntimeError("Cannot open the source recording")
    width, height = 640, 360
    rate = capture.get(cv2.CAP_PROP_FPS)
    timeline_height = 172
    background, cursor = timeline(width * 2, timeline_height, t, signal, stages)
    writer = cv2.VideoWriter(str(folder / "video_bone_comparison.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                             rate, (width * 2, height + 64 + timeline_height))
    if not writer.isOpened():
        capture.release()
        raise RuntimeError("Cannot create the diagnostic video")
    spikes = {x["frame_id"] for x in events["spike_candidates"]}
    fast = set(events["fast_sustained_frame_ids"])
    recovery = set(events["recovery_frame_ids"])
    try:
        for i, item in enumerate(frames):
            ok, image = capture.read()
            if not ok:
                raise RuntimeError(f"Source frame {i} not found")
            plain = cv2.resize(image, (width, height))
            overlay = plain.copy()
            coords = {k: (round(v["image_xy"][0] * width), round(v["image_xy"][1] * height))
                      for k, v in item["landmarks"].items() if "image_xy" in v and
                      min(v["visibility"], v["presence"]) >= CONFIDENCE}
            for a, b in EDGES:
                if a in coords and b in coords:
                    color = (255, 180, 35) if a in ARM and b in ARM else (180, 220, 220)
                    cv2.line(overlay, coords[a], coords[b], color, 3, cv2.LINE_AA)
            for loc in coords.values():
                cv2.circle(overlay, loc, 4, (85, 245, 255), -1, cv2.LINE_AA)
            if i in spikes:
                tag = "single-frame spike candidate"
            elif i in recovery:
                tag = "reacquisition"
            elif i in fast:
                tag = "sustained fast-motion candidate"
            else:
                tag = str(status[i])
            panel = np.full((height+64+timeline_height, width*2, 3), (27, 32, 38), dtype=np.uint8)
            panel[:height] = np.hstack([plain, overlay])
            caption = f"{t[i]:5.2f}s  |  {CUES.get(stages[i], stages[i])}  |  {tag}"
            cv2.putText(panel, caption, (18, height+38), cv2.FONT_HERSHEY_SIMPLEX, .73, (240,240,240), 1, cv2.LINE_AA)
            chart = background.copy()
            cv2.line(chart, (int(cursor[i]), 22), (int(cursor[i]), timeline_height - 2),
                     (235, 243, 252), 1, cv2.LINE_AA)
            panel[height+64:] = chart
            writer.write(panel)
    finally:
        capture.release()
        writer.release()


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("session", type=Path)
    args.add_argument("--legacy", action="store_true",
                      help="disable the torso cache and wrist gate to reproduce pre-gate output")
    parsed = args.parse_args()
    folder = parsed.session
    frames, t, stages = read_session(folder)
    if len(t) < 12:
        raise RuntimeError("Recording is too short for calibration")
    if parsed.legacy:
        signal, lengths, quality, status = measurements(frames)
        torso = wrist = np.full(len(t), "", dtype="<U24")
        hint_source = "legacy"
    else:
        hints, hint_source = find_hints(folder, frames)
        tracked = track_signals(frames, hints, t, image_scale(folder, hints))
        signal, status = tracked["signal"], tracked["status"]
        lengths, quality = tracked["lengths"], tracked["quality"]
        torso, wrist = tracked["torso"], tracked["wrist"]
    events = find_candidates(t, stages, signal, lengths, status)
    events["frames"] = len(t)
    events["gate"] = {
        "enabled": not parsed.legacy, "hints": hint_source,
        "torso_cache_budget_s": MAX_CACHE_S,
        "torso_cache_max_shoulder_rotation_deg": MAX_SHOULDER_DRIFT_DEG,
        "wrist_palm_margin_shoulder_widths": MAX_PALM_DISTANCE,
        "wrist_reacquire_frames": CLEAN_FRAMES,
        "torso_cache_frames": int((torso == "torso_cached").sum()),
    }
    events["counts_by_stage"] = {stage: dict(Counter(status[stages == stage].tolist())) for stage in dict.fromkeys(stages)}
    (folder / "diagnostic_summary.json").write_text(json.dumps(events, indent=2, allow_nan=False) + "\n")
    with (folder / "wrist_xyz.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(("frame_id", "time_s", "stage", "status", "right_m", "forward_m", "up_m",
                      "wrist_confidence", "torso_source", "wrist_gate"))
        for i, row in enumerate(signal):
            out.writerow((i, t[i], stages[i], status[i], *[x if np.isfinite(x) else "" for x in row],
                          quality[i], torso[i], wrist[i]))
    render_curves(folder / "wrist_xyz.png", t, stages, signal, status, quality, events)
    render_overlay(folder, frames, t, stages, signal, status, events)
    print(json.dumps(events, indent=2))


if __name__ == "__main__":
    main()
