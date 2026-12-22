"""Automatic robustness regression over the archived worst-case pose streams (RT-09).

For each session directory under ``data/robustness/`` (``pose_frames.jsonl`` +
``meta.json``) the script replays the keypoints through ``PostureEngine`` and
reports:

  * latency: MediaPipe inference recorded at extraction, engine total, and a
    per-frame sum estimate (median / P95 / max, ms);
  * tracking continuity: tracking fraction, number of tracking segments,
    longest tracking run, status histogram;
  * recovery time after loss: every non-tracking gap between tracking frames
    (duration from last tracked frame to first re-acquired frame);
  * posture similarity S_upper / S_forearm / S_elbow / S_roll / S_full on
    tracking frames (same formula as the Phase 9 report).

    cd software
    /usr/bin/python3 Phase9_Arm_Retargeting/scripts/evaluate_robustness.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
PROJECT = SCRIPTS.parent
SOFTWARE = PROJECT.parent
for _entry in (SCRIPTS, SOFTWARE, SOFTWARE / "Phase8_Workspace_Analysis/scripts"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

from human_arm import read_frames  # noqa: E402
from posture_follow_preview import (angular_deg, robot_hand_roll, similarity_summary,  # noqa: E402
                                    wrap_deg)
from realtime_engine import PostureEngine  # noqa: E402

DEFAULT_ROOT = PROJECT / "data/robustness"
DEFAULT_OUT = DEFAULT_ROOT / "summary.json"


def summarize_ms(values):
    values = np.asarray([v for v in values if v is not None], dtype=float)
    if not len(values):
        return {"n": 0, "median_ms": None, "p95_ms": None, "max_ms": None}
    return {"n": int(len(values)), "median_ms": float(np.median(values)),
            "p95_ms": float(np.percentile(values, 95)), "max_ms": float(values.max())}


def continuity_metrics(times, statuses, calibrated):
    statuses = np.asarray(statuses, dtype=object)
    times = np.asarray(times, dtype=float)
    calibrated = np.asarray(calibrated, dtype=bool)
    tracking = calibrated & (statuses == "tracking")
    total = int(len(times))
    track_count = int(tracking.sum())
    counts = {}
    for status, count in zip(*np.unique(statuses.astype(str), return_counts=True)):
        counts[str(status)] = int(count)
    segments = []
    start = None
    for i, flag in enumerate(tracking):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            segments.append((start, i - 1))
            start = None
    if start is not None:
        segments.append((start, total - 1))
    longest_tracking = max((times[b] - times[a] for a, b in segments), default=0.0)
    first_index = int(np.flatnonzero(tracking)[0]) if track_count else None

    recovery = []
    longest_gap = 0.0
    i = 0
    while i < total:
        if tracking[i]:
            i += 1
            continue
        j = i
        while j < total and not tracking[j]:
            j += 1
        if i > 0 and j < total and tracking[i - 1] and tracking[j]:
            gap = float(times[j] - times[i - 1])
            recovery.append(gap)
            longest_gap = max(longest_gap, gap)
        i = j
    return {
        "frames": total,
        "tracking_frames": track_count,
        "tracking_fraction": float(track_count / total) if total else 0.0,
        "status_counts": counts,
        "tracking_segments": len(segments),
        "longest_tracking_s": float(longest_tracking),
        "first_tracking_time_s": float(times[first_index]) if first_index is not None else None,
        "recovery_count": len(recovery),
        "recovery_s": {
            "median": float(np.median(recovery)) if recovery else None,
            "p95": float(np.percentile(recovery, 95)) if recovery else None,
            "max": float(max(recovery)) if recovery else None,
        },
        "longest_gap_s": float(longest_gap) if recovery else 0.0,
    }


def similarity_metrics(engine, results):
    mask = np.array([bool(r["calibrated"]) and r["status"] == "tracking" and r["q_rad"] is not None
                     and r["target"] is not None for r in results])
    if mask.sum() < 3:
        return None
    idx = np.flatnonzero(mask)
    robot_dirs = []
    for i in idx:
        robot_dirs.append(engine.shape.tcp_and_segments(results[i]["q_rad"])[1])
    robot_dirs = np.asarray(robot_dirs)
    targets = np.asarray([results[i]["target"] for i in idx])
    upper_error = angular_deg(robot_dirs[:, 0], targets[:, 0])
    forearm_error = angular_deg(robot_dirs[:, 1], targets[:, 1])
    flex_h = np.rad2deg(np.arccos(np.clip((targets[:, 0] * targets[:, 1]).sum(-1), -1, 1)))
    flex_r = np.rad2deg(np.arccos(np.clip((robot_dirs[:, 0] * robot_dirs[:, 1]).sum(-1), -1, 1)))
    flex_error = np.abs(flex_h - flex_r)
    roll_errors = []
    if engine.q0 is not None:
        roll0 = robot_hand_roll(engine.shape, engine.model, engine.q0)
        for k, i in enumerate(idx):
            human = results[i]["roll_delta_deg"]
            if human is None or not np.isfinite(human):
                continue
            robot = wrap_deg(robot_hand_roll(engine.shape, engine.model, results[i]["q_rad"]) - roll0)
            roll_errors.append(abs(float(wrap_deg(robot - human))))
    block = similarity_summary(upper_error, forearm_error, flex_error,
                               np.asarray(roll_errors) if len(roll_errors) >= 3 else None)
    block["upper_error_median_deg"] = float(np.median(upper_error))
    block["forearm_error_median_deg"] = float(np.median(forearm_error))
    block["elbow_error_median_deg"] = float(np.median(flex_error))
    block["roll_error_median_deg"] = float(np.median(roll_errors)) if roll_errors else None
    block["frames"] = int(mask.sum())
    return block


def evaluate_session(session):
    session = Path(session)
    meta = json.loads((session / "meta.json").read_text(encoding="utf-8"))
    scale = np.asarray(meta.get("image_size", [1280., 720.]), dtype=np.float32)
    with (session / "pose_frames.jsonl").open(encoding="utf-8") as stream:
        frames = list(read_frames(stream))
    timings = []
    engine = PostureEngine(image_scale=scale, timing=timings)
    results = [engine.step(frame, frame, frame["source_time_ms"] / 1000.) for frame in frames]
    times = np.array([frame["source_time_ms"] for frame in frames]) / 1000.
    statuses = [result["status"] for result in results]
    calibrated = [result["calibrated"] for result in results]
    inference = [frame.get("inference_ms") for frame in frames]
    engine_ms = [item["total_ms"] for item in timings]
    combined = [a + b for a, b in zip(inference, engine_ms) if a is not None and b is not None]
    return {
        "variant": meta.get("variant", session.name),
        "description": meta.get("description", ""),
        "frames": len(frames),
        "image_size": [float(x) for x in scale],
        "latency_ms": {
            "inference": summarize_ms(inference),
            "engine": summarize_ms(engine_ms),
            "combined_estimate": summarize_ms(combined),
        },
        "continuity": continuity_metrics(times, statuses, calibrated),
        "solver_failed_frames": len(engine.solver_failed_frames),
        "similarity": similarity_metrics(engine, results),
    }


def evaluate(root=DEFAULT_ROOT):
    root = Path(root)
    sessions = sorted(path for path in root.iterdir()
                      if path.is_dir() and (path / "pose_frames.jsonl").is_file()
                      and (path / "meta.json").is_file())
    if not sessions:
        raise RuntimeError(f"no robustness sessions found under {root}")
    results = {}
    for session in sessions:
        results[session.name] = evaluate_session(session)
    return {"root": str(root), "sessions": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", nargs="?", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    summary = evaluate(args.root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                        encoding="utf-8")
    for name, block in summary["sessions"].items():
        cont = block["continuity"]
        sim = block["similarity"]
        print(f"{name:20s} track {cont['tracking_fraction']*100:5.1f}% first {cont['first_tracking_time_s']} "
              f"gaps {cont['recovery_count']} maxgap {cont['longest_gap_s']:.2f}s "
              f"S_full {None if sim is None else round(sim['full'], 4)} "
              f"latency {block['latency_ms']['combined_estimate']['median_ms']:.1f} ms")


if __name__ == "__main__":
    main()
