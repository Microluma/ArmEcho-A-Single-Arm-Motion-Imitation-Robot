"""Realtime paced replay bench for the Phase 9 posture engine (RT-02).

Drives `PostureEngine` (RT-01) with the archived session's original timestamps
at a configurable pacing speed, optionally injecting arrival jitter and drop
frames, and records per-frame queue wait, frame age and stage timings into a
`latency_summary.json`.  No camera, MediaPipe or ROS is started, so this measures
the engine + queue segment of the pipeline only; MediaPipe inference is quoted
from the Phase 9 README (Pose Landmarker Lite on CPU: 10.6 ms P50 / 17.2 ms P95)
as a separate reference field.

Run from software:
    /usr/bin/python3 Phase9_Arm_Retargeting/scripts/realtime_bench.py --speed 1.0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter, sleep
import numpy as np

from human_arm import read_frames
from realtime_engine import PostureEngine
from roll_filter import add_roll_filter_arguments, roll_filter_kwargs_from_args

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_SESSION = PROJECT / "assets/local_validation_01_gate"
TARGET_HZ = 20.0
TARGET_P95_MS = 150.0
INFERENCE_REFERENCE_MS = {"p50_ms": 10.6, "p95_ms": 17.2,
                          "source": "Phase9_Arm_Retargeting/README.md (Pose Landmarker Lite, CPU)"}


def summarize_ms(values):
    values = np.asarray(list(values), dtype=float)
    if not len(values):
        return {"n": 0}
    return {"n": int(len(values)), "median_ms": float(np.median(values)),
            "p95_ms": float(np.percentile(values, 95)), "max_ms": float(values.max()),
            "mean_ms": float(values.mean())}


def angular_error_deg(a, b):
    cross = np.linalg.norm(np.cross(a, b), axis=-1)
    dot = (a * b).sum(axis=-1)
    return np.rad2deg(np.arctan2(cross, dot))


def estimate_tracking_lag(robot_dirs, human_dirs, times, *, max_lag_s=0.5):
    """Time shift (ms) at which robot directions best match earlier human directions.

    Positive lag means the robot output trails the human input by that many ms.
    Directions are (N, 2, 3) unit vectors in the same frame; non-finite rows are
    ignored.  The score is the median per-frame mean angular error over the two
    arm segments; ties prefer the smaller absolute shift.
    """
    robot = np.asarray(robot_dirs, dtype=float)
    human = np.asarray(human_dirs, dtype=float)
    times = np.asarray(times, dtype=float)
    valid = (np.isfinite(robot).all(axis=(1, 2)) & np.isfinite(human).all(axis=(1, 2))
             & (times > 0))
    if valid.sum() < 3:
        return {"best_lag_ms": None, "error_at_best_deg": None, "error_at_zero_deg": None,
                "pairs": int(valid.sum())}
    dt = float(np.median(np.diff(times[times > 0]))) if len(times) > 2 else 1. / 30.
    max_shift = max(1, int(round(max_lag_s / dt)))
    scored = []
    for shift in range(-max_shift, max_shift + 1):
        if shift >= 0:
            r = robot[shift:]
            h = human[:len(human) - shift]
            mask = valid[shift:] & valid[:len(human) - shift]
        else:
            k = -shift
            r = robot[:len(robot) - k]
            h = human[k:]
            mask = valid[:len(valid) - k] & valid[k:]
        if mask.sum() < 3:
            continue
        error = angular_error_deg(r[mask], h[mask]).mean(axis=1)
        scored.append((float(np.median(error)), shift))
    if not scored:
        return {"best_lag_ms": None, "error_at_best_deg": None, "error_at_zero_deg": None,
                "pairs": int(valid.sum())}
    best_error, best_shift = min(scored, key=lambda item: (round(item[0], 9), abs(item[1])))
    zero = next((error for error, shift in scored if shift == 0), None)
    return {"best_lag_ms": float(best_shift * dt * 1000.), "error_at_best_deg": best_error,
            "error_at_zero_deg": zero, "pairs": int(valid.sum()),
            "grid_dt_ms": float(dt * 1000.)}


def _resolve_image_scale(session, image_scale):
    if image_scale is not None:
        return np.asarray(image_scale, dtype=np.float32)
    try:
        from analyze_validation_session import image_scale as read_scale
        return read_scale(Path(session))
    except Exception:
        return None


def run_bench(session, *, image_scale=None, speed=1.0, jitter_ms=0.0, drop_rate=0.0,
              max_frames=None, seed=0, engine=None, engine_kwargs=None, archive=True,
              now=perf_counter, snooze=sleep):
    """Paced replay of one archived session; returns the latency summary dict."""
    session = Path(session)
    if speed <= 0:
        raise ValueError("speed must be positive")
    with (session / "pose_frames.jsonl").open(encoding="utf-8") as stream:
        frames = list(read_frames(stream))
    if max_frames is not None:
        frames = frames[:max_frames]
    if not frames:
        raise ValueError("session has no frames")
    scale = _resolve_image_scale(session, image_scale)
    timings = []
    if engine is None:
        engine = PostureEngine(image_scale=scale, timing=timings, **dict(engine_kwargs or {}))
    elif engine.timing is None:
        engine.timing = timings
    else:
        timings = engine.timing
    rng = np.random.default_rng(seed)
    first_ms = frames[0]["source_time_ms"]
    start_wall = now()
    prev_arrival = 0.
    dropped = 0
    queue_wait_ms, frame_age_ms, output_times = [], [], []
    results = []
    last_end = start_wall

    for frame in frames:
        t = frame["source_time_ms"] / 1000.
        scheduled = (frame["source_time_ms"] - first_ms) / 1000. / speed
        jitter = float(rng.normal(0., jitter_ms / 1000., 1)[0]) if jitter_ms > 0 else 0.
        arrival = max(prev_arrival, scheduled + jitter, 0.)
        prev_arrival = arrival
        deadline = start_wall + arrival
        remaining = deadline - now()
        if remaining > 0:
            snooze(remaining)
        if drop_rate > 0 and rng.random() < drop_rate:
            dropped += 1
            continue
        process_start = now()
        result = engine.step(frame, frame, t)
        process_end = now()
        queue_wait_ms.append(max(0., (process_start - deadline) * 1000.))
        frame_age_ms.append((process_end - deadline) * 1000.)
        output_times.append(process_end - start_wall)
        results.append(result)
        last_end = process_end

    wall_span = max(1e-9, last_end - start_wall)
    achieved_hz = len(results) / wall_span
    stage_keys = ("gate_ms", "roll_ms", "calibrate_ms", "filter_ms", "solve_ms", "total_ms")
    stages = {key[:-3]: summarize_ms(item[key] for item in timings) for key in stage_keys}
    age = summarize_ms(frame_age_ms)
    wait = summarize_ms(queue_wait_ms)
    summary = {
        "session": str(session.resolve()), "speed": speed, "frames": len(frames),
        "processed": len(results), "dropped": dropped,
        "jitter_ms": jitter_ms, "drop_rate": drop_rate, "seed": seed,
        "image_scale": None if scale is None else [float(x) for x in scale],
        "pacing": {"wall_span_s": wall_span, "scheduled_span_s":
                   (frames[-1]["source_time_ms"] - first_ms) / 1000. / speed,
                   "achieved_hz": achieved_hz,
                   "output_interval_ms": summarize_ms(np.diff(output_times) * 1000.),
                   "queue_wait_ms": wait, "frame_age_ms": age},
        "stages_ms": stages,
        "budget": {"target_hz": TARGET_HZ, "target_p95_ms": TARGET_P95_MS,
                   "meets_target_rate": bool(achieved_hz >= TARGET_HZ),
                   "meets_target_p95_engine_only": bool(age.get("p95_ms", float("inf")) <= TARGET_P95_MS),
                   "scope": "engine + replay queue only; excludes camera capture, MediaPipe and ROS/RViz"},
        "inference_reference": INFERENCE_REFERENCE_MS,
        "engine": {"calibrated": engine.calibrated, "calibration": engine.calibration,
                   "roll_filter": engine.roll_filter.describe(),
                   "solver_failed_frames": engine.solver_failed_frames},
    }

    summary["archive_parity"] = {"available": False}
    if archive and max_frames is None:
        npz = session / "local_tcp_preview.npz"
        if npz.is_file() and scale is not None:
            with np.load(npz) as data:
                q_ref = data["position_preview_rad"]
                status_ref = data["status"]
            status = np.array([result["status"] for result in results])
            if len(q_ref) == len(results):
                mask = status_ref == "tracking"
                diffs = [float(np.max(np.abs(result["q_rad"] - q_ref[i])))
                         for i, result in enumerate(results) if mask[i] and result["q_rad"] is not None]
                summary["archive_parity"] = {
                    "available": True, "status_matches": bool((status == status_ref).all()),
                    "max_joint_diff_deg": float(np.rad2deg(max(diffs))) if diffs else None}

    robot_dirs = np.full((len(results), 2, 3), np.nan)
    human_dirs = np.full((len(results), 2, 3), np.nan)
    for i, result in enumerate(results):
        if result["status"] == "tracking" and result["q_rad"] is not None and result["target"] is not None:
            robot_dirs[i] = engine.shape.tcp_and_segments(result["q_rad"])[1]
            human_dirs[i] = result["target"]
    times = np.array([result["time_s"] for result in results])
    summary["tracking_lag"] = estimate_tracking_lag(robot_dirs, human_dirs, times)
    summary["tracking_lag"]["note"] = "positive lag = robot trails human; off-line engine only"
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", nargs="?", type=Path, default=DEFAULT_SESSION)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--jitter-ms", type=float, default=0.0)
    parser.add_argument("--drop-rate", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--image-scale", nargs=2, type=float, default=None,
                        metavar=("W", "H"), help="override capture pixel size for the 2D wrist gate")
    add_roll_filter_arguments(parser)
    parser.add_argument("--out", type=Path, default=None, help="write JSON summary here")
    args = parser.parse_args()
    if not 0. <= args.drop_rate < 1.:
        parser.error("drop-rate must be in [0, 1)")
    if args.jitter_ms < 0:
        parser.error("jitter-ms must be nonnegative")
    summary = run_bench(args.session, image_scale=args.image_scale, speed=args.speed,
                        jitter_ms=args.jitter_ms, drop_rate=args.drop_rate,
                        max_frames=args.max_frames, seed=args.seed,
                        engine_kwargs=roll_filter_kwargs_from_args(args))
    text = json.dumps(summary, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
