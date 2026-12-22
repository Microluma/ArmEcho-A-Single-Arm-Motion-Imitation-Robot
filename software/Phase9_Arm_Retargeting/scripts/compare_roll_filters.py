"""Compare J5 forearm-roll filters on the archived validation session (RT-05).

Runs the incremental `PostureEngine` once per filter variant (baseline 3 Hz
low-pass plus a One-Euro parameter grid) on `local_validation_01_gate` and
reports the roll metrics used for the RT-05 acceptance:

  * roll error against the human forearm-roll delta (median / P95 / max),
  * best time shift (positive = robot trails human) and error at that shift,
  * J5 frame-to-frame motion (jitter) overall and on the still segment,
  * J5 saturation frames / peak rate and similarity S_roll / S_full.

Run from software:
    /usr/bin/python3 Phase9_Arm_Retargeting/scripts/compare_roll_filters.py

The archived capture is 1280x720 (no original.avi needed when --image-scale is
given explicitly; pass 0 0 when the video is present and should be probed).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
for _entry in (PROJECT / "scripts", PROJECT.parent, PROJECT.parent / "Phase8_Workspace_Analysis/scripts"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

from human_arm import read_frames  # noqa: E402
from posture_follow_preview import (angular_deg, robot_hand_roll, similarity_summary,  # noqa: E402
                                    wrap_deg)
from realtime_engine import PostureEngine  # noqa: E402
from roll_filter import ONE_EURO_DEFAULTS  # noqa: E402

DEFAULT_SESSION = PROJECT / "assets/local_validation_01_gate"
DEFAULT_IMAGE_SCALE = (1280., 720.)
RATE_LIMIT_DEG_S = 400.

VARIANTS = [
    ("fixed3 baseline", "fixed", None),
    ("one_euro default", "one_euro", dict(ONE_EURO_DEFAULTS)),
    ("one_euro 1.5/0.15/8", "one_euro", {"min_cutoff_hz": 1.5, "beta": 0.15,
                                         "d_cutoff_hz": 1.0, "max_cutoff_hz": 8.0}),
    ("one_euro 1.5/0.15/none", "one_euro", {"min_cutoff_hz": 1.5, "beta": 0.15,
                                            "d_cutoff_hz": 1.0, "max_cutoff_hz": None}),
    ("one_euro 3.0/0.15/12", "one_euro", {"min_cutoff_hz": 3.0, "beta": 0.15,
                                          "d_cutoff_hz": 1.0, "max_cutoff_hz": 12.0}),
    ("one_euro 3.0/0.20/none", "one_euro", {"min_cutoff_hz": 3.0, "beta": 0.2,
                                            "d_cutoff_hz": 1.0, "max_cutoff_hz": None}),
    ("one_euro 1.5/0.20/8", "one_euro", {"min_cutoff_hz": 1.5, "beta": 0.2,
                                         "d_cutoff_hz": 1.0, "max_cutoff_hz": 8.0}),
    ("one_euro 0.8/0.15/12", "one_euro", {"min_cutoff_hz": 0.8, "beta": 0.15,
                                          "d_cutoff_hz": 1.0, "max_cutoff_hz": 12.0}),
    ("one_euro 0.8/0.20/8", "one_euro", {"min_cutoff_hz": 0.8, "beta": 0.2,
                                         "d_cutoff_hz": 1.0, "max_cutoff_hz": 8.0}),
    ("one_euro 1.5/0.10/12", "one_euro", {"min_cutoff_hz": 1.5, "beta": 0.1,
                                          "d_cutoff_hz": 1.0, "max_cutoff_hz": 12.0}),
    ("one_euro 3.0/0.10/12", "one_euro", {"min_cutoff_hz": 3.0, "beta": 0.1,
                                          "d_cutoff_hz": 1.0, "max_cutoff_hz": 12.0}),
    ("one_euro 2.0/0.15/12", "one_euro", {"min_cutoff_hz": 2.0, "beta": 0.15,
                                          "d_cutoff_hz": 1.0, "max_cutoff_hz": 12.0}),
]


def estimate_roll_lag(robot_delta, human_delta, valid, times, max_lag_s=0.5):
    """Best time shift (ms) for the roll channel; positive = robot trails human."""
    valid = np.asarray(valid, dtype=bool)
    if valid.sum() < 3:
        return {"best_lag_ms": None, "error_at_best_deg": None, "error_at_zero_deg": None}
    dt = float(np.median(np.diff(times))) if len(times) > 2 else 1. / 30.
    max_shift = max(1, int(round(max_lag_s / dt)))
    scored = []
    for shift in range(-max_shift, max_shift + 1):
        if shift >= 0:
            r, h = robot_delta[shift:], human_delta[:len(human_delta) - shift]
            mask = valid[shift:] & valid[:len(valid) - shift]
        else:
            k = -shift
            r, h = robot_delta[:len(robot_delta) - k], human_delta[k:]
            mask = valid[:len(valid) - k] & valid[k:]
        if mask.sum() < 3:
            continue
        error = np.abs(wrap_deg(r[mask] - h[mask]))
        scored.append((float(np.median(error)), shift))
    if not scored:
        return {"best_lag_ms": None, "error_at_best_deg": None, "error_at_zero_deg": None}
    best_error, best_shift = min(scored, key=lambda item: (round(item[0], 9), abs(item[1])))
    zero = next((error for error, shift in scored if shift == 0), None)
    return {"best_lag_ms": float(best_shift * dt * 1000.), "error_at_best_deg": best_error,
            "error_at_zero_deg": zero, "grid_dt_ms": float(dt * 1000.)}


def evaluate_session(session, frames, image_scale, *, roll_filter, roll_filter_params=None,
                     rate_limit_deg_s=RATE_LIMIT_DEG_S):
    engine = PostureEngine(image_scale=image_scale, roll_filter=roll_filter,
                           roll_filter_params=roll_filter_params)
    results = [engine.step(frame, frame, frame["source_time_ms"] / 1000.)
               for frame in frames]
    count = len(results)
    times = np.array([result["time_s"] for result in results])
    status = np.array([result["status"] for result in results])
    q = np.array([np.full(5, np.nan) if result["q_rad"] is None else result["q_rad"]
                  for result in results])
    delta = np.array([np.nan if result["roll_delta_deg"] is None else result["roll_delta_deg"]
                      for result in results])
    q5 = np.rad2deg(q[:, 4])
    tracking = (status == "tracking") & np.isfinite(q5)
    roll_ok = tracking & np.isfinite(delta)

    robot_roll = np.full(count, np.nan)
    for i, result in enumerate(results):
        if result["q_rad"] is not None:
            robot_roll[i] = robot_hand_roll(engine.shape, engine.model, result["q_rad"])
    reference = robot_hand_roll(engine.shape, engine.model, engine.q0)
    robot_delta = wrap_deg(robot_roll - reference)
    roll_error = np.abs(wrap_deg(robot_delta[roll_ok] - delta[roll_ok])) if roll_ok.any() else np.array([])

    pairs = tracking[:-1] & tracking[1:]
    frame_steps = np.abs(np.diff(q5))[pairs]
    dt = np.diff(times)[pairs]
    still_pairs = pairs & (times[:-1] < 5.0) & (times[1:] < 5.0)
    still_steps = np.abs(np.diff(q5))[still_pairs]
    jerk = np.abs(np.diff(q5[tracking], n=2)) if tracking.sum() > 2 else np.array([0.])
    # Engine semantics: the J5 rate window is applied on every tracking frame,
    # with dt taken from the previous frame regardless of its status.
    step_limited = 0
    for i in range(1, count):
        if status[i] == "tracking" and np.isfinite(q5[i]) and np.isfinite(q5[i - 1]):
            limit = rate_limit_deg_s * (times[i] - times[i - 1])
            if np.isclose(abs(q5[i] - q5[i - 1]), limit, atol=1e-6, rtol=0):
                step_limited += 1

    # Arm-shape similarity from the same run (J1-J4 are independent of roll).
    robot_dirs = np.array([engine.shape.tcp_and_segments(qi)[1] for qi in q[tracking]])
    targets = np.array([result["target"] for result in results
                        if result["status"] == "tracking" and result["q_rad"] is not None
                        and result["target"] is not None], dtype=float)
    upper_error = angular_deg(robot_dirs[:, 0], targets[:, 0])
    forearm_error = angular_deg(robot_dirs[:, 1], targets[:, 1])
    flex_h = np.rad2deg(np.arccos(np.clip((targets[:, 0] * targets[:, 1]).sum(-1), -1, 1)))
    flex_r = np.rad2deg(np.arccos(np.clip((robot_dirs[:, 0] * robot_dirs[:, 1]).sum(-1), -1, 1)))
    similarity = similarity_summary(upper_error, forearm_error, np.abs(flex_h - flex_r),
                                    roll_error if roll_ok.any() else None)
    lag = estimate_roll_lag(robot_delta, delta, roll_ok, times)

    return {
        "roll_filter": engine.roll_filter.describe(),
        "roll_filter_params": roll_filter_params,
        "frames": count, "tracking_frames": int(tracking.sum()),
        "roll_frames": int(roll_ok.sum()),
        "roll_error_deg": {
            "median": float(np.median(roll_error)) if len(roll_error) else None,
            "p95": float(np.percentile(roll_error, 95)) if len(roll_error) else None,
            "max": float(roll_error.max()) if len(roll_error) else None,
        },
        "roll_lag": lag,
        "jitter_deg": {
            "frame_step_median": float(np.median(frame_steps)) if len(frame_steps) else None,
            "frame_step_p95": float(np.percentile(frame_steps, 95)) if len(frame_steps) else None,
            "frame_step_max": float(frame_steps.max()) if len(frame_steps) else None,
            "still_step_median": float(np.median(still_steps)) if len(still_steps) else None,
            "still_step_p95": float(np.percentile(still_steps, 95)) if len(still_steps) else None,
            "second_diff_p95": float(np.percentile(jerk, 95)) if len(jerk) else None,
        },
        "j5": {
            "step_limited_frames": int(step_limited),
            "peak_rate_deg_s": float((frame_steps / dt).max()) if len(dt) else 0.,
            "range_deg": [float(np.nanmin(q5)), float(np.nanmax(q5))],
        },
        "similarity": similarity,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session", nargs="?", type=Path, default=DEFAULT_SESSION)
    parser.add_argument("--image-scale", nargs=2, type=float, default=DEFAULT_IMAGE_SCALE,
                        metavar=("W", "H"), help="capture pixel size (default 1280 720)")
    parser.add_argument("--out", type=Path, default=None, help="write the raw metrics JSON here")
    parser.add_argument("--label", action="append", default=None,
                        help="only run variants whose label contains this text (repeatable)")
    args = parser.parse_args()
    session = args.session
    path = session / "pose_frames.jsonl"
    if not path.is_file():
        parser.error(f"missing {path}")
    with path.open(encoding="utf-8") as stream:
        frames = list(read_frames(stream))
    image_scale = np.asarray(args.image_scale, dtype=np.float32)
    variants = VARIANTS
    if args.label:
        variants = [item for item in VARIANTS
                    if any(token in item[0] for token in args.label)]
    rows = []
    for label, mode, params in variants:
        row = evaluate_session(session, frames, image_scale, roll_filter=mode,
                               roll_filter_params=params)
        row["label"] = label
        rows.append(row)
        err, lag, jitter, j5, sim = (row["roll_error_deg"], row["roll_lag"], row["jitter_deg"],
                                     row["j5"], row["similarity"])
        print(f"{label:26s} med={err['median']:5.2f} p95={err['p95']:5.2f} max={err['max']:5.2f} "
              f"lag={lag['best_lag_ms']:5.0f}ms best={lag['error_at_best_deg']:4.2f} "
              f"step_med={jitter['frame_step_median']:.2f} step_p95={jitter['frame_step_p95']:.2f} "
              f"still_p95={jitter['still_step_p95']:.2f} j5_lim={j5['step_limited_frames']:2d} "
              f"S_roll={sim['roll']:.4f} S_full={sim['full']:.5f}", flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"session": str(session.resolve()), "rows": rows},
                                       indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
