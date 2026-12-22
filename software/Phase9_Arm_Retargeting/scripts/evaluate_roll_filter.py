"""Compare the J5 forearm-roll filters on one recorded session (RT-05).

Baseline: fixed 3 Hz first-order low-pass (`mode="lowpass"`).
Candidate: causal One-Euro filter (`mode="one_euro"`, parameters from
posture_follow_preview: min_cutoff 1.5 Hz, beta 0.08, d_cutoff 1.0 Hz).

Both go through the same 400 deg/s J5 step window and are scored against the
raw human forearm-roll delta on the same 883 roll frames as the Phase 9 report:
  * roll error (median / P95 / max, deg),
  * J5 frame-to-frame step jitter (median / P95 / max, deg),
  * time-shift lag (ms, positive = robot trails the human target),
  * S_roll = mean(clip(1 - |error|/90 deg, 0, 1)) and the resulting S_full
    (the upper-arm / forearm / elbow direction components are identical for
    both filters and are taken from the archived preview_summary.json).

    /usr/bin/python3 Phase9_Arm_Retargeting/scripts/evaluate_roll_filter.py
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
from pose_gate import track_signals  # noqa: E402
from posture_follow_preview import (DEFAULT_RATE_DEG_S, ONE_EURO_BETA,  # noqa: E402
                                    ONE_EURO_D_CUTOFF_HZ, ONE_EURO_MIN_CUTOFF_HZ,
                                    ROLL_CUTOFF_HZ, filter_roll, roll_targets, wrap_deg)

DEFAULT_SESSION = PROJECT / "assets/local_validation_01_gate"
DEFAULT_OUT = PROJECT / "data/wrist_filter/one_euro_summary.json"
DEFAULT_IMAGE_SCALE = np.array([1280., 720.], dtype=np.float32)


def simulate_j5(signal, times, valid, rate_limit_deg_s=DEFAULT_RATE_DEG_S):
    """Apply the same step window as the engine (sign = +1 for this session)."""
    q = np.zeros(len(times))
    for i in range(len(times)):
        dt = times[i] - times[i - 1] if i else 0.
        step = np.deg2rad(rate_limit_deg_s * dt)
        if i > 0 and valid[i]:
            q[i] = np.clip(np.deg2rad(signal[i]), q[i - 1] - step, q[i - 1] + step)
        else:
            q[i] = q[i - 1] if i else 0.
    return np.rad2deg(q)


def time_shift_lag(robot_deg, human_deg, ok, times, max_lag_s=0.2, step_s=0.005):
    """Lag (ms) at which robot matches earlier human roll; positive = lagging."""
    grid = np.arange(times[0], times[-1], step_s)
    human = np.rad2deg(np.unwrap(np.deg2rad(np.where(ok, human_deg, 0.))))
    human = np.where(ok, human, np.nan)
    robot = np.rad2deg(np.unwrap(np.deg2rad(robot_deg)))
    human_grid = np.interp(grid, times[ok], human[ok])
    robot_grid = np.interp(grid, times[ok], robot[ok])
    best = None
    for shift in range(int(max_lag_s / step_s) + 1):
        a = robot_grid[shift:]
        b = human_grid[:len(human_grid) - shift] if shift else human_grid
        error = float(np.median(np.abs(a - b)))
        if best is None or error < best[0]:
            best = (error, shift * step_s * 1000.)
    return best[1]


def metrics(signal, times, valid, human_delta, similarity_reference=None):
    q = simulate_j5(signal, times, valid)
    ok = valid & np.isfinite(human_delta)
    error = np.abs(wrap_deg(q[ok] - human_delta[ok]))
    steps = np.abs(np.diff(q))
    s_roll = float(np.mean(np.clip(1. - error / 90., 0., 1.)))
    block = {
        "roll_error_deg": {"median": float(np.median(error)),
                           "p95": float(np.percentile(error, 95)),
                           "max": float(error.max())},
        "j5_step_jitter_deg": {"median": float(np.median(steps)),
                               "p95": float(np.percentile(steps, 95)),
                               "max": float(steps.max())},
        "time_shift_lag_ms": float(time_shift_lag(q, human_delta, ok, times)),
        "s_roll": s_roll,
        "j5_range_deg": [float(q.min()), float(q.max())],
        "frames": int(ok.sum()),
    }
    if similarity_reference is not None:
        arm = np.mean([similarity_reference["upper"], similarity_reference["forearm"],
                       similarity_reference["elbow"]])
        block["s_arm_from_archive"] = float(arm)
        block["s_full"] = float(np.mean([similarity_reference["upper"],
                                         similarity_reference["forearm"],
                                         similarity_reference["elbow"], s_roll]))
    return block


def evaluate(session=DEFAULT_SESSION, *, image_scale=DEFAULT_IMAGE_SCALE, sweep=False):
    session = Path(session)
    with (session / "pose_frames.jsonl").open(encoding="utf-8") as stream:
        frames = list(read_frames(stream))
    times = np.array([frame["source_time_ms"] for frame in frames]) / 1000.
    tracked = track_signals(frames, frames, times, np.asarray(image_scale, dtype=np.float32))
    valid = tracked["status"] == "tracking"
    first = int(np.flatnonzero(valid)[0])
    window = slice(max(0, first + 1 - 12), first + 1)
    roll = roll_targets(frames, window)
    target = np.where(valid, roll["delta_deg"], np.nan)
    human_delta = roll["delta_deg"]
    ok = valid & np.isfinite(target)

    reference = None
    summary_path = session / "preview_summary.json"
    if summary_path.is_file():
        similarity = json.loads(summary_path.read_text()).get("similarity", {})
        if all(key in similarity for key in ("upper", "forearm", "elbow")):
            reference = similarity

    baseline_signal = filter_roll(target, times, cutoff_hz=ROLL_CUTOFF_HZ, mode="lowpass")
    selected_signal = filter_roll(target, times, mode="one_euro")
    result = {
        "session": str(session),
        "image_scale": [float(x) for x in image_scale],
        "neutral_deg": float(roll["neutral_deg"]),
        "valid_roll_frames": int(roll["valid_frames"]),
        "rate_limit_deg_s": DEFAULT_RATE_DEG_S,
        "metric_definition": "J5 follows clip(filtered, 400 deg/s step window); error vs raw human delta "
                             "on tracking frames; jitter = |diff(J5)|; lag by 5 ms time-shift grid",
        "baseline": {"mode": "lowpass", "cutoff_hz": ROLL_CUTOFF_HZ,
                     **metrics(baseline_signal, times, valid, human_delta, reference)},
        "selected": {"mode": "one_euro",
                     "params": {"min_cutoff_hz": ONE_EURO_MIN_CUTOFF_HZ, "beta": ONE_EURO_BETA,
                                "d_cutoff_hz": ONE_EURO_D_CUTOFF_HZ},
                     **metrics(selected_signal, times, valid, human_delta, reference)},
    }
    if sweep:
        rows = []
        for min_cutoff in (1.0, 1.5, 2.0):
            for beta in (0.05, 0.08, 0.12):
                signal = filter_roll(target, times, mode="one_euro", min_cutoff_hz=min_cutoff, beta=beta)
                rows.append({"min_cutoff_hz": min_cutoff, "beta": beta,
                             **metrics(signal, times, valid, human_delta, reference)})
        result["sweep"] = rows
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session", nargs="?", type=Path, default=DEFAULT_SESSION)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--sweep", action="store_true")
    args = parser.parse_args()
    summary = evaluate(args.session, sweep=args.sweep)
    text = json.dumps(summary, indent=2, allow_nan=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
