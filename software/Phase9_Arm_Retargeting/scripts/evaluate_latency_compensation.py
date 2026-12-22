"""Offline evaluation of RT-07 velocity-feed-forward latency compensation.

Runs the posture engine on the archived 41 s session with several
``predict_s`` / damping settings (lead = predict_s * damping * EMA joint
velocity, clipped to +-predict_max_lead_deg and to the 400 deg/s step window),
then scores the commanded joint trajectory against the uncompensated baseline:

  * signed time-shift lag (negative = leads the baseline),
  * jitter: frame-to-frame joint step (median/P95/max) and acceleration RMS,
  * simulated pipeline-delay tracking error: q_cmd(t - L) vs q_base(t) for
    L = 24 ms (RT-03 e2e median), 33.5 ms (RT-03 e2e P95) and 50 ms,
  * fast-reversal overshoot (baseline velocity sign flips with >= 60 deg/s),
  * SafetyChecker pass (0 blocked / min clearance) for every candidate.

    cd software
    /usr/bin/python3 Phase9_Arm_Retargeting/scripts/evaluate_latency_compensation.py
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
for _entry in (SCRIPTS, PROJECT, SOFTWARE, SOFTWARE / "Phase8_Workspace_Analysis/scripts"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

from human_arm import read_frames  # noqa: E402
from online_safety import SafetyChecker  # noqa: E402
from posture_follow_preview import wrap_deg  # noqa: E402
from realtime_engine import (DEFAULT_PREDICT_MAX_LEAD_DEG, DEFAULT_PREDICT_TAU_S,  # noqa: E402
                             PostureEngine, run_session)

DEFAULT_SESSION = PROJECT / "assets/local_validation_01_gate"
DEFAULT_OUT = PROJECT / "data/latency_compensation/summary.json"
DELAYS_MS = (24.0, 33.5, 50.0)
REVERSAL_SPEED_DEG_S = 60.0


def _image_scale(session, frames):
    try:
        from realtime_bench import _resolve_image_scale
        return _resolve_image_scale(session, None, frames)
    except Exception:
        return np.array([1280., 720.], dtype=np.float32)


def _delay_shift(times, q, delay_s):
    valid = np.isfinite(times) & np.isfinite(q).all(axis=1)
    out = np.empty_like(q)
    for j in range(q.shape[1]):
        out[:, j] = np.interp(times - delay_s, times[valid], q[valid, j])
    return out


def _signed_lag_ms(times, ref, cmd, mask, max_lag_s=0.15, step_s=0.005):
    """Positive = cmd trails ref; negative = cmd leads ref."""
    idx = np.flatnonzero(mask)
    t_valid = times[idx]
    grid = np.arange(t_valid[0], t_valid[-1], step_s)
    ref_grid = np.column_stack([np.interp(grid, t_valid, ref[idx, j]) for j in range(ref.shape[1])])
    cmd_grid = np.column_stack([np.interp(grid, t_valid, cmd[idx, j]) for j in range(cmd.shape[1])])
    max_shift = int(round(max_lag_s / step_s))
    best = None
    for lag in range(-max_shift, max_shift + 1):
        if lag >= 0:
            a = cmd_grid[lag:]
            b = ref_grid[:len(ref_grid) - lag] if lag else ref_grid
        else:
            k = -lag
            a = cmd_grid[:len(cmd_grid) - k]
            b = ref_grid[k:]
        cost = float(np.mean(np.abs(a - b)))
        if best is None or cost < best[0] - 1e-12 or (abs(cost - best[0]) <= 1e-12 and abs(lag) < abs(best[1])):
            best = (cost, lag)
    return float(best[1] * step_s * 1000.)


def _reversal_frames(times, q, mask):
    idx = np.flatnonzero(mask)
    t = times[idx]
    v = np.diff(q[idx], axis=0) / np.maximum(np.diff(t)[:, None], 1e-4)
    speed = np.abs(np.rad2deg(v))
    frames = set()
    for i in range(1, len(v)):
        flip = v[i] * v[i - 1] < 0
        strong = np.maximum(speed[i], speed[i - 1]) >= REVERSAL_SPEED_DEG_S
        if np.any(flip & strong):
            frames.add(int(idx[i]))
    return sorted(frames)


def _error_stats(error_deg):
    return {"rmse_deg": float(np.sqrt(np.mean(error_deg ** 2))),
            "median_deg": float(np.median(error_deg)),
            "p95_deg": float(np.percentile(error_deg, 95)),
            "max_deg": float(error_deg.max())}


def evaluate_candidate(times, q_base, q_cmd, mask, reversals):
    deg = np.rad2deg
    err = np.abs(deg(q_cmd - q_base))
    step = np.abs(deg(np.diff(q_cmd[mask], axis=0)))
    dt = np.diff(times)
    accel = np.diff(deg(q_cmd[mask]), axis=0) / np.maximum(
        np.median(dt[mask[1:] & mask[:-1]]) if np.any(mask[1:] & mask[:-1]) else 1 / 30., 1e-4)
    rev_windows = set()
    for frame in reversals:
        for k in range(frame - 3, frame + 4):
            rev_windows.add(k)
    rev_mask = np.array([i in rev_windows for i in range(len(times))]) & mask
    block = {
        "lag_ms": _signed_lag_ms(times, q_base, q_cmd, mask),
        "jitter": {"step_median_deg": float(np.median(step)),
                   "step_p95_deg": float(np.percentile(step, 95)),
                   "step_max_deg": float(step.max()),
                   "accel_rms_deg_s2": float(np.sqrt(np.mean(accel ** 2)))},
        "error_vs_baseline": _error_stats(err[mask]),
        "delayed_tracking": {},
    }
    if reversals:
        peak = []
        for frame in reversals:
            window = range(max(0, frame - 3), min(len(times), frame + 4))
            peak.append(float(np.max(err[list(window)][mask[list(window)]])) if mask[list(window)].any() else 0.)
        block["reversal"] = {"count": len(reversals),
                             "peak_error_mean_deg": float(np.mean(peak)),
                             "peak_error_p95_deg": float(np.percentile(peak, 95)),
                             "peak_error_max_deg": float(np.max(peak)),
                             "window_rmse_deg": float(np.sqrt(np.mean(err[rev_mask] ** 2))) if rev_mask.any() else None}
    for delay_ms in DELAYS_MS:
        delayed = _delay_shift(times, q_cmd, delay_ms / 1000.)
        err_d = np.abs(deg(delayed - q_base))
        key = f"{delay_ms:g}ms"
        block["delayed_tracking"][key] = {**_error_stats(err_d[mask]),
                                          "reversal_rmse_deg": float(np.sqrt(np.mean(err_d[rev_mask] ** 2))) if rev_mask.any() else None}
        if q_base is not None:
            base_delayed = _delay_shift(times, q_base, delay_ms / 1000.)
            base_err = np.abs(deg(base_delayed - q_base))[mask]
            block["delayed_tracking"][key]["baseline_rmse_deg"] = float(np.sqrt(np.mean(base_err ** 2)))
            block["delayed_tracking"][key]["rmse_gain_vs_baseline_pct"] = float(
                100. * (1. - block["delayed_tracking"][key]["rmse_deg"] / max(float(np.sqrt(np.mean(base_err ** 2))), 1e-9)))
    return block


def _safety(q_rad, times, mask):
    checker = SafetyChecker()
    prev = None
    prev_t = None
    blocked = 0
    min_clear = float("inf")
    for i in range(len(times)):
        if not mask[i]:
            continue
        q = q_rad[i]
        dt = None if prev_t is None else times[i] - prev_t
        checked = checker.check(q, prev, dt)
        if not checked["ok"]:
            blocked += 1
        min_clear = min(min_clear, float(checked["min_clearance_mm"]))
        prev, prev_t = q, times[i]
    return {"checks": int(mask.sum()), "blocked": blocked,
            "min_clearance_mm": float(min_clear) if np.isfinite(min_clear) else None}


def evaluate(session=DEFAULT_SESSION, *, settings=None,
             delays=DELAYS_MS, safety=True):
    session = Path(session)
    with (session / "pose_frames.jsonl").open(encoding="utf-8") as stream:
        frames = list(read_frames(stream))
    times = np.array([frame["source_time_ms"] for frame in frames]) / 1000.
    scale = _image_scale(session, frames)
    if settings is None:
        settings = [dict(predict_s=0.0)]
        for predict_s in (0.015, 0.025, 0.035, 0.05):
            for damping in (0.5, 1.0):
                settings.append(dict(predict_s=predict_s, predict_damping=damping))

    engines, results = [], []
    for option in settings:
        engine, session_results = run_session(
            session, engine=PostureEngine(image_scale=scale, timing=None, **option))
        engines.append(engine)
        results.append(session_results)
    q_all = [np.array([r["q_rad"] if r["q_rad"] is not None else np.full(5, np.nan)
                       for r in res]) for res in results]
    statuses = np.array([r["status"] for r in results[0]])
    calibrated = np.array([r["calibrated"] for r in results[0]])
    mask = calibrated & (statuses == "tracking")
    q_base = q_all[0]
    reversals = _reversal_frames(times, q_base, mask)

    baseline_block = evaluate_candidate(times, q_base, q_base, mask, reversals)
    summary = {
        "session": str(session),
        "frames": int(len(times)),
        "tracking_frames": int(mask.sum()),
        "image_scale": [float(x) for x in scale],
        "reference_latency_ms": {"rt02_engine_frame_age_median": 9.13, "rt02_engine_frame_age_p95": 13.58,
                                 "rt03_e2e_median": 24.0, "rt03_e2e_p95": 33.5,
                                 "rt03_inference_median": 16.9, "rt03_inference_p95": 23.3,
                                 "rt05_roll_filter_lag": 20.0},
        "delays_ms": list(delays),
        "reversal_frames": len(reversals),
        "reversal_speed_threshold_deg_s": REVERSAL_SPEED_DEG_S,
        "baseline": {"params": {"predict_s": 0.0}, **baseline_block},
        "candidates": {},
    }
    for option, engine, q_cmd in zip(settings, engines, q_all):
        key = f"predict_s={option.get('predict_s', 0.0):g}"
        if option.get("predict_s", 0.0) > 0:
            key += f"_damp={option.get('predict_damping', 0.5):g}"
        block = {"params": {"predict_s": engine.predict_s, "damping": engine.predict_damping,
                            "tau_s": engine.predict_tau_s,
                            "max_lead_deg": engine.predict_max_lead_deg},
                 **evaluate_candidate(times, q_base, q_cmd, mask, reversals)}
        if safety:
            block["safety"] = _safety(q_cmd, times, mask)
        summary["candidates"][key] = block
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session", nargs="?", type=Path, default=DEFAULT_SESSION)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--no-safety", action="store_true")
    args = parser.parse_args()
    summary = evaluate(args.session, safety=not args.no_safety)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    compact = {}
    for key, block in summary["candidates"].items():
        compact[key] = {
            "lag_ms": round(block["lag_ms"], 1),
            "jitter_p95": round(block["jitter"]["step_p95_deg"], 2),
            "jitter_max": round(block["jitter"]["step_max_deg"], 2),
            "err_24ms": round(block["delayed_tracking"]["24ms"]["rmse_deg"], 2),
            "gain_24ms_pct": round(block["delayed_tracking"]["24ms"]["rmse_gain_vs_baseline_pct"], 1),
            "err_33.5ms": round(block["delayed_tracking"]["33.5ms"]["rmse_deg"], 2),
            "gain_33.5ms_pct": round(block["delayed_tracking"]["33.5ms"]["rmse_gain_vs_baseline_pct"], 1),
            "reversal_peak_max": round(block["reversal"]["peak_error_max_deg"], 2) if "reversal" in block else None,
            "blocked": block.get("safety", {}).get("blocked"),
        }
    print(json.dumps({"baseline": {"lag_ms": summary["baseline"]["lag_ms"],
                                   "jitter_p95": round(summary["baseline"]["jitter"]["step_p95_deg"], 2),
                                   "err_24ms": round(summary["baseline"]["delayed_tracking"]["24ms"]["rmse_deg"], 2),
                                   "err_33.5ms": round(summary["baseline"]["delayed_tracking"]["33.5ms"]["rmse_deg"], 2)},
                       "candidates": compact}, indent=2))


if __name__ == "__main__":
    main()
