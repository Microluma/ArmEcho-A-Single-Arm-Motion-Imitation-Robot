"""Offline simulation of per-joint motor velocity/acceleration limits (RT-06).

Takes the archived posture-follow trajectory (J1-J5) and passes it through a
causal command limiter with the Damiao-derived limits from
``config/joint_dynamics.yaml`` (arm5dof.dynamics):

  * ``direct``      : follow the current reference target q_ref[i] as fast as
                      the velocity/acceleration bounds allow (RT-01 step window
                      generalised to acceleration limits);
  * ``predictive``  : aim at the reference H frames ahead q_ref[i+H] under the
                      same bounds (look-ahead feed-forward compensation).

Scoring compares to the unlimited reference: per-joint position error
(median / P95 / max), overall RMS, time-shift lag (5 ms grid), peak command
speed and acceleration.

    cd software
    /usr/bin/python3 Phase9_Arm_Retargeting/scripts/simulate_joint_limits.py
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
for _entry in (SOFTWARE, SCRIPTS):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

from arm5dof.dynamics import JOINT_ORDER, load_dynamics  # noqa: E402

DEFAULT_SESSION = PROJECT / "assets/local_validation_01_gate"
DEFAULT_OUT = PROJECT / "data/joint_dynamics/summary.json"


def limit_command(times, q_ref, velocity_limit, acceleration_limit, *,
                  mode="direct", lookahead_frames=0):
    """Causal position command limiter (deg, deg/s, deg/s^2; q_ref shape (n, j))."""
    if mode not in ("direct", "predictive"):
        raise ValueError(f"unknown mode {mode!r}")
    if mode == "direct":
        lookahead_frames = 0
    horizon = max(0, int(lookahead_frames))
    t = np.asarray(times, dtype=float)
    ref = np.asarray(q_ref, dtype=float)
    if ref.ndim != 2:
        raise ValueError("q_ref must be a 2-D array (frames x joints)")
    vmax = np.asarray(velocity_limit, dtype=float)
    amax = np.asarray(acceleration_limit, dtype=float)
    if vmax.shape != (ref.shape[1],) or amax.shape != (ref.shape[1],):
        raise ValueError("velocity/acceleration limits must match the joint count")
    n = len(t)
    q = np.zeros_like(ref)
    v = np.zeros_like(ref)
    q[0] = ref[0]
    for i in range(1, n):
        dt = max(float(t[i] - t[i - 1]), 1e-4)
        j = min(i + horizon, n - 1)
        v_des = (ref[j] - q[i - 1]) / dt
        v_lo = np.maximum(-vmax, v[i - 1] - amax * dt)
        v_hi = np.minimum(vmax, v[i - 1] + amax * dt)
        v[i] = np.clip(v_des, v_lo, v_hi)
        q[i] = q[i - 1] + v[i] * dt
    return q, v


def _time_shift_lag_ms(t, ref, cmd, max_lag_s=0.25, step_s=0.005):
    """Lag (ms) minimising median |cmd(t) - ref(t - lag)|; positive = cmd lags."""
    grid = np.arange(t[0], t[-1], step_s)
    ref_grid = np.column_stack([np.interp(grid, t, ref[:, j]) for j in range(ref.shape[1])])
    cmd_grid = np.column_stack([np.interp(grid, t, cmd[:, j]) for j in range(cmd.shape[1])])
    best = None
    for shift in range(int(max_lag_s / step_s) + 1):
        a = cmd_grid[shift:]
        b = ref_grid[:len(ref_grid) - shift] if shift else ref_grid
        cost = float(np.mean(np.abs(a - b)))
        if best is None or cost < best[0] - 1e-12:
            best = (cost, shift * step_s * 1000.)
    return best[1]


def score(times, q_ref, q_cmd, v_cmd, vmax, amax):
    t = np.asarray(times, dtype=float)
    err = np.abs(q_cmd - q_ref)
    dt = np.diff(t)[:, None]
    accel = np.diff(v_cmd, axis=0) / np.maximum(dt, 1e-4)
    sat_speed = np.abs(v_cmd) >= (np.asarray(vmax, dtype=float) - 1e-6)
    sat_accel = np.abs(accel) >= (np.asarray(amax, dtype=float) - 1e-6)
    # sat_accel has one fewer row than the command (first frame has no accel).
    frame_sat_speed = sat_speed.any(axis=1)
    frame_sat_accel = np.vstack([np.zeros((1, sat_accel.shape[1]), dtype=bool), sat_accel])
    frame_delta = np.abs(np.diff(q_cmd, axis=0))
    per_joint = {}
    names = JOINT_ORDER if err.shape[1] == len(JOINT_ORDER) else tuple(f"J{j + 1}" for j in range(err.shape[1]))
    for j, name in enumerate(names):
        e = err[:, j]
        per_joint[name] = {
            "error_median_deg": float(np.median(e)),
            "error_p95_deg": float(np.percentile(e, 95)),
            "error_max_deg": float(e.max()),
            "lag_ms": float(_time_shift_lag_ms(t, q_ref[:, [j]], q_cmd[:, [j]])),
            "peak_speed_deg_s": float(np.abs(v_cmd[:, j]).max()),
            "peak_accel_deg_s2": float(np.abs(accel[:, j]).max()),
            "accel_rms_deg_s2": float(np.sqrt(np.mean(accel[:, j] ** 2))),
            "frame_delta_p95_deg": float(np.percentile(frame_delta[:, j], 95)),
            "saturated_speed_frames": int(sat_speed[:, j].sum()),
            "saturated_accel_frames": int(sat_accel[:, j].sum()),
        }
    return {
        "rmse_deg": float(np.sqrt(np.mean(err ** 2))),
        "error_median_deg": float(np.median(err)),
        "error_p95_deg": float(np.percentile(err, 95)),
        "error_max_deg": float(err.max()),
        "lag_ms": float(_time_shift_lag_ms(t, q_ref, q_cmd)),
        "peak_speed_deg_s": float(np.abs(v_cmd).max(axis=0).max()),
        "peak_accel_deg_s2": float(np.abs(accel).max()),
        "accel_rms_deg_s2": float(np.sqrt(np.mean(accel ** 2))),
        "frame_delta_p95_deg": float(np.percentile(frame_delta, 95)),
        "saturated_speed_frames": int(frame_sat_speed.sum()),
        "saturated_accel_frames": int(frame_sat_accel.any(axis=1).sum()),
        "max_speed_ratio": float(np.max(np.abs(v_cmd) / vmax)),
        "max_accel_ratio": float(np.max(np.abs(accel) / amax)),
        "per_joint": per_joint,
    }


def reference_stats(times, q_ref, velocity_limit, continuous_limit, acceleration_limit):
    t = np.asarray(times, dtype=float)
    dt = np.diff(t)[:, None]
    v = np.diff(q_ref, axis=0) / np.maximum(dt, 1e-4)
    a = np.diff(v, axis=0) / np.maximum(dt[1:], 1e-4)
    stats = {}
    for j, name in enumerate(JOINT_ORDER):
        stats[name] = {
            "peak_speed_deg_s": float(np.abs(v[:, j]).max()),
            "p95_speed_deg_s": float(np.percentile(np.abs(v[:, j]), 95)),
            "frames_over_hard_speed": int((np.abs(v[:, j]) > velocity_limit[j]).sum()),
            "frames_over_continuous_speed": int((np.abs(v[:, j]) > continuous_limit[j]).sum()),
            "peak_accel_deg_s2": float(np.abs(a[:, j]).max()),
            "frames_over_accel_limit": int((np.abs(a[:, j]) > acceleration_limit[j]).sum()),
        }
    stats["total_frames"] = int(len(t))
    return stats


def load_trajectory(session=DEFAULT_SESSION):
    session = Path(session)
    with np.load(session / "local_tcp_preview.npz") as data:
        q_rad = data["position_preview_rad"]
    times = []
    with (session / "pose_frames.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            times.append(json.loads(line)["source_time_ms"] / 1000.)
    if len(times) != len(q_rad):
        raise ValueError(f"frame count mismatch: {len(times)} timestamps vs {len(q_rad)} poses")
    return np.array(times), np.rad2deg(q_rad)


def evaluate(session=DEFAULT_SESSION, *, horizons=(1, 2, 3, 5),
             acceleration_scales=(0.5, 1.0, 2.0), velocity_mode="hard"):
    model = load_dynamics()
    vmax = model.velocity_limits_deg_s()
    vcont = model.continuous_velocity_limits_deg_s()
    amax = model.acceleration_limits_deg_s2()
    if velocity_mode == "continuous":
        vmax = vcont
    times, q_ref = load_trajectory(session)
    result = {
        "session": str(Path(session)),
        "joint_order": list(JOINT_ORDER),
        "limits": {
            "velocity_mode": velocity_mode,
            "velocity_limit_deg_s": [float(x) for x in vmax],
            "continuous_velocity_deg_s": [float(x) for x in vcont],
            "acceleration_limit_deg_s2": [float(x) for x in amax],
            "motors": {j: model.joints[j].motor for j in JOINT_ORDER},
            "provenance": {
                j: {
                    "motor": model.joints[j].motor,
                    "motor_instance": model.joints[j].motor_instance,
                    "mapping_source": model.joints[j].mapping_source,
                    "velocity_source": model.joints[j].velocity_source,
                    "motor_source": model.motors[model.joints[j].motor].source,
                    "source_ref": model.motors[model.joints[j].motor].source_ref,
                    "source_url": model.motors[model.joints[j].motor].source_url,
                    "acceleration_source": model.joints[j].acceleration_source,
                }
                for j in JOINT_ORDER
            },
        },
        "reference": reference_stats(times, q_ref, vmax, vcont, amax),
        "strategies": {},
    }
    for mode, horizons_for_mode in (("direct", (0,)), ("predictive", horizons)):
        for horizon in horizons_for_mode:
            q_cmd, v_cmd = limit_command(times, q_ref, vmax, amax,
                                         mode=mode, lookahead_frames=horizon)
            key = "direct" if mode == "direct" else f"predictive_H{horizon}"
            result["strategies"][key] = {
                "mode": mode,
                "lookahead_frames": int(horizon),
                **score(times, q_ref, q_cmd, v_cmd, vmax, amax),
            }
    if acceleration_scales:
        result["acceleration_sensitivity"] = {}
        for scale in acceleration_scales:
            scaled = amax * float(scale)
            for label, mode, horizon in (("direct", "direct", 0), ("predictive_H1", "predictive", 1)):
                q_cmd, v_cmd = limit_command(times, q_ref, vmax, scaled,
                                             mode=mode, lookahead_frames=horizon)
                result["acceleration_sensitivity"][f"{scale:g}x_{label}"] = {
                    "acceleration_scale": float(scale),
                    "mode": mode,
                    "lookahead_frames": int(horizon),
                    **score(times, q_ref, q_cmd, v_cmd, vmax, scaled),
                }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session", nargs="?", type=Path, default=DEFAULT_SESSION)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--velocity-mode", choices=("hard", "continuous"), default="hard")
    parser.add_argument("--no-sensitivity", action="store_true")
    args = parser.parse_args()
    summary = evaluate(args.session, acceleration_scales=() if args.no_sensitivity else (0.5, 1.0, 2.0),
                       velocity_mode=args.velocity_mode)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    metrics = ("rmse_deg", "error_median_deg", "error_p95_deg", "error_max_deg", "lag_ms",
               "saturated_speed_frames", "saturated_accel_frames", "accel_rms_deg_s2",
               "frame_delta_p95_deg")
    compact = {k: {m: v[m] for m in metrics}
               for k, v in summary["strategies"].items()}
    print(json.dumps({"limits": summary["limits"], "strategies": compact}, indent=2))


if __name__ == "__main__":
    main()
