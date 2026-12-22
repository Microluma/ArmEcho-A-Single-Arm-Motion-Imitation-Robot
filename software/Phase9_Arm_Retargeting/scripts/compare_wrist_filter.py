"""Offline comparison of a causal wrist-position low-pass filter on the arm-circle recording."""

from hashlib import sha256
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rclpy
from scipy.spatial.transform import Rotation

from collision_filter import live_collisions
from compare_real_arm_circle import DATA as REAL_DATA, summarize
from compare_recovery_preview import recovery_targets
from plan_grasp_paths import CHECK_ANGLE_DEG, CHECK_TIME_S, active_model, densify
from solve_position_preview import PROJECT, WORKSPACE, rescale_settings
from workspace_core import audited_model, evaluate_batch

DATA = PROJECT / "data/wrist_filter"
VIS = PROJECT / "visualization/wrist_filter"
CUTOFF_HZ = 3.


def low_pass(t, raw, valid):
    """Filter in source-video time and restart from the new observation after a gap."""
    result = np.full_like(raw, np.nan)
    for i in np.flatnonzero(valid):
        if not i or not valid[i - 1]:
            result[i] = raw[i]
        else:
            alpha = -np.expm1(-2 * np.pi * CUTOFF_HZ * (t[i] - t[i - 1]))
            result[i] = result[i - 1] + alpha * (raw[i] - result[i - 1])
    return result


def target_steps(raw, filtered):
    summary = {}
    for label, xyz in (("raw", raw), ("filtered", filtered)):
        steps = np.linalg.norm(np.diff(xyz, axis=0), axis=1) * 1000
        valid = steps[np.isfinite(steps)]
        summary[label] = {"adjacent_pairs": len(valid), "p95_mm": float(np.percentile(valid, 95)),
                          "max_mm": float(valid.max()), "steps_over_30mm": int((valid > 30).sum())}
    return summary


def fit_lag(source_t, target, observed):
    # Use the same interior observation times for every shift, away from start/stop boundaries.
    # The shifted RMS fit is a waveform lag estimate and includes shape mismatch.
    trusted = np.isfinite(target).all(axis=1)
    t = source_t[trusted]
    if not np.all(trusted[np.flatnonzero(trusted)[0]:]):
        raise ValueError("Lag comparison requires the uninterrupted reference recording")
    reference = target[trusted]
    window = (t >= t[0] + .75) & (t <= t[-1] - .75)
    if not window.any():
        raise ValueError("Not enough uninterrupted recording for lag estimate")
    evaluation = observed[trusted][window]
    shifts = np.arange(-.10, .601, .001)
    rms = []
    for shift in shifts:
        query = np.column_stack([np.interp(t[window] - shift, t, column) for column in reference.T])
        rms.append(np.sqrt(np.mean(np.sum((query - evaluation) ** 2, axis=1))) * 1000)
    i = int(np.argmin(rms))
    return {"source_lag_ms": round(float(shifts[i] * 1000), 3), "aligned_rms_mm": float(rms[i]),
            "search_boundary": bool(i in (0, len(rms)-1))}


def draw(comparisons):
    fig, axs = plt.subplots(3, 2, figsize=(12, 8), layout="constrained")
    for col, speed in enumerate(("original", "half")):
        clean = comparisons[f"filter-clean-{speed}"]
        mask = comparisons[f"filter-masked-{speed}"]
        raw_xyz, command = clean["raw"], clean["command"]
        t = clean["source_t"]
        axs[0, col].plot(t[1:], np.linalg.norm(np.diff(raw_xyz, axis=0), axis=1) * 1000,
                         color="#4876af", label="Raw")
        axs[0, col].plot(t[1:], np.linalg.norm(np.diff(command, axis=0), axis=1) * 1000,
                         color="#d18b34", label="Filtered")
        axs[0, col].set(title=speed.capitalize(), ylabel="Target step (mm)")
        axs[0, col].legend(loc="upper left", fontsize=8)
        for n, view in enumerate((clean, mask), 1):
            ax = axs[n, col]
            ax.plot(t, np.linalg.norm(view["raw"] - view["old_actual"], axis=1) * 1000,
                    color="#426f9e", label="No filter")
            ax.plot(t, np.linalg.norm(view["raw"] - view["actual"], axis=1) * 1000,
                    color="#0c886e", label="Filtered")
            if n == 2:
                ax.fill_between(t, 0, 1, where=view["status"] == "arm_low_confidence", step="mid",
                                color="#adb9c3", alpha=.33, transform=ax.get_xaxis_transform())
            ax.set(ylabel="Raw-target error (mm)",
                   title="Continuous recording" if n == 1 else "Controlled wrist mask")
            ax.legend(loc="upper left", fontsize=8)
        axs[2, col].set(xlabel="Source video time (s)")
    for ax in axs.flat:
        ax.grid(alpha=.2)
    fig.savefig(VIS / "filter_comparison.png", dpi=155)
    plt.close(fig)


def main():
    baseline = json.loads((REAL_DATA / "summary.json").read_text())
    if sha256((REAL_DATA / "pose_frames.jsonl").read_bytes()).hexdigest() != baseline["raw_landmarks_sha256"]:
        raise RuntimeError("Source observations differ from the archived preview")
    cfg, upright = rescale_settings()
    for key in ("displacement_scale", "visual_step_limit_deg_per_s"):
        if cfg[key] != baseline[key]:
            raise RuntimeError(f"{key} differs from the archived run")
    display = Rotation.from_euler("xyz", upright["rpy_rad"])
    model, tcp = audited_model()
    ref = np.deg2rad(cfg["reference_q_deg"])
    with np.load(WORKSPACE / "data/joint_samples/sobol.npz") as data:
        bounds = data["limits_rad"]
    DATA.mkdir(exist_ok=True)
    VIS.mkdir(exist_ok=True)
    comparisons, stats_by_name, step_summary, lag = {}, {}, {}, {}
    rclpy.init()
    node = rclpy.create_node("phase9_wrist_filter_audit")
    try:
        hashes = active_model(node, bounds)
        if any(value != baseline[key] for key, value in hashes.items()):
            raise RuntimeError("MoveIt model differs from the archived baseline")
        for kind in ("clean", "masked"):
            with np.load(REAL_DATA / f"real-{kind}-original.npz") as data:
                source_t, raw, status = (data[k] for k in ("source_time_s", "target_shoulder_m", "status"))
            filtered = low_pass(source_t, raw, status == "tracking")
            step_summary[kind] = target_steps(raw, filtered)
            if kind == "clean":
                lag["filter_only"] = fit_lag(source_t, raw, filtered)
            for speed, time_factor in (("original", 1), ("half", 2)):
                name = f"filter-{kind}-{speed}"
                with np.load(REAL_DATA / f"real-{kind}-{speed}.npz") as data:
                    t, old_actual = data["source_time_s"], data["actual_shoulder_m"]
                    np.testing.assert_array_equal(data["target_shoulder_m"], raw)
                    np.testing.assert_array_equal(data["status"], status)
                np.testing.assert_array_equal(t, time_factor * source_t)
                q, _, capped = recovery_targets(0., t, status, filtered, ref, cfg, model, tcp, bounds)
                actual, _ = evaluate_batch(model, tcp, q)
                _, dense = densify(t, q)
                if np.any(dense < bounds[:, 0]) or np.any(dense > bounds[:, 1]):
                    raise RuntimeError(f"{name} exceeds provisional joint limits")
                collisions = live_collisions(node, dense)
                results = summarize(source_t, t, q, status, raw, actual, capped, dense, collisions, display)
                if kind == "clean":
                    base_lag = fit_lag(source_t, raw, old_actual)
                    filtered_lag = fit_lag(source_t, raw, actual)
                    lag[speed] = {"without_filter": base_lag, "with_filter": filtered_lag,
                                  "additional_playback_lag_ms": time_factor * (
                                      filtered_lag["source_lag_ms"] - base_lag["source_lag_ms"]),
                                  "filter_only_playback_lag_ms": time_factor * lag["filter_only"]["source_lag_ms"]}
                stats_by_name[name] = results
                comparisons[name] = {"source_t": source_t, "raw": raw, "command": filtered,
                                     "actual": actual, "old_actual": old_actual, "status": status}
                np.savez_compressed(DATA / f"{name}.npz", source_time_s=t, position_preview_rad=q,
                                    target_shoulder_m=raw, command_shoulder_m=filtered,
                                    actual_shoulder_m=actual, status=status)
                print(name, json.dumps(results), flush=True)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    result = {
        **hashes, "raw_landmarks_sha256": baseline["raw_landmarks_sha256"], "cutoff_hz_in_source_time": CUTOFF_HZ,
        "displacement_scale": cfg["displacement_scale"], "virtual_joint_rate_limit_deg_s": cfg["visual_step_limit_deg_per_s"],
        "max_validation_dt_s": CHECK_TIME_S, "max_validation_step_deg": CHECK_ANGLE_DEG,
        "target_steps": step_summary, "waveform_lag": lag, "variants": stats_by_name,
    }
    (DATA / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    draw(comparisons)
    print("signal and delay", json.dumps({"target_steps": step_summary, "waveform_lag": lag}))


if __name__ == "__main__":
    main()
