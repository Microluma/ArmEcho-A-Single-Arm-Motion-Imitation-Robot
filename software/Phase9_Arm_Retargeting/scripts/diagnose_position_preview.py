"""Compare independent position IK checks with one archived RViz exercise replay."""

from hashlib import sha256
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rclpy
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from collision_filter import live_collisions
from human_arm import DiagnosticPreview, measure_arm, read_frames
from plan_grasp_paths import active_model
from solve_position_preview import (
    OUT, PROJECT, RECORDING, VIS, WORKSPACE, position_columns, rescale_settings, tcp_position,
)
from workspace_core import audited_model, evaluate_batch

RECOVERY_S = .20
LOW_TARGET_RATE_MM_S = 25.
POSITION_PASS_MM = 1.


def observation_history(record, display, actual, archived_t, target, status):
    normalizer = DiagnosticPreview(record["neutral_frames"])
    with RECORDING.open(encoding="utf-8") as stream:
        frames = list(read_frames(stream))
    observed = np.full_like(target, np.nan)
    for i, frame in enumerate(frames):
        measured = measure_arm(frame, record["side"], record["confidence_threshold"])
        obs = normalizer.update(measured)
        if obs["displacement_m"] is not None:
            observed[i] = obs["displacement_m"]
        if obs["status"] != status[i]:
            raise RuntimeError(f"Archived status differs at frame {i}")
    np.testing.assert_array_equal([f["source_time_ms"] / 1000 for f in frames], archived_t)
    displacement = record["displacement_scale"] * observed
    np.testing.assert_allclose(display.apply(target - actual[0]), displacement, atol=1e-12, rtol=0)
    return observed


def error_distribution(values):
    values = np.asarray(values)
    if not len(values):
        return {"frames": 0}
    p50, p95 = np.percentile(values, [50, 95])
    return {"frames": len(values), "p50_mm": float(p50), "p95_mm": float(p95),
            "max_mm": float(values.max())}


def classify(t, status, target):
    valid = status == "tracking"
    losses = status == "arm_low_confidence"
    resumes = np.flatnonzero(np.r_[False, losses[:-1]] & valid)
    onset = np.flatnonzero(losses & ~np.r_[False, losses[:-1]])
    speed = np.r_[np.nan, np.linalg.norm(np.diff(target, axis=0), axis=1) * 1000 / np.diff(t)]
    recovery = np.zeros(len(t), dtype=bool)
    gaps = []
    for end in resumes:
        start = onset[onset < end][-1]
        k = end
        while k < len(t) and valid[k] and t[k] - t[end] <= RECOVERY_S + 1e-9:
            recovery[k] = True
            k += 1
        before = np.flatnonzero(valid[:start])
        if len(before):
            distance = np.linalg.norm(target[end] - target[before[-1]]) * 1000
        else:
            distance = None
        gaps.append({"start_s": float(t[start]), "resume_s": float(t[end]),
                     "lost_frames": int(end - start), "resume_frame": int(end),
                     "target_shift_across_gap_mm": None if distance is None else float(distance)})
    low = valid & ~recovery & (speed <= LOW_TARGET_RATE_MM_S)
    return {"low_speed": low, "continuous_motion": valid & ~recovery & ~low,
            "recovery": recovery}, speed, gaps


def independent_check(model, tcp, target, seed, lower, upper):
    # This point-wise diagnostic never creates or executes an alternate trajectory.
    def residual(q):
        return np.r_[tcp_position(model, tcp, q) - target, 1e-5 * (q - seed)]

    def jacobian(q):
        return np.vstack((position_columns(model, q, tcp_position(model, tcp, q)), 1e-5 * np.eye(5)))

    fit = least_squares(residual, np.clip(seed, lower, upper), jac=jacobian,
                        bounds=(lower, upper), ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=160)
    if not np.isfinite(fit.x).all():
        raise RuntimeError("Nonfinite independent IK witness")
    # A finite, bounded result is a witness. A large residual alone does not prove infeasibility.
    return fit.x



def draw(t, human, target_upright, actual_upright, errors, static_error, bounded_error, clamped, lost, worst):
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, layout="constrained")
    colors = ("#446eaa", "#11825f", "#a5632e")
    for i, color in enumerate(colors):
        axes[0].plot(t, human[:, i] * 1000, color=color, label=("Right", "Forward", "Up")[i])
        axes[1].plot(t, target_upright[:, i] * 1000, color=color, lw=1.55, label=f"{'XYZ'[i]} target")
        axes[1].plot(t, actual_upright[:, i] * 1000, color=color, ls="--", lw=1.05)
    axes[0].set(title="Body-relative wrist displacement · input", ylabel="Wrist (mm)")
    axes[0].legend(ncols=3, loc="upper right")
    axes[1].set(title="Mapped TCP displacement · solid target / dashed playback", ylabel="TCP (mm)")
    axes[1].legend(ncols=3, loc="upper right")
    axes[2].plot(t, errors, color="#744a9e", label="Archived tracking")
    axes[2].plot(t, bounded_error, color="#d17634", ls="--", label="Same-step diagnostic")
    axes[2].plot(t, static_error, color="#1a8b72", label="Static placement")
    axes[2].scatter(t[clamped], errors[clamped], color="#b886d2", s=8, alpha=.65)
    axes[2].set(ylabel="Position error (mm)", xlabel="Recording time (s)")
    axes[2].legend(ncols=3, loc="upper right", fontsize=8)
    for ax in axes:
        ax.axvline(t[worst], color="#424949", lw=.8, ls=":")
        ax.fill_between(t, 0, 1, where=lost, step="mid", color="#a8afb5", alpha=.35,
                        transform=ax.get_xaxis_transform(), zorder=0)
        ax.grid(alpha=.21)
    fig.savefig(VIS / "tracking_diagnostics.png", dpi=165)
    plt.close(fig)


def main():
    record = json.loads((OUT / "summary.json").read_text())
    if sha256(RECORDING.read_bytes()).hexdigest() != record["source_sha256"]:
        raise RuntimeError("Recording differs from the archived preview")
    _, upright = rescale_settings()
    display = Rotation.from_euler("xyz", upright["rpy_rad"])
    with np.load(OUT / "recorded_tcp_preview.npz") as data:
        t, q, target, actual, status, clamped = (data[key] for key in (
            "source_time_s", "position_preview_rad", "target_shoulder_m", "actual_shoulder_m",
            "status", "step_bound_active"))
    human = observation_history(record, display, actual, t, target, status)
    groups, target_speed, gaps = classify(t, status, target)
    model, tcp = audited_model()
    with np.load(WORKSPACE / "data/joint_samples/sobol.npz") as data:
        bounds = data["limits_rad"]
    margin = np.deg2rad(record["joint_limit_margin_deg"])
    lower, upper = bounds[:, 0] + margin, bounds[:, 1] - margin
    rows = np.flatnonzero(status == "tracking")
    static, bounded = [], []
    for i in rows:
        static.append(independent_check(model, tcp, target[i], q[i], lower, upper))
        prev = q[i-1]
        step = np.deg2rad(record["visual_step_limit_deg_per_s"] * (t[i] - t[i-1]))
        bounded.append(independent_check(model, tcp, target[i], q[i],
                                         np.maximum(lower, prev - step), np.minimum(upper, prev + step)))
    static = np.array(static)
    bounded = np.array(bounded)
    rclpy.init()
    node = rclpy.create_node("phase9_recorded_diagnostics")
    try:
        hashes = active_model(node, bounds)
        if any(value != record[key] for key, value in hashes.items()):
            raise RuntimeError("Current simulation differs from the archived preview")
        flags = live_collisions(node, np.vstack((static, bounded)))
    finally:
        node.destroy_node()
        rclpy.shutdown()

    static_bad, bounded_bad = np.split(flags, 2)
    static_err, bounded_err = np.full(len(t), np.nan), np.full(len(t), np.nan)
    static_err[rows] = np.linalg.norm(evaluate_batch(model, tcp, static)[0] - target[rows], axis=1) * 1000
    bounded_err[rows] = np.linalg.norm(evaluate_batch(model, tcp, bounded)[0] - target[rows], axis=1) * 1000
    errors = np.linalg.norm(actual - target, axis=1) * 1000
    worst = int(np.nanargmax(errors))
    worst_static_idx = int(np.searchsorted(rows, worst))
    bg = next(name for name, mask in groups.items() if mask[worst])
    for gap in gaps:
        gap["resume_frame_error_mm"] = float(errors[gap["resume_frame"]])
    summary = {
        "source_sha256": record["source_sha256"], **hashes, "total_frames": len(t),
        "trusted_frames": len(rows), "recovery_window_s": RECOVERY_S,
        "low_target_speed_threshold_mm_s": LOW_TARGET_RATE_MM_S,
        "independent_static_pass_threshold_mm": POSITION_PASS_MM,
        "static_at_target_and_collision_free": int(((static_err[rows] <= POSITION_PASS_MM) & ~static_bad).sum()),
        "static_collision_witnesses": int(static_bad.sum()),
        "same_step_collision_witnesses": int(bounded_bad.sum()),
        "static_error": error_distribution(static_err[rows]),
        "same_step_error": error_distribution(bounded_err[rows]),
        "tracking_error_by_segment": {
            name: {**error_distribution(errors[mask]), "frames_at_step_limit": int(clamped[mask].sum())}
            for name, mask in groups.items()
        },
        "tracking_error_at_step_limit": error_distribution(errors[clamped]),
        "tracking_error_inside_step_limit": error_distribution(errors[rows[~clamped[rows]]]),
        "clip_max_target_rate_mm_s": float(np.nanmax(target_speed)),
        "reacquisition_events": gaps,
        "worst_frame": {
            "frame_id": worst, "time_s": float(t[worst]), "cohort": bg,
            "tracking_error_mm": float(errors[worst]), "static_error_mm": float(static_err[worst]),
            "static_in_self_collision": bool(static_bad[worst_static_idx]),
            "same_step_error_mm": float(bounded_err[worst]),
            "same_step_in_self_collision": bool(bounded_bad[worst_static_idx]),
            "target_rate_mm_s": float(target_speed[worst]) if np.isfinite(target_speed[worst]) else None,
            "archive_step_limit_active": bool(clamped[worst]),
            "axis_at_step_limit": [f"J{i+1}" for i in np.flatnonzero(np.isclose(
                np.abs(np.rad2deg(q[worst]-q[worst-1])) / (t[worst] - t[worst-1]),
                record["visual_step_limit_deg_per_s"], atol=1e-4, rtol=0))],
        },
    }
    out = PROJECT / "data/position_diagnostics"
    out.mkdir(exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(out / "per_frame.npz", source_time_s=t,
                        tracking_error_mm=errors, static_error_mm=static_err, same_step_error_mm=bounded_err,
                        checked_frame_id=rows, static_collision=static_bad, same_step_collision=bounded_bad,
                        at_step_limit=clamped, relative_wrist_m=human, target_rate_mm_s=target_speed,
                        **groups)
    draw(t, human, display.apply(target - actual[0]), display.apply(actual - actual[0]),
         errors, static_err, bounded_err, clamped, status != "tracking", worst)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
