"""Evaluate position-only IK on a recorded unarmed exercise, offline."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rclpy
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import yaml

from arm5dof.limits import load_limits, simulation_bounds_array
from arm5dof.poe import forward_kinematics, space_jacobian
from collision_filter import live_collisions
from human_arm import read_frames
from pose_gate import track_signals
from plan_grasp_paths import CHECK_ANGLE_DEG, CHECK_TIME_S, active_model, densify
from workspace_core import PHASE as WORKSPACE, audited_model, evaluate_batch

PROJECT = Path(__file__).resolve().parents[1]
RECORDING = PROJECT / "data/sample_video_pose.jsonl"
OUT = PROJECT / "data/position_preview"
VIS = PROJECT / "visualization/position_preview"


def rescale_settings():
    settings = yaml.safe_load((PROJECT / "config/position_preview.yaml").read_text())
    phase8 = yaml.safe_load((WORKSPACE / "config/analysis_config.yaml").read_text())
    return settings, phase8["upright_display"]


def tcp_position(model, tcp, q):
    return (forward_kinematics(model, q) @ tcp)[:3, 3]


def position_columns(model, q, position):
    screw = space_jacobian(model, q)
    return screw[3:] + np.cross(screw[:3].T, position).T


def solve_frame(model, tcp, target, prior, lower, upper, weight):
    def residual(q):
        return np.r_[tcp_position(model, tcp, q) - target, weight * (q - prior)]

    def jacobian(q):
        return np.vstack((position_columns(model, q, tcp_position(model, tcp, q)), weight * np.eye(5)))

    solution = least_squares(residual, prior, jac=jacobian, bounds=(lower, upper),
                             ftol=1e-9, xtol=1e-9, gtol=1e-9, max_nfev=120)
    if not solution.success or not np.isfinite(solution.x).all():
        raise RuntimeError(f"The position solve failed: {solution.message}")
    return solution.x


def recorded_path(model, tcp, bounds, cfg, display):
    with RECORDING.open(encoding="utf-8") as file:
        frames = list(read_frames(file))
    stamps = np.array([f["source_time_ms"] for f in frames]) / 1000
    # Shared Phase 9 gate (torso cache + wrist check). The archived public
    # recording carries no image_xy / hand landmarks, so the 2D wrist test
    # degrades to the plain confidence check and the output equals the pre-gate path.
    tracked = track_signals(frames, frames, stamps, None, side=cfg["side"],
                            confidence=cfg["confidence_threshold"],
                            neutral_frames=cfg["neutral_frames"])
    q = np.deg2rad(cfg["reference_q_deg"])
    anchor = tcp_position(model, tcp, q)
    margin = np.deg2rad(load_limits().safety_margin.value)
    lower_stop = bounds[:, 0] + margin
    upper_stop = bounds[:, 1] - margin
    if np.any(q <= lower_stop) or np.any(q >= upper_stop):
        raise RuntimeError("Preview reference outside the provisional joint range")
    targets, poses, status, turning_bound = [], [], [], []
    for i in range(len(frames)):
        displacement = tracked["signal"][i] if tracked["status"][i] == "tracking" else None
        status.append(tracked["status"][i])
        if displacement is None:
            targets.append(np.full(3, np.nan))
            turning_bound.append(False)
        else:
            target = anchor + cfg["displacement_scale"] * display.inv().apply(displacement)
            targets.append(target)
            delta = np.deg2rad(cfg["visual_step_limit_deg_per_s"] * (stamps[i] - stamps[i - 1]))
            prior = q
            lower, upper = np.maximum(lower_stop, q - delta), np.minimum(upper_stop, q + delta)
            q = solve_frame(model, tcp, target, q, lower, upper, cfg["posture_weight_m_per_rad"])
            turning_bound.append(bool(np.any(np.isclose(np.abs(q - prior), delta, atol=1e-7, rtol=0))))
        poses.append(q.copy())
    return stamps, np.array(poses), np.array(targets), np.array(status), np.array(turning_bound)


def metrics(q, t, target, actual, status, clamped, bounds, dense, sigma_min):
    valid = status == "tracking"
    err = np.linalg.norm(actual - target, axis=1) * 1000
    delta_deg = np.abs(np.diff(np.rad2deg(q), axis=0))
    speed = delta_deg / np.diff(t)[:, None]
    worst = int(np.nanargmax(err))
    return {
        "frames": len(t), "status_counts": dict(Counter(status.tolist())),
        "position_error_mm": {
            "rms": float(np.sqrt(np.mean(err[valid] ** 2))),
            "p50": float(np.median(err[valid])), "p95": float(np.percentile(err[valid], 95)),
            "max": float(err[worst]), "max_time_s": float(t[worst]),
        },
        "max_joint_step_deg_by_axis": delta_deg.max(axis=0).tolist(),
        "max_preview_rate_deg_s_by_axis": speed.max(axis=0).tolist(),
        "step_bound_active_frames": int(clamped.sum()),
        "minimum_provisional_joint_limit_margin_deg": float(np.rad2deg(
            np.min(np.minimum(dense - bounds[:, 0], bounds[:, 1] - dense)))),
        "min_position_sigma_m_per_rad": float(sigma_min.min()),
        "dense_states_checked": len(dense), "dense_collision_states": 0,
    }


def draw(t, q, target, actual, status, display):
    world_actual = display.apply(actual)
    world_target = display.apply(target)
    fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True, layout="constrained")
    for axis, color in enumerate(("#4370b7", "#07876c", "#a6632e")):
        a = (world_actual[:, axis] - world_actual[0, axis]) * 1000
        b = (world_target[:, axis] - world_actual[0, axis]) * 1000
        axs[0].plot(t, a, color=color, lw=1.0, ls="--")
        axs[0].plot(t, b, color=color, lw=1.5, label=f"{'XYZ'[axis]} target")
    axs[0].set(ylabel="Displacement (mm)", title="TCP positions · solid target / dashed model")
    axs[0].legend(ncols=3, loc="upper right")
    axs[1].plot(t, np.linalg.norm(target - actual, axis=1) * 1000, color="#804daa")
    axs[1].set(ylabel="3D error (mm)")
    axs[2].plot(t, np.rad2deg(q), lw=1.6, label=[f"J{i}" for i in range(1, 6)])
    axs[2].legend(ncols=5, loc="upper right")
    axs[2].set(xlabel="Recording time (s)", ylabel="Joint position (deg)")
    lost = status != "tracking"
    for ax in axs:
        ax.fill_between(t, 0, 1, where=lost, transform=ax.get_xaxis_transform(), step="mid",
                        color="#acb6c3", alpha=.27, zorder=0)
        ax.grid(alpha=.23)
    fig.savefig(VIS / "tcp_position_tracking.png", dpi=155)
    plt.close(fig)


def main():
    cfg, upright = rescale_settings()
    display = Rotation.from_euler("xyz", upright["rpy_rad"])
    model, tcp = audited_model()
    bounds = simulation_bounds_array()
    t, q, target, status, clamped = recorded_path(model, tcp, bounds, cfg, display)
    actual, _ = evaluate_batch(model, tcp, q)
    dense_t, dense_q = densify(t, q)
    dense_p, _, w, v = evaluate_batch(model, tcp, dense_q, jacobian=True)
    jp = (v + np.cross(w, dense_p[:, None, :])).transpose(0, 2, 1)
    min_sigma = np.linalg.svd(jp, compute_uv=False)[:, -1]
    rclpy.init()
    node = rclpy.create_node("phase9_offline_position_audit")
    try:
        hashes = active_model(node, bounds)
        check = np.deg2rad([[0, 0, 0, 0, 0], [0, -49, 0, -30, 0]])
        invalid = live_collisions(node, np.vstack((check, dense_q)))
        np.testing.assert_array_equal(invalid[:2], [False, True])
        if np.any(invalid[2:]):
            hit = dense_t[invalid[2:]]
            raise RuntimeError(f"Candidate has {len(hit)} invalid states, first at {hit[0]:.3f}s")
    finally:
        node.destroy_node()
        rclpy.shutdown()

    OUT.mkdir(exist_ok=True)
    VIS.mkdir(exist_ok=True)
    report = {
        **hashes, **cfg, "source_sha256": sha256(RECORDING.read_bytes()).hexdigest(),
        "check_step_max_s": CHECK_TIME_S, "check_step_max_deg": CHECK_ANGLE_DEG,
        "preview_reference_tcp_shoulder_mm": (actual[0] * 1000).tolist(),
        **metrics(q, t, target, actual, status, clamped, bounds, dense_q, min_sigma),
    }
    np.savez_compressed(OUT / "recorded_tcp_preview.npz", source_time_s=t, position_preview_rad=q,
                        target_shoulder_m=target, actual_shoulder_m=actual, status=status,
                        step_bound_active=clamped, audit_time_s=dense_t, audit_position_sigma=min_sigma)
    (OUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    draw(t, q, target, actual, status, display)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
