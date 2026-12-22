"""Default Phase 9 retargeting for one captured session: posture-follow (J1-J5) with MoveIt audit.

`--mapping posture` (the default) delegates to `posture_follow_preview.run`: J1-J4
follow the human upper-arm / forearm directions and J5 follows the human forearm
roll. `--mapping position` keeps the legacy position-only preview (0.30x wrist
displacement to the TCP). Both write preview_summary.json and
local_tcp_preview.npz into the session directory.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import rclpy
from scipy.spatial.transform import Rotation

from arm5dof.limits import load_limits, simulation_bounds_array
from collision_filter import live_collisions
from diagnose_position_preview import error_distribution
from plan_grasp_paths import CHECK_ANGLE_DEG, CHECK_TIME_S, active_model, densify
from solve_position_preview import WORKSPACE, rescale_settings, solve_frame, tcp_position
from workspace_core import audited_model, evaluate_batch


def load_wrist(session):
    with (session / "wrist_xyz.csv").open() as stream:
        items = list(csv.DictReader(stream))
    time = np.array([float(row["time_s"]) for row in items])
    raw = np.array([[float(row[k]) if row[k] else np.nan for k in ("right_m", "forward_m", "up_m")]
                    for row in items])
    torso = np.array([row.get("torso_source") or "" for row in items])
    return time, raw, np.array([row["status"] for row in items]), np.array([row["stage"] for row in items]), torso


def offline_path(model, tcp, bounds, cfg, display, t, wrist, status):
    q = np.deg2rad(cfg["reference_q_deg"])
    reference = tcp_position(model, tcp, q)
    margin = np.deg2rad(load_limits().safety_margin.value)
    low, high = bounds[:, 0] + margin, bounds[:, 1] - margin
    target = reference + display.inv().apply(wrist * cfg["displacement_scale"])
    poses, held = [], []
    for i, state in enumerate(status):
        if state == "tracking":
            step = np.deg2rad(cfg["visual_step_limit_deg_per_s"] * (t[i] - t[i-1]))
            try:
                q = solve_frame(model, tcp, target[i], q, np.maximum(low, q - step),
                                np.minimum(high, q + step), cfg["posture_weight_m_per_rad"])
            except RuntimeError as exc:
                held.append({"frame_id": i, "time_s": float(t[i]), "reason": str(exc)})
        poses.append(q.copy())
    return np.asarray(poses), target, held


def tracking_stats(t, q, target, actual, status, stages):
    good = status == "tracking"
    error = np.linalg.norm(target - actual, axis=1) * 1000
    step = np.abs(np.diff(np.rad2deg(q), axis=0))
    return {
        "frames": len(t), "trusted_frames": int(good.sum()),
        "overall_position_error": error_distribution(error[good]),
        "position_error_by_stage": {stage: error_distribution(error[good & (stages == stage)])
                                    for stage in dict.fromkeys(stages)},
        "max_joint_step_deg": float(step.max()) if len(step) else 0.,
        "peak_interpolated_rate_deg_per_s": float((step / np.diff(t)[:, None]).max()) if len(step) else 0.,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("session", type=Path)
    ap.add_argument("--mapping", choices=("posture", "position"), default="posture",
                    help="posture (default, J1-J5) or the legacy TCP-position preview")
    ap.add_argument("--hold-j5", action="store_true",
                    help="posture only: keep J5 at the reference angle instead of following the forearm roll")
    ap.add_argument("--side", choices=("right", "left"), default=None,
                    help="posture only: human arm side to read (default: config side)")
    ap.add_argument("--mirror", action="store_true",
                    help="posture only: mirror the human arm left-right for the left-handed robot arm "
                         "and negate forearm roll")
    ap.add_argument("--front-flip", action="store_true",
                    help="posture only: turn targets 180 deg about the robot vertical axis (front is "
                         "opposite current reach); can saturate geometric limits on the archived session")
    ap.add_argument("--elbow-branch", choices=("any", "positive", "negative"), default="any",
                    help="posture only: restrict J4 to one side of the straight-elbow pose "
                         "(negative = left-arm natural flex; collinear boundary excluded by 0.1 deg)")
    ap.add_argument("--neutral-frames", type=int, default=None,
                    help="posture only: initial gate calibration frames (default from config; "
                         "small windows are flagged in the report)")
    ap.add_argument("--calibrate-j5-zero", action="store_true",
                    help="posture only: align J5 reference with the directed (mirrored) human neutral "
                         "hand axis (mod 360 deg)")
    ap.add_argument("--no-wrist-gate", dest="wrist_gate", action="store_false",
                    help="posture only: disable the wrist confidence/palm-overlap gate")
    args = ap.parse_args()
    session = args.session
    if args.mapping == "position":
        posture_only = [name for name, used in (
            ("--hold-j5", args.hold_j5),
            ("--side", args.side is not None),
            ("--mirror", args.mirror),
            ("--front-flip", args.front_flip),
            ("--elbow-branch", args.elbow_branch != "any"),
            ("--neutral-frames", args.neutral_frames is not None),
            ("--calibrate-j5-zero", args.calibrate_j5_zero),
            ("--no-wrist-gate", not args.wrist_gate),
        ) if used]
        if posture_only:
            ap.error("--mapping position does not use posture-only option(s): "
                     + ", ".join(posture_only) + " (use --mapping posture)")
    if args.mapping == "posture":
        from posture_follow_preview import run
        report = run(session, session, hold_j5=args.hold_j5, side=args.side,
                     mirror=args.mirror, front_flip=args.front_flip,
                     elbow_branch=args.elbow_branch, neutral_frames=args.neutral_frames,
                     calibrate_j5_zero=args.calibrate_j5_zero, wrist_gate=args.wrist_gate)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return
    cfg, upright = rescale_settings()
    display = Rotation.from_euler("xyz", upright["rpy_rad"])
    model, tcp = audited_model()
    bounds = simulation_bounds_array()
    t, wrist, status, stages, torso = load_wrist(session)
    q, target, held = offline_path(model, tcp, bounds, cfg, display, t, wrist, status)
    actual, _ = evaluate_batch(model, tcp, q)
    dense_t, dense_q = densify(t, q)
    if np.any(dense_q < bounds[:, 0]) or np.any(dense_q > bounds[:, 1]):
        raise RuntimeError("The preview exceeds the provisional limits")
    rclpy.init()
    node = rclpy.create_node("phase9_local_replay_check")
    try:
        hashes = active_model(node, bounds)
        collision = live_collisions(node, dense_q)
    finally:
        node.destroy_node()
        rclpy.shutdown()

    first_collision = float(dense_t[collision][0]) if np.any(collision) else None
    last = len(t) if first_collision is None else int(np.searchsorted(t, first_collision))
    stats = tracking_stats(t, q, target, actual, status, stages)
    report = {
        **hashes, "displacement_scale": cfg["displacement_scale"],
        "check_step_max_s": CHECK_TIME_S, "check_step_max_deg": CHECK_ANGLE_DEG,
        "virtual_step_limit_deg_s": cfg["visual_step_limit_deg_per_s"],
        "torso_cache_frames": int((torso == "torso_cached").sum()),
        "full_candidate_checked_states": len(dense_q), "full_candidate_collisions": int(collision.sum()),
        "first_candidate_collision_s": first_collision, "held_solver_frames": held,
        "dense_collision_states": 0 if last >= 2 else int(collision.sum()),
        "replayed_frames": last if last >= 2 else 0, **stats,
    }
    (session / "preview_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if last >= 2:
        np.savez_compressed(session / "local_tcp_preview.npz", source_time_s=t[:last],
                            position_preview_rad=q[:last], target_shoulder_m=target[:last],
                            actual_shoulder_m=actual[:last], status=status[:last])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
