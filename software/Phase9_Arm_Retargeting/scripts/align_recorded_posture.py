"""Offline arm-shape alignment test for the isolated RViz recording preview."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rclpy
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from analyze_validation_session import read_session
from arm5dof.limits import load_limits, simulation_bounds_array
from arm5dof.se3 import se3_exp
from collision_filter import live_collisions
from compare_local_pose_gate import new_signals
from human_arm import measure_arm, read_frames
from plan_grasp_paths import active_model, densify
from solve_position_preview import WORKSPACE, rescale_settings
from verify_models import URDF, origin_matrix
from workspace_core import audited_model

SHAPE_WEIGHTS = {"initial": .045, "balanced": .028}
INITIAL_REACH_WEIGHT = .45


class ShapeModel:
    def __init__(self, model, tcp):
        self.screws = model.slist.T
        self.home_tcp = (model.M @ tcp)[:3, 3]
        joints = {n.attrib["name"]: n for n in ET.parse(URDF).getroot().findall("joint")}
        pose = np.eye(4)
        points = []
        for i in range(1, 6):
            pose = pose @ origin_matrix(joints[f"J{i}"])
            if i in (3, 5):
                points.append(pose[:3, 3].copy())
        self.home_points = np.asarray(points)

    def tcp_and_segments(self, q):
        pose = np.eye(4)
        points, axes = [], []
        for i, (screw, angle) in enumerate(zip(self.screws, q, strict=True)):
            if i in (2, 4):
                points.append(pose[:3, :3] @ self.home_points[(i-2)//2] + pose[:3, 3])
            rot, trans = pose[:3, :3], pose[:3, 3]
            w = rot @ screw[:3]
            axes.append((w, rot @ screw[3:] + np.cross(trans, w)))
            pose = pose @ se3_exp(screw, angle)
        tcp = pose[:3, :3] @ self.home_tcp + pose[:3, 3]
        w, v = np.asarray(axes).transpose(1, 0, 2)
        point_jac = [np.cross(w, p) + v for p in (*points, tcp)]
        point_jac[0][2:] = 0
        point_jac[1][4:] = 0
        shoulder = np.zeros(3)
        displacement = np.diff(np.vstack((shoulder, points)), axis=0)
        n = np.linalg.norm(displacement, axis=1)
        u = displacement / n[:, None]
        dup = np.stack((point_jac[0], point_jac[1] - point_jac[0])).transpose(0, 2, 1)
        project = (np.eye(3) - u[:, :, None] * u[:, None, :]) / n[:, None, None]
        return tcp, u, point_jac[2].T, project @ dup


def angular_error(a, b):
    return np.rad2deg(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), (a*b).sum(axis=-1)))


def fit(model, seed, lower, upper, bias_q, posture_weight, directions, goal=None, shape_weight=.045):
    @lru_cache(maxsize=2)
    def evaluate(params):
        return model.tcp_and_segments(np.array(params))

    def residual(q):
        p, u, _, _ = evaluate(tuple(q))
        if goal is None:
            reach = (u*lengths[:, None]).sum(axis=0)
            human_reach = goal_direction * np.linalg.norm(reach)
            reach_error = INITIAL_REACH_WEIGHT * (reach - human_reach)
            return np.r_[(.12 * (u - directions)).ravel(), reach_error, posture_weight * (q-bias_q)]
        return np.r_[p-goal, (shape_weight * (u-directions)).ravel(),
                     posture_weight * (q-bias_q)]

    def jac(q):
        p, u, j, uj = evaluate(tuple(q))
        if goal is None:
            reach = (u*lengths[:, None]).sum(axis=0)
            reach_j = (uj*lengths[:, None, None]).sum(axis=0)
            reach_scale_j = reach @ reach_j / np.linalg.norm(reach)
            reach_j -= goal_direction[:, None] * reach_scale_j
            return np.vstack((.12 * uj.reshape(6, 5), INITIAL_REACH_WEIGHT*reach_j,
                              posture_weight*np.eye(5)))
        return np.vstack((j, shape_weight * uj.reshape(6, 5), posture_weight*np.eye(5)))

    if goal is None:
        size = model.home_points
        lengths = np.linalg.norm(np.vstack((size[0], size[1]-size[0])), axis=1)
        goal_direction = (directions*lengths[:, None]).sum(axis=0)
        goal_direction /= np.linalg.norm(goal_direction)
    result = least_squares(residual, np.clip(seed, lower, upper), jac=jac,
                           bounds=(lower, upper), ftol=1e-9, xtol=1e-9, gtol=1e-9, max_nfev=100)
    if not np.isfinite(result.x).all():
        raise RuntimeError("Nonfinite constrained pose")
    return result


def triple(q, evaluator):
    return [evaluator.tcp_and_segments(x)[:2] for x in q]


def timeline_stats(target, actual, body, desired, valid):
    distance = np.linalg.norm(target - actual, axis=1) * 1000
    orientation = angular_error(body[valid], desired[valid])
    return {"frames": int(valid.sum()), "position_error_p95_mm": float(np.percentile(distance[valid], 95)),
            "position_error_max_mm": float(np.max(distance[valid])),
            "upper_error_median_deg": float(np.median(orientation[:, 0])),
            "forearm_error_median_deg": float(np.median(orientation[:, 1])),
            "upper_error_p95_deg": float(np.percentile(orientation[:, 0], 95)),
            "forearm_error_p95_deg": float(np.percentile(orientation[:, 1], 95))}


def choose_references(node, evaluator, hint, original, lower, upper, seeds, display, neutral_reach):
    possible = []
    for seed in [original, *seeds]:
        result = fit(evaluator, seed, lower, upper, original, .004, hint)
        if any(np.linalg.norm(result.x-q) < .08 for _, q in possible):
            continue
        p, u, j, _ = evaluator.tcp_and_segments(result.x)
        reach = display.apply(p)
        human_tcp_gap = float(angular_error(reach, neutral_reach))
        pos_sigma = np.linalg.svd(j, compute_uv=False)[-1]
        # A small posture error is useful only if there is room for the following sweep.
        score = float(angular_error(u, hint).sum() + .75*human_tcp_gap
                      + 240*max(0., .062-pos_sigma))
        possible.append((score, result.x))
    possible.sort(key=lambda item: item[0])
    points = np.array([q for _, q in possible])
    free = ~live_collisions(node, points)
    return [point for point, clear in zip(points, free, strict=True) if clear]


def follow(model, reference, t, delta, valid, direction, cfg, lower, upper, weight):
    q = reference.copy()
    anchor = model.tcp_and_segments(q)[0]
    target = anchor + delta
    poses, imperfect = [], 0
    for i, okay in enumerate(valid):
        if okay:
            step = np.deg2rad(cfg["visual_step_limit_deg_per_s"] * (t[i] - t[i-1]))
            result = fit(model, q, np.maximum(lower, q-step), np.minimum(upper, q+step),
                         q, cfg["posture_weight_m_per_rad"], direction[i], target[i], shape_weight=weight)
            imperfect += not result.success
            q = result.x
        poses.append(q)
    return np.asarray(poses), target, imperfect


def draw(out, t, old_error, new_error, old_angles, new_angles):
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True, layout="constrained")
    for i, (a, b, title) in enumerate(zip(
        (old_error, old_angles[:, 0], old_angles[:, 1]),
        (new_error, new_angles[:, 0], new_angles[:, 1]),
        ("TCP error (mm)", "Upper arm error (deg)", "Forearm error (deg)"), strict=True
    )):
        axes[i].plot(t, a, color="#666f88", label="Position only")
        axes[i].plot(t, b, color="#008b72", label="Posture alignment")
        axes[i].set_ylabel(title)
        axes[i].grid(alpha=.19)
    axes[0].legend(ncols=2)
    axes[-1].set_xlabel("Source recording time (s)")
    fig.savefig(out, dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--style", choices=tuple(SHAPE_WEIGHTS), default="balanced")
    args = parser.parse_args()
    session = args.session
    out = session / ("posture_alignment" if args.style == "initial" else "posture_balanced")
    out.mkdir(exist_ok=True)
    frames, t, stages = read_session(session)
    with (session / "hip_recovery/pose_hints.jsonl").open() as stream:
        hints = list(read_frames(stream))
    cap = cv2.VideoCapture(str(session / "original.avi"))
    resolution = np.array([cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)], dtype=np.float32)
    cap.release()
    wrist, status, _, _, human = new_signals(frames, hints, t, resolution)

    cfg, upr = rescale_settings()
    display = Rotation.from_euler("xyz", upr["rpy_rad"])
    model, tcp = audited_model()
    evaluator = ShapeModel(model, tcp)
    delta = display.inv().apply(wrist * cfg["displacement_scale"])
    human_base = display.inv().apply(human.reshape(-1, 3)).reshape(-1, 2, 3)
    valid = status == "tracking"
    first = np.flatnonzero(valid)[0]
    first_slice = slice(first+1-cfg["neutral_frames"], first+1)
    home_directions = np.median(human_base[first_slice], axis=0)
    home_directions /= np.linalg.norm(home_directions, axis=1, keepdims=True)
    reach = np.median([measure_arm(f, "right", cfg["confidence_threshold"])["shoulder_to_wrist_m"]
                       for f in frames[first_slice]], axis=0)
    bounds = simulation_bounds_array()
    margin = np.deg2rad(load_limits().safety_margin.value)
    lower, upper = bounds[:, 0] + margin, bounds[:, 1] - margin
    old_folder = session / "hip_recovery"
    with np.load(old_folder / "local_tcp_preview.npz") as data:
        old_q, old_goal, old_actual = (data[k] for k in ("position_preview_rad", "target_shoulder_m", "actual_shoulder_m"))
        np.testing.assert_array_equal(t, data["source_time_s"])
        np.testing.assert_array_equal(status, data["status"])
    np.testing.assert_allclose(old_goal[valid] - old_actual[0], delta[valid], atol=1e-12)
    previous_report = json.loads((old_folder / "preview_summary.json").read_text())
    rclpy.init()
    node = rclpy.create_node("phase9_recorded_posture_audit")
    try:
        hashes = active_model(node, bounds)
        if any(previous_report[key] != value for key, value in hashes.items()):
            raise RuntimeError("Current MoveIt model differs from archived replay")
        # Fixed, spread starts make the calibration independent of a single elbow branch.
        rng = np.random.default_rng(9)
        seeds = rng.uniform(lower, upper, (24, 5))
        refs = choose_references(node, evaluator, home_directions, old_q[0], lower, upper, seeds, display, reach)
        if args.style == "balanced" and refs:
            original_shape = evaluator.tcp_and_segments(old_q[0])[1]
            preferred = []
            for blend, wrist_deg in ((.60, -70.), (.50, 65.)):
                shape = blend * home_directions + (1-blend) * original_shape
                shape /= np.linalg.norm(shape, axis=1, keepdims=True)
                ref = fit(evaluator, refs[0], lower, upper, old_q[0], .006, shape).x
                ref[-1] = np.clip(np.deg2rad(wrist_deg), lower[-1], upper[-1])
                preferred.append(ref)
            refs = [q for q, hit in zip(preferred, live_collisions(node, np.asarray(preferred)), strict=True) if not hit]
        for ref in refs:
            q, target, unsettled = follow(evaluator, ref, t, delta, valid, human_base, cfg, lower, upper,
                                          SHAPE_WEIGHTS[args.style])
            _, dense = densify(t, q)
            collisions = live_collisions(node, dense)
            print("candidate", np.round(np.rad2deg(ref), 2), "sampled collisions", int(collisions.sum()), flush=True)
            if not collisions.any():
                break
        else:
            raise RuntimeError("No validated posture replay in the provisional collision model")
    finally:
        node.destroy_node()
        rclpy.shutdown()

    old_bones = np.array([x[1] for x in triple(old_q, evaluator)])
    new_fk = triple(q, evaluator)
    actual = np.array([x[0] for x in new_fk])
    new_bones = np.array([x[1] for x in new_fk])
    step = np.abs(np.diff(np.rad2deg(q), axis=0))
    initial = {}
    for label, pos, bones in (("baseline", old_actual[0], old_bones[0]), ("aligned", actual[0], new_bones[0])):
        initial[label] = {"shoulder_to_tcp_vs_human_wrist_deg": float(angular_error(display.apply(pos), reach)),
                          "segment_errors_deg": angular_error(bones, home_directions).tolist()}
    check_time = np.r_[np.arange(t[0], t[-1], 1/30), t[-1]]
    displayed = np.column_stack([np.interp(check_time, t, column) for column in q.T])
    info = {
        **hashes, "style": args.style, "displacement_scale": cfg["displacement_scale"],
        "shape_weight_m": SHAPE_WEIGHTS[args.style],
        "virtual_joint_rate_limit_deg_s": cfg["visual_step_limit_deg_per_s"], "initial": initial,
        "reference_q_deg": np.rad2deg(ref).tolist(), "baseline_reference_q_deg": np.rad2deg(old_q[0]).tolist(),
        "baseline": timeline_stats(old_goal, old_actual, old_bones, human_base, valid),
        "aligned": timeline_stats(target, actual, new_bones, human_base, valid),
        "max_sampled_step_deg": float(step.max()),
        "max_30hz_step_deg": float(np.rad2deg(np.max(np.abs(np.diff(displayed, axis=0))))),
        "max_joint_rate_deg_s": float((step / np.diff(t)[:, None]).max()),
        "dense_states_checked": len(dense), "dense_collision_states": int(collisions.sum()),
        "iteration_limit_frames": int(unsettled), "frames": len(t), "trusted_frames": int(valid.sum()),
    }
    (out / "preview_summary.json").write_text(json.dumps(info, indent=2) + "\n")
    np.savez_compressed(out / "local_tcp_preview.npz", source_time_s=t, position_preview_rad=q,
                        target_shoulder_m=target, actual_shoulder_m=actual, status=status)
    draw(out / "pose_comparison.png", t, np.linalg.norm(old_actual-old_goal, axis=1)*1000,
         np.linalg.norm(actual-target, axis=1)*1000, angular_error(old_bones, human_base),
         angular_error(new_bones, human_base))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
