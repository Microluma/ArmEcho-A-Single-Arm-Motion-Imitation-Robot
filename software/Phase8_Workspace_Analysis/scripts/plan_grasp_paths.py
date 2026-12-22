"""Plan and audit two unarmed, plan-only grasp trajectories in MoveIt 2."""

from hashlib import sha256
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rclpy
from moveit_msgs.msg import Constraints, JointConstraint, MoveItErrorCodes, PlanningSceneComponents
from moveit_msgs.srv import GetMotionPlan, GetPlanningScene
from rclpy.parameter_client import AsyncParameterClient
from scipy.spatial.transform import Rotation
import yaml

from arm5dof.ik import solve_tcp_ik
from collision_filter import await_result, live_collisions, live_description
from singularity_analysis import task_jacobians
from workspace_core import PHASE, audited_model, evaluate_batch

JOINTS = [f"J{i}" for i in range(1, 6)]
OFFSETS_M = np.array([0, .01, .02, .03, .04, .05])
CHECK_ANGLE_DEG = .10
CHECK_TIME_S = .010
LINE_TOLERANCE_M = .001
SEGMENTS = {"approach": [5, 4, 3, 2], "reach": [2, 1, 0], "retreat": [0, 1, 2, 3, 4, 5]}


class RejectedPath(RuntimeError):
    pass


def active_model(node, expected_limits):
    urdf, srdf = live_description(node)
    record = json.loads((PHASE / "data/workspace/collision_summary.json").read_text())
    for name, content in (("urdf", urdf), ("srdf", srdf)):
        if sha256(content.encode()).hexdigest() != record[f"{name}_sha256"]:
            raise RuntimeError(f"Live {name.upper()} differs from the Phase 8 model")
    parameters = AsyncParameterClient(node, "/move_group")
    names = [f"robot_description_planning.joint_limits.{joint}.{bound}_position"
             for joint in JOINTS for bound in ("min", "max")]
    response = await_result(node, parameters.get_parameters(names))
    np.testing.assert_allclose(
        np.array([value.double_value for value in response.values]).reshape(5, 2),
        expected_limits, rtol=0, atol=1e-10,
    )
    client = node.create_client(GetPlanningScene, "/get_planning_scene")
    if not client.wait_for_service(timeout_sec=8):
        raise RuntimeError("Planning scene service unavailable")
    parts = (PlanningSceneComponents.WORLD_OBJECT_GEOMETRY | PlanningSceneComponents.OCTOMAP
             | PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS)
    scene = await_result(node, client.call_async(GetPlanningScene.Request(
        components=PlanningSceneComponents(components=parts)))).scene
    if scene.world.collision_objects or scene.world.octomap.octomap.data or scene.robot_state.attached_collision_objects:
        raise RuntimeError("Run this free-space demonstration in its isolated MoveIt simulation scene")
    return {key: record[key] for key in ("urdf_sha256", "srdf_sha256")}


def plan_joint_step(node, client, start, goal):
    req = GetMotionPlan.Request()
    motion = req.motion_plan_request
    motion.group_name = "arm"
    motion.pipeline_id = "ompl"
    motion.planner_id = "RRTConnect"
    motion.allowed_planning_time = 2.
    motion.num_planning_attempts = 1
    motion.max_velocity_scaling_factor = .20
    motion.max_acceleration_scaling_factor = .20
    motion.start_state.joint_state.name = JOINTS
    motion.start_state.joint_state.position = start.tolist()
    motion.goal_constraints = [Constraints(joint_constraints=[
        JointConstraint(joint_name=name, position=float(q), tolerance_above=1e-6,
                        tolerance_below=1e-6, weight=1.)
        for name, q in zip(JOINTS, goal, strict=True)
    ])]
    plan = await_result(node, client.call_async(req)).motion_plan_response
    if plan.error_code.val != MoveItErrorCodes.SUCCESS:
        raise RejectedPath(f"MoveIt error {plan.error_code.val}")
    jt = plan.trajectory.joint_trajectory
    order = [jt.joint_names.index(name) for name in JOINTS]
    q = np.array([point.positions for point in jt.points])[:, order]
    t = np.array([p.time_from_start.sec + 1e-9 * p.time_from_start.nanosec for p in jt.points])
    if len(q) < 2 or np.any(np.diff(t) <= 0) or max(np.max(abs(q[0] - start)), np.max(abs(q[-1] - goal))) > 1e-4:
        raise RejectedPath("MoveIt trajectory has unexpected endpoint or timing")
    return t - t[0], q


def densify(t, q):
    checks = []
    for left, right in zip(range(len(t) - 1), range(1, len(t)), strict=True):
        count = int(np.ceil(max(
            (t[right] - t[left]) / CHECK_TIME_S,
            np.max(abs(np.rad2deg(q[right] - q[left]))) / CHECK_ANGLE_DEG,
        )))
        checks.append(np.linspace(t[left], t[right], count, endpoint=False))
    dense_t = np.concatenate([*checks, t[-1:]])
    dense_q = np.column_stack([np.interp(dense_t, t, row) for row in q.T])
    return dense_t, dense_q


def quality(model, tcp, q, length):
    p, r, w, v = evaluate_batch(model, tcp, q, jacobian=True)
    j, _, _ = task_jacobians(p, r[:, :, 2], w, v, length)
    s = np.linalg.svd(j, compute_uv=False)
    return p, r[:, :, 2], s[:, -1], np.divide(s[:, 0], s[:, -1],
                                             out=np.full(len(q), np.inf), where=s[:, -1] > 0)


def angles_deg(a, b):
    return np.rad2deg(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), a @ b))


def waypoints(model, tcp, target, direction, seed, lower, upper):
    q, previous = [], seed
    for distance in OFFSETS_M:
        target_at_offset = target - distance * direction
        result = solve_tcp_ik(model, tcp, target_at_offset, direction, lower, upper, seed_rad=previous)
        suitable = [s for s in result.solutions if s.position_error_m < .0002 and s.axis_error_rad < .0035
                    and np.max(abs(s.joint_angles - previous)) < np.deg2rad(30)]
        if not suitable:
            raise RejectedPath(f"No nearby IK at offset {distance*1000:g} mm")
        previous = suitable[0].joint_angles
        q.append(previous)
    return np.array(q)


def plan_sequence(node, client, points):
    plans = {}
    current = points[5]
    for phase, indices in SEGMENTS.items():
        stamps, positions = [0.], [current]
        for goal in indices[1:]:
            t, q = plan_joint_step(node, client, current, points[goal])
            np.testing.assert_allclose(q[0], current, atol=1e-9, rtol=0)
            positions.extend(q[1:])
            stamps.extend((t[1:] + stamps[-1]).tolist())
            current = q[-1]
        plans[phase] = np.array(stamps), np.array(positions)
    return plans


def inspect(node, plans, model, tcp, target, direction, bounds, length, condition_limit, cone, nominal, margin_deg):
    arrays, metrics = {}, {}
    for phase, (knots_t, knots_q) in plans.items():
        t, q = densify(knots_t, knots_q)
        p, tool, sigma, condition = quality(model, tcp, q, length)
        offset = (target - p) @ direction
        error = np.linalg.norm(p - target + offset[:, None] * direction, axis=1)
        nominal_angles = angles_deg(tool, nominal)
        if max(error) > LINE_TOLERANCE_M or max(nominal_angles) > cone:
            raise RejectedPath(f"{phase} leaves tool-position or direction corridor")
        sign = 1 if phase == "retreat" else -1
        if np.min(sign * np.diff(offset)) < -.0001:
            raise RejectedPath(f"{phase} backtracks outside tolerance")
        minimum_margin = float(np.rad2deg(np.min(np.minimum(q - bounds[:, 0], bounds[:, 1] - q))))
        if minimum_margin < margin_deg:
            raise RejectedPath(f"{phase} joint-limit margin is {minimum_margin:.2f}°")
        near = int(np.sum(condition >= condition_limit))
        if near:
            raise RejectedPath(f"{phase} enters the near-singular region (max condition {max(condition):.2f})")
        collisions = int(live_collisions(node, q).sum())
        if collisions:
            raise RejectedPath(f"{phase} has {collisions} invalid MoveIt states")
        metrics[phase] = {
            "duration_s": float(t[-1]), "samples": len(q), "collision_samples": collisions, "near_samples": near,
            "max_condition": float(max(condition)), "min_sigma_m_per_rad": float(min(sigma)),
            "max_tcp_line_error_mm": float(1000 * max(error)), "max_nominal_axis_error_deg": float(max(nominal_angles)),
            "max_selected_axis_error_deg": float(max(angles_deg(tool, direction))),
            "min_limit_margin_deg": minimum_margin,
            "start_offset_mm": float(offset[0] * 1000), "end_offset_mm": float(offset[-1] * 1000),
        }
        arrays[phase] = {"time_s": t, "q_rad": q, "position_m": p, "tool_z": tool,
                         "sigma_min_m_per_rad": sigma, "condition": condition, "moveit_time_s": knots_t,
                         "moveit_q_rad": knots_q}
    if np.linalg.norm(arrays["reach"]["position_m"][-1] - target) > .001:
        raise RejectedPath("Grasp endpoint misses its TCP target")
    if np.linalg.norm(arrays["retreat"]["q_rad"][-1] - arrays["approach"]["q_rad"][0], ord=np.inf) > 1e-4:
        raise RejectedPath("Retreat did not reach the staging pose")
    return arrays, metrics


def draw(trajectories, condition_limit, threshold):
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), layout="constrained", sharey="row")
    colors = {"approach": "#237ca3", "reach": "#15916e", "retreat": "#a96c24"}
    for column, (name, phases) in enumerate(trajectories.items()):
        elapsed = 0.
        for phase, values in phases.items():
            t = values["time_s"] + elapsed
            axes[0, column].plot(t, values["condition"], color=colors[phase], label=phase.capitalize())
            axes[1, column].plot(t, values["sigma_min_m_per_rad"] * 1000, color=colors[phase])
            elapsed = t[-1]
        axes[0, column].axhline(condition_limit, color="#af3e36", ls="--", label="Near-singular threshold")
        axes[0, column].set(title=f"{name.capitalize()} grasp", ylabel="Condition number", ylim=(0, condition_limit * 1.08))
        axes[0, column].legend(fontsize=8)
        axes[1, column].set(xlabel="MoveIt plan time (s)", ylabel="Minimum singular value (mm/rad)")
    fig.suptitle(f"TCP trajectories · {threshold:g} m characteristic length")
    fig.savefig(PHASE / "visualization/grasp_paths/trajectory_condition.png", dpi=160)
    plt.close(fig)


def main():
    conf = yaml.safe_load((PHASE / "config/analysis_config.yaml").read_text())
    corridor = conf["orientation"]
    length = conf["task_jacobian"]["characteristic_length_m"]
    limit = 1 / conf["task_jacobian"]["near_singular_ratio"]
    margin_deg = conf["grasp_screen"]["min_joint_limit_margin_deg"]
    display = Rotation.from_euler("xyz", conf["upright_display"]["rpy_rad"])
    translation = np.array(conf["upright_display"]["xyz_m"])
    model, tcp = audited_model()
    out = PHASE / "data/grasp_paths"
    out.mkdir(exist_ok=True)
    (PHASE / "visualization/grasp_paths").mkdir(exist_ok=True)
    with np.load(PHASE / "data/joint_samples/sobol.npz") as data:
        ids = data["sample_id"]
        row_by_id = {int(sample): i for i, sample in enumerate(ids)}
        q, bounds = data["q_rad"], data["limits_rad"]
    with np.load(PHASE / "data/workspace/theoretical_workspace.npz") as data:
        np.testing.assert_array_equal(ids, data["sample_id"])
        targets, tool_z = data["position_m"], data["tool_z"]
    with np.load(PHASE / "data/workspace/manipulability_workspace.npz") as data:
        witnesses = {name: data[f"{name}_witness_sample_id"] for name in corridor["directions_display_world"]}
    with np.load(PHASE / "data/singularities/task_jacobian_metrics.npz") as data:
        np.testing.assert_array_equal(ids, data["sample_id"])
        condition = data["condition"]
    trajectories, summary = {}, {}
    rclpy.init()
    node = rclpy.create_node("phase8_grasp_plan")
    try:
        model_hashes = active_model(node, bounds)
        client = node.create_client(GetMotionPlan, "/plan_kinematic_path")
        if not client.wait_for_service(timeout_sec=8):
            raise RuntimeError("MoveIt motion planning service unavailable")
        for name, world_nominal in corridor["directions_display_world"].items():
            nominal = display.inv().apply(world_nominal)
            rows = [row_by_id[int(i)] for i in witnesses[name]]
            rows.sort(key=lambda i: condition[i])
            candidates = [(row, nominal) for row in rows] + [(row, tool_z[row]) for row in rows]
            for row, direction in candidates:
                target = targets[row]
                sample = int(ids[row])
                try:
                    points = waypoints(model, tcp, target, direction, q[row], *bounds.T)
                    _, _, _, waypoint_condition = quality(model, tcp, points, length)
                    if max(waypoint_condition) >= limit:
                        raise RejectedPath(f"IK waypoints near singular: {max(waypoint_condition):.1f}")
                    plans = plan_sequence(node, client, points)
                    curves, metrics = inspect(node, plans, model, tcp, target, direction, bounds,
                                              length, limit, corridor["cone_half_angle_deg"], nominal, margin_deg)
                except RejectedPath as exc:
                    print(f"{name} sample {sample}: {exc}", flush=True)
                    continue
                trajectories[name] = curves
                summary[name] = {
                    "sample_id": sample, "voxel_id": np.floor(target / conf["voxel_m"]).astype(int).tolist(),
                    "target_shoulder_mm": (target * 1000).tolist(),
                    "target_display_world_mm": ((display.apply(target) + translation) * 1000).tolist(),
                    "tool_axis_display_world": display.apply(direction).tolist(),
                    "tool_axis_requested_deviation_deg": float(angles_deg(direction, nominal)),
                    "reach_target_error_mm": float(1000 * np.linalg.norm(curves["reach"]["position_m"][-1] - target)),
                    "phases": metrics,
                }
                print(f"{name} accepted sample {sample}", flush=True)
                break
            else:
                raise RuntimeError(f"No validated {name} path in the sampled grasp regions")
    finally:
        node.destroy_node()
        rclpy.shutdown()

    for name, phases in trajectories.items():
        np.savez_compressed(out / f"{name}.npz", **{
            f"{phase}_{key}": arr for phase, data in phases.items() for key, arr in data.items()
        })
    report = {
        **model_hashes, "planner": "OMPL RRTConnect, MoveIt 2, empty planning scene",
        "check_step_max_deg": CHECK_ANGLE_DEG, "check_step_max_s": CHECK_TIME_S,
        "line_tolerance_mm": LINE_TOLERANCE_M * 1000, "near_condition_threshold": limit,
        "required_joint_limit_margin_deg": margin_deg,
        "characteristic_length_m": length, "phases": list(SEGMENTS),
        "approach_offsets_mm": (OFFSETS_M[::-1] * 1000).tolist(), "scenarios": summary,
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    draw(trajectories, limit, length)


if __name__ == "__main__":
    main()
