"""Add independently planned outbound and return moves to the audited grasp paths."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rclpy
from moveit_msgs.srv import GetMotionPlan
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation
import yaml

from collision_filter import live_collisions
from plan_grasp_paths import (
    CHECK_ANGLE_DEG, CHECK_TIME_S, RejectedPath, active_model, densify,
    plan_joint_step, quality,
)
from workspace_core import PHASE, audited_model

GRASPS = PHASE / "data/grasp_paths"
OUT = PHASE / "data/grasp_cycles"
VIS = PHASE / "visualization/grasp_cycles"
PHASES = ("outbound", "approach", "reach", "retreat", "return")


def threshold_crossings(t, q, condition, actual_condition, threshold):
    """Return all threshold crossings, refined on the archived linear joint path."""
    near = condition >= threshold
    edges = np.flatnonzero(near[:-1] != near[1:])
    for i in edges:
        def interpolated(x):
            return q[i] + x * (q[i + 1] - q[i])

        frac = brentq(lambda x: actual_condition(interpolated(x)) - threshold, 0., 1.)
        yield (
            "exit" if near[i] else "enter",
            float(t[i] + frac * (t[i + 1] - t[i])),
            interpolated(frac),
            [float(t[i]), float(t[i + 1])],
        )


def audit_transit(node, client, name, start, goal, model, tcp, bounds, length, limit, display, origin):
    for attempt in range(1, 5):
        try:
            knots_t, knots_q = plan_joint_step(node, client, start, goal)
        except RejectedPath as exc:
            print(f"{name} attempt {attempt}: {exc}", flush=True)
            continue

        # The planner goal has a tolerance. Pin the joined endpoints before revalidating.
        endpoint_adjustment = np.max(np.abs(knots_q[[0, -1]] - [start, goal]))
        knots_q[[0, -1]] = [start, goal]
        t, q = densify(knots_t, knots_q)
        p, tool, sigma, condition = quality(model, tcp, q, length)
        margin = float(np.rad2deg(np.min(np.minimum(q - bounds[:, 0], bounds[:, 1] - q))))
        if margin < 0:
            print(f"{name} attempt {attempt}: joint limit violation", flush=True)
            continue
        collision = live_collisions(node, q)
        if np.any(collision):
            print(f"{name} attempt {attempt}: {int(collision.sum())} invalid states", flush=True)
            continue
        break
    else:
        raise RuntimeError(f"No validated MoveIt path for {name}")

    def point_condition(pose):
        return float(quality(model, tcp, pose[None, :], length)[-1][0])

    crossings = []
    for kind, event_time, pose, bracket in threshold_crossings(t, q, condition, point_condition, limit):
        position, _, _, _ = quality(model, tcp, pose[None, :], length)
        crossings.append({
            "kind": kind, "time_s": event_time, "sample_bracket_s": bracket,
            "time_before_segment_end_s": float(t[-1] - event_time),
            "q_deg": np.rad2deg(pose).tolist(),
            "tcp_shoulder_mm": (1000 * position[0]).tolist(),
            "tcp_display_world_mm": (1000 * (display.apply(position[0]) + origin)).tolist(),
        })
    arrays = {"time_s": t, "q_rad": q, "position_m": p, "tool_z": tool, "condition": condition,
              "sigma_min_m_per_rad": sigma, "collision": collision,
              "moveit_time_s": knots_t, "moveit_q_rad": knots_q}
    info = {
        "duration_s": float(t[-1]), "checked_states": len(t), "collision_states": int(collision.sum()),
        "near_states": int((condition >= limit).sum()), "start_condition": float(condition[0]),
        "end_condition": float(condition[-1]), "max_condition": float(condition.max()),
        "min_sigma_m_per_rad": float(sigma.min()), "min_joint_limit_margin_deg": margin,
        "endpoint_adjustment_rad": float(endpoint_adjustment), "threshold_crossings": crossings,
    }
    return arrays, info


def draw(all_paths, limit):
    fig, ax = plt.subplots(2, 2, figsize=(13, 7.6), layout="constrained")
    colors = ["#395eaa", "#2484ad", "#15916e", "#a96c24", "#6851a0"]
    for row, (name, phases) in enumerate(all_paths.items()):
        axis = ax[row, 0]
        elapsed = 0.
        for i, (phase, data) in enumerate(phases.items()):
            t = data["time_s"] + elapsed
            axis.plot(t, data["condition"], color=colors[i], label=phase.capitalize())
            axis.fill_between(t, limit, data["condition"], where=data["condition"] >= limit, color="#d25543", alpha=.28)
            elapsed = t[-1]
        axis.axhline(limit, color="#bc4f41", ls="--", lw=1)
        axis.set(title=f"{name.capitalize()} · full cycle", ylabel="Condition number",
                 xlabel="MoveIt time from zero (s)", ylim=(0, max(130, axis.get_ylim()[1])))
        if row == 0:
            axis.legend(loc="upper center", ncols=3, fontsize=8)

        axis = ax[row, 1]
        out, back = phases["outbound"], phases["return"]
        for label, data, color in (("Leaving zero", out, colors[0]), ("Approaching zero", back, colors[-1])):
            near_zero_time = data["time_s"] if label == "Leaving zero" else data["time_s"][-1] - data["time_s"]
            axis.plot(near_zero_time, data["condition"], label=label, color=color)
        axis.axhline(limit, color="#bc4f41", ls="--", lw=1)
        axis.axvline(0, color="#7c8490", lw=1)
        axis.set(xlabel="Time from / before zero (s)", ylabel="Condition number",
                 title="Outbound and return aligned at zero")
        axis.legend(fontsize=8)
    fig.savefig(VIS / "cycle_condition.png", dpi=160)
    plt.close(fig)


def main():
    conf = yaml.safe_load((PHASE / "config/analysis_config.yaml").read_text())
    settings = conf["task_jacobian"]
    length, limit = settings["characteristic_length_m"], 1. / settings["near_singular_ratio"]
    display = Rotation.from_euler("xyz", conf["upright_display"]["rpy_rad"])
    origin = np.asarray(conf["upright_display"]["xyz_m"])
    model, tcp = audited_model()
    zero = np.zeros(5)
    np.testing.assert_array_equal(model.home, zero)
    with np.load(PHASE / "data/joint_samples/sobol.npz") as data:
        bounds = data["limits_rad"]
    grasp_report = json.loads((GRASPS / "summary.json").read_text())
    paths, summaries = {}, {}
    rclpy.init()
    node = rclpy.create_node("phase8_grasp_cycle_plan")
    try:
        hashes = active_model(node, bounds)
        if any(grasp_report[key] != value for key, value in hashes.items()):
            raise RuntimeError("Archived grasp and current MoveIt model differ")
        client = node.create_client(GetMotionPlan, "/plan_kinematic_path")
        if not client.wait_for_service(timeout_sec=8):
            raise RuntimeError("MoveIt planner unavailable")
        for name, original in grasp_report["scenarios"].items():
            with np.load(GRASPS / f"{name}.npz") as data:
                inner = {phase: {key.removeprefix(f"{phase}_"): data[key]
                                 for key in data.files if key.startswith(f"{phase}_")}
                         for phase in PHASES[1:-1]}
            pre, withdrawn = inner["approach"]["q_rad"][0], inner["retreat"]["q_rad"][-1]
            outbound, start_info = audit_transit(
                node, client, f"{name} outbound", zero, pre, model, tcp, bounds, length, limit, display, origin)
            back, end_info = audit_transit(
                node, client, f"{name} return", withdrawn, zero, model, tcp, bounds, length, limit, display, origin)
            phases = {"outbound": outbound, **inner, "return": back}
            paths[name] = phases
            elapsed = 0.
            records = {"outbound": start_info, **original["phases"], "return": end_info}
            for phase, data in phases.items():
                for item in records[phase].get("threshold_crossings", []):
                    item["cycle_time_s"] = elapsed + item["time_s"]
                elapsed += data["time_s"][-1]
            for left, right in zip(PHASES[:-1], PHASES[1:], strict=True):
                np.testing.assert_array_equal(phases[left]["q_rad"][-1], phases[right]["q_rad"][0])
            np.testing.assert_array_equal(outbound["q_rad"][0], zero)
            np.testing.assert_array_equal(back["q_rad"][-1], zero)
            summaries[name] = {**original, "phases": records, "cycle_duration_s": float(elapsed)}
            print(name, json.dumps({"outbound": start_info, "return": end_info}), flush=True)
    finally:
        node.destroy_node()
        rclpy.shutdown()

    OUT.mkdir(exist_ok=True)
    VIS.mkdir(exist_ok=True)
    for name, phases in paths.items():
        np.savez_compressed(OUT / f"{name}.npz", **{
            f"{phase}_{key}": data for phase, items in phases.items() for key, data in items.items()
        })
    report = {
        **hashes, "planner": grasp_report["planner"],
        "check_step_max_deg": CHECK_ANGLE_DEG, "check_step_max_s": CHECK_TIME_S,
        "characteristic_length_m": length, "near_condition_threshold": limit,
        "phases": list(PHASES), "scenarios": summaries,
    }
    (OUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    draw(paths, limit)


if __name__ == "__main__":
    main()
