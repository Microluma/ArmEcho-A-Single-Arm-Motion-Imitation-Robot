"""Audit a large continuous arm-circle fixture in the unarmed RViz model."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rclpy
from scipy.spatial.transform import Rotation

from collision_filter import live_collisions
from diagnose_position_preview import error_distribution, independent_check
from human_arm import DiagnosticPreview, measure_arm, normed, pose_record
from plan_grasp_paths import active_model, densify
from solve_position_preview import OUT, PROJECT, WORKSPACE, rescale_settings, solve_frame, tcp_position
from workspace_core import audited_model, evaluate_batch

DATA = PROJECT / "data/continuous_preview"
VIS = PROJECT / "visualization/continuous_preview"
FPS = 30
NEUTRAL_S = .5
HOLD_S = .5
DURATIONS = {"normal-circle": 6., "slow-circle": 12.}


def wrist_fixture(phase):
    return np.array([
        .035 + .25 * np.sin(phase),
        .34 + .035 * np.sin(phase) + .035 * (1 - np.cos(phase)),
        -.19 + .24 * (1 - np.cos(phase)),
    ])


def elbow_from_lengths(shoulder, wrist):
    upper, forearm = .29, .26
    delta = wrist - shoulder
    distance = np.linalg.norm(delta)
    if not abs(upper - forearm) < distance < upper + forearm:
        raise ValueError(f"Synthetic wrist outside fixed arm lengths: {distance}")
    axis = delta / distance
    bend = np.array([0., 0., -1.])
    bend = normed(bend - (bend @ axis) * axis)
    projection = (upper**2 - forearm**2 + distance**2) / (2 * distance)
    return shoulder + projection * axis + np.sqrt(upper**2 - projection**2) * bend


def make_fixture(duration):
    shoulder = np.array([.18, 0, 0])
    base = {
        "left_shoulder": [-.18, 0, 0], "right_shoulder": shoulder,
        "left_elbow": [-.23, .11, -.24], "left_wrist": [-.27, .28, -.39],
        "left_hip": [-.14, 0, -.41], "right_hip": [.14, 0, -.41],
    }
    for i in range(round((NEUTRAL_S + duration + HOLD_S) * FPS) + 1):
        t = i / FPS
        s = np.clip((t - NEUTRAL_S) / duration, 0., 1.)
        phase = 4 * np.pi * s**2 * (3 - 2 * s)
        wrist = shoulder + wrist_fixture(phase)
        elbow = elbow_from_lengths(shoulder, wrist)
        points = {key: {"xyz_m": list(values), "visibility": 1., "presence": 1.}
                  for key, values in {**base, "right_elbow": elbow, "right_wrist": wrist}.items()}
        yield pose_record(i, round(1000 * t), points, "synthetic")


def follow(fixture, model, tcp, bounds, settings, display):
    t = np.array([f["source_time_ms"] for f in fixture]) / 1000
    baseline = DiagnosticPreview(settings["neutral_frames"])
    q = np.deg2rad(settings["reference_q_deg"])
    anchor = tcp_position(model, tcp, q)
    margin = np.deg2rad(settings["joint_limit_margin_deg"])
    lower, upper = bounds[:, 0] + margin, bounds[:, 1] - margin
    q_all, target, status, at_limit = [], [], [], []
    for i, frame in enumerate(fixture):
        arm = measure_arm(frame, settings["side"], settings["confidence_threshold"])
        preview = baseline.update(arm)
        movement = preview["displacement_m"]
        status.append(preview["status"])
        if movement is None:
            target.append(np.full(3, np.nan))
            at_limit.append(False)
        else:
            xyz = anchor + settings["displacement_scale"] * display.inv().apply(movement)
            prior = q
            step = np.deg2rad(settings["visual_step_limit_deg_per_s"] * (t[i] - t[i-1]))
            q = solve_frame(model, tcp, xyz, prior, np.maximum(lower, prior - step),
                            np.minimum(upper, prior + step), settings["posture_weight_m_per_rad"])
            at_limit.append(bool(np.isclose(np.abs(q - prior), step, atol=1e-7, rtol=0).any()))
            target.append(xyz)
        q_all.append(q.copy())
    return t, np.array(q_all), np.array(target), np.array(status), np.array(at_limit)


def measure(t, q, target, actual, status, capped, dense_q, collides, duration, bounds, display):
    move = (t >= NEUTRAL_S) & (t <= NEUTRAL_S + duration) & (status == "tracking")
    error = np.linalg.norm(target - actual, axis=1) * 1000
    steps = np.max(np.abs(np.diff(np.rad2deg(q), axis=0)), axis=1)
    peak = int(np.nanargmax(np.where(move, error, np.nan)))
    world = display.apply(target[move])
    rates = np.linalg.norm(np.diff(world, axis=0), axis=1) * 1000 / np.diff(t[move])
    return {
        "motion_duration_s": duration,
        "motion_error": error_distribution(error[move]),
        "motion_rms_mm": float(np.sqrt(np.mean(error[move] ** 2))),
        "maximum_error_source_time_s": float(t[peak]),
        "target_peak_to_peak_display_mm": (np.ptp(world, axis=0) * 1000).tolist(),
        "target_path_length_mm": float(np.linalg.norm(np.diff(world, axis=0), axis=1).sum()*1000),
        "maximum_target_rate_mm_s": float(rates.max()),
        "max_joint_step_deg": float(steps.max()),
        "moving_frames_at_step_limit": int((capped & move).sum()),
        "final_tcp_residual_mm": float(error[-1]),
        "min_joint_limit_margin_deg": float(np.rad2deg(np.min(
            np.minimum(dense_q - bounds[:, 0], bounds[:, 1] - dense_q)))),
        "dense_states_checked": len(dense_q),
        "dense_collision_states": int(collides.sum()),
    }


def draw(scenes, display):
    fig, axes = plt.subplots(2, 2, figsize=(11.3, 7.5), layout="constrained")
    for i, (name, (t, q, target, actual, status, info)) in enumerate(scenes.items()):
        target_r = display.apply(target - actual[0]) * 1000
        actual_r = display.apply(actual - actual[0]) * 1000
        ax = axes[i, 0]
        ax.plot(target_r[:, 0], target_r[:, 2], color="#2878a7", label="Target")
        ax.plot(actual_r[:, 0], actual_r[:, 2], color="#0d9163", ls="--", label="Model TCP")
        ax.set(title=f"{name.split('-')[0].capitalize()} · XZ displacement", xlabel="X (mm)", ylabel="Z (mm)",
               xlim=(-85, 85), ylim=(-8, 157), aspect="equal")
        ax.legend(loc="upper center", fontsize=8)
        ax = axes[i, 1]
        error = np.linalg.norm(target - actual, axis=1) * 1000
        ax.plot(t, error, color="#78519c")
        ax.axvspan(NEUTRAL_S, NEUTRAL_S + info["motion_duration_s"], color="#d0d6dc", alpha=.25)
        ax.set(xlabel="Recording time (s)", ylabel="Position error (mm)",
               title=f"Motion P95 · {info['motion_error']['p95_mm']:.2f} mm")
        ax.grid(alpha=.2)
    fig.savefig(VIS / "continuous_comparison.png", dpi=160)
    plt.close(fig)


def main():
    settings, upright = rescale_settings()
    archive = json.loads((OUT / "summary.json").read_text())
    display = Rotation.from_euler("xyz", upright["rpy_rad"])
    model, tcp = audited_model()
    with np.load(WORKSPACE / "data/joint_samples/sobol.npz") as data:
        bounds = data["limits_rad"]
    DATA.mkdir(exist_ok=True)
    VIS.mkdir(exist_ok=True)
    scenes = {}
    rclpy.init()
    node = rclpy.create_node("phase9_continuous_offline_audit")
    try:
        hashes = active_model(node, bounds)
        if any(value != archive[key] for key, value in hashes.items()):
            raise RuntimeError("MoveIt model differs from the archived preview")
        witness_summary = None
        for name, duration in DURATIONS.items():
            fixture = list(make_fixture(duration))
            t, q, target, status, capped = follow(fixture, model, tcp, bounds, settings, display)
            actual, _ = evaluate_batch(model, tcp, q)
            _, dense = densify(t, q)
            if np.any(dense < bounds[:, 0]) or np.any(dense > bounds[:, 1]):
                raise RuntimeError(f"{name} exceeds provisional limits")
            collisions = live_collisions(node, dense)
            measured = measure(t, q, target, actual, status, capped, dense, collisions,
                               duration, bounds, display)
            scenes[name] = (t, q, target, actual, status, measured)
            if witness_summary is None:
                moving = np.flatnonzero((t >= NEUTRAL_S) & (t <= NEUTRAL_S + duration))
                reserve = np.deg2rad(settings["joint_limit_margin_deg"])
                static = np.array([independent_check(model, tcp, target[i], q[i],
                                                     bounds[:, 0] + reserve, bounds[:, 1] - reserve)
                                   for i in moving])
                point_error = np.linalg.norm(evaluate_batch(model, tcp, static)[0] - target[moving], axis=1) * 1000
                witness_collision = live_collisions(node, static)
                witness_summary = {
                    "checked_poses": len(moving), "collision_poses": int(witness_collision.sum()),
                    "poses_within_1mm_and_no_collision": int(((point_error <= 1) & ~witness_collision).sum()),
                    "max_static_error_mm": float(point_error.max()),
                }
            with (DATA / f"{name}.jsonl").open("w") as file:
                for frame in fixture:
                    file.write(json.dumps(frame) + "\n")
            np.savez_compressed(DATA / f"{name}.npz", source_time_s=t, position_preview_rad=q,
                                target_shoulder_m=target, actual_shoulder_m=actual, status=status)
            print(name, json.dumps(measured), flush=True)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    report = {**hashes, "fixture": "synthetic two continuous arm circles",
              "displacement_scale": settings["displacement_scale"],
              "visual_step_limit_deg_per_s": settings["visual_step_limit_deg_per_s"], "fps": FPS,
              "static_pose_check": witness_summary,
              "variants": {name: scene[-1] for name, scene in scenes.items()}}
    (DATA / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Static poses:", json.dumps(witness_summary))
    draw(scenes, display)


if __name__ == "__main__":
    main()
