"""Run the two time scales of an archived, unarmed arm-circle recording in simulation."""

from copy import deepcopy
from hashlib import sha256
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rclpy
from scipy.spatial.transform import Rotation

from collision_filter import live_collisions
from compare_recovery_preview import recovery_targets
from diagnose_position_preview import classify, error_distribution
from human_arm import DiagnosticPreview, measure_arm, read_frames
from plan_grasp_paths import active_model, densify
from solve_position_preview import OUT, PROJECT, WORKSPACE, rescale_settings, tcp_position
from workspace_core import audited_model, evaluate_batch

DATA = PROJECT / "data/real_arm_circle"
VIS = PROJECT / "visualization/real_arm_circle"
OCCLUSION_S = (3.60, 4.07)
COMMON_RATE_HZ = 30


def observations(frames, model, tool, reference, cfg, display, masked):
    neutral = DiagnosticPreview(cfg["neutral_frames"])
    anchor = tcp_position(model, tool, reference)
    raw = np.full((len(frames), 3), np.nan)
    state = []
    for i, frame in enumerate(frames):
        if masked and OCCLUSION_S[0] <= frame["source_time_ms"] / 1000 < OCCLUSION_S[1]:
            frame = deepcopy(frame)
            frame["landmarks"][f'{cfg["side"]}_wrist']["visibility"] = 0.
        result = neutral.update(measure_arm(frame, cfg["side"], cfg["confidence_threshold"]))
        displacement = result["displacement_m"]
        state.append(result["status"])
        if displacement is not None:
            raw[i] = anchor + cfg["displacement_scale"] * display.inv().apply(displacement)
    return raw, np.asarray(state)


def summarize(src_time, t, q, status, raw, actual, capped, dense, collisions, display):
    groups, _, gaps = classify(src_time, status, raw)
    valid = status == "tracking"
    recovery = groups["recovery"]
    moving = valid & ~recovery
    error = np.linalg.norm(raw - actual, axis=1) * 1000
    sample_t = np.arange(0, t[-1], 1 / COMMON_RATE_HZ)
    sample_t = np.r_[sample_t, t[-1]]
    common_q = np.column_stack([np.interp(sample_t, t, column) for column in q.T])
    events = []
    for g in gaps:
        i = g["resume_frame"]
        tail = np.flatnonzero(~valid[i:])
        end = i + tail[0] if len(tail) else len(t)
        near = np.flatnonzero(error[i:end] < 5.)
        events.append({**g, "resume_playback_s": float(t[i]),
                       "resume_error_mm": float(error[i]),
                       "first_error_under_5mm_playback_s": float(t[i+near[0]] - t[i]) if len(near) else None})
    world_goal = display.apply(raw)
    q_delta = np.abs(np.diff(np.rad2deg(q), axis=0))
    target_steps = np.linalg.norm(np.diff(raw,axis=0),axis=1)
    return {
        "source_duration_s": float(src_time[-1]), "playback_duration_s": float(t[-1]),
        "trusted_frames": int(valid.sum()),
        "neutral_frames": int((status == "calibrating").sum()),
        "low_confidence_frames": int((status == "arm_low_confidence").sum()),
        "continuous_error": error_distribution(error[moving]),
        "recovery_error": error_distribution(error[recovery]),
        "all_error": error_distribution(error[valid]),
        "reacquisitions": events, "frames_at_step_limit": int(capped.sum()),
        "max_source_observation_joint_step_deg": float(q_delta.max()),
        "max_joint_step_30hz_deg": float(np.max(np.abs(np.diff(np.rad2deg(common_q), axis=0)))),
        "max_preview_joint_rate_deg_s": float((q_delta / np.diff(t)[:, None]).max()),
        "peak_target_rate_mm_s": float(np.nanmax(target_steps / np.diff(t)) * 1000),
        "mapped_span_xyz_mm": (np.ptp(world_goal[valid], axis=0) * 1000).tolist(),
        "dense_states_checked": len(dense),
        "dense_collision_states": int(collisions.sum()),
    }


def plot(src, views, synthetic):
    fig, axs = plt.subplots(2, 2, figsize=(12, 7.1), layout="constrained")
    for row, (group, ax) in enumerate(zip(("clean", "masked"), axs[:, 0], strict=True)):
        for speed, col in (("original", "#4d6eb3"), ("half", "#0d8a63")):
            m = views[f"real-{group}-{speed}"]
            err = np.linalg.norm(m["target"] - m["actual"], axis=1) * 1000
            ax.plot(src, err, label=speed, color=col)
        if row:
            ax.axvspan(*OCCLUSION_S, color="#aab3bc", alpha=.28)
        ax.set(title=f"{'Observed recording' if row == 0 else 'Controlled missing-wrist window'}",
               xlabel="Source video time (s)", ylabel="TCP position error (mm)")
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    positions = np.arange(2)
    ax = axs[0, 1]
    for offset, kind, color in ((-.17, "original", "#4d6eb3"), (.17, "half", "#0d8a63")):
        actual = views[f"real-clean-{kind}"]["summary"]["all_error"]["p95_mm"]
        mock = synthetic["variants"]["normal-circle" if kind == "original" else "slow-circle"]["motion_error"]["p95_mm"]
        ax.bar(positions + offset, [mock, actual], width=.30, label=kind, color=color)
    ax.set(xticks=positions, xticklabels=["Synthetic", "Real recording"], ylabel="P95 error (mm)",
           title="P95 by input and speed")
    ax.legend(fontsize=8)
    axs[0, 1].grid(axis="y", alpha=.25)
    ax = axs[1, 1]
    for i, (name, v) in enumerate(views.items()):
        s = v["summary"]
        ax.bar(i, s["max_joint_step_30hz_deg"], color="#4d6eb3" if name.endswith("original") else "#0d8a63")
    ax.set(xticks=np.arange(4), xticklabels=["Original", "Half", "Masked\noriginal", "Masked\nhalf"],
           ylabel="Max joint step at 30 Hz (deg)", title="Common display sampling")
    ax.grid(axis="y", alpha=.25)
    fig.savefig(VIS / "real_circle_comparison.png", dpi=165)
    plt.close(fig)


def main():
    path = DATA / "pose_frames.jsonl"
    with path.open() as stream:
        frames = list(read_frames(stream))
    t = np.array([f["source_time_ms"] / 1000 for f in frames])
    cfg, upright = rescale_settings()
    baseline = json.loads((OUT / "summary.json").read_text())
    synthetic = json.loads((PROJECT / "data/continuous_preview/summary.json").read_text())
    display = Rotation.from_euler("xyz", upright["rpy_rad"])
    model, tool = audited_model()
    ref = np.deg2rad(cfg["reference_q_deg"])
    with np.load(WORKSPACE / "data/joint_samples/sobol.npz") as data:
        bounds = data["limits_rad"]
    views = {}
    VIS.mkdir(exist_ok=True)
    rclpy.init()
    node = rclpy.create_node("phase9_real_arm_circle_audit")
    try:
        hashes = active_model(node, bounds)
        if any(value != baseline[key] for key, value in hashes.items()):
            raise RuntimeError("MoveIt state is inconsistent with the baseline")
        for masked in (False, True):
            target, status = observations(frames, model, tool, ref, cfg, display, masked)
            for scale, speed in ((1., "original"), (2., "half")):
                name = f"real-{'masked' if masked else 'clean'}-{speed}"
                clock = t * scale
                q, _, capped = recovery_targets(0., clock, status, target, ref, cfg, model, tool, bounds)
                actual, _ = evaluate_batch(model, tool, q)
                _, dense = densify(clock, q)
                if np.any(dense < bounds[:, 0]) or np.any(dense > bounds[:, 1]):
                    raise RuntimeError(f"{name} exceeded provisional joint limits")
                collision = live_collisions(node, dense)
                info = summarize(t, clock, q, status, target, actual, capped, dense, collision, display)
                np.savez_compressed(DATA / f"{name}.npz", source_time_s=clock, position_preview_rad=q,
                                    target_shoulder_m=target, actual_shoulder_m=actual, status=status)
                views[name] = {"summary": info, "target": target, "actual": actual}
                print(name, json.dumps(info), flush=True)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    report = {**hashes, "raw_landmarks_sha256": sha256(path.read_bytes()).hexdigest(),
              "source_video_interval_s": [frames[0]["original_video_time_ms"] / 1000,
                                          frames[-1]["original_video_time_ms"] / 1000],
              "controlled_mask_window_s": list(OCCLUSION_S),
              "displacement_scale": cfg["displacement_scale"],
              "visual_step_limit_deg_per_s": cfg["visual_step_limit_deg_per_s"],
              "variants": {key: v["summary"] for key, v in views.items()}}
    (DATA / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    plot(t, views, synthetic)


if __name__ == "__main__":
    main()
