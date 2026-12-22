"""Compare recorded occlusion recovery transitions in the existing RViz exercise."""

from hashlib import sha256
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rclpy

from collision_filter import live_collisions
from diagnose_position_preview import classify, error_distribution
from plan_grasp_paths import active_model, densify
from solve_position_preview import OUT, PROJECT, RECORDING, WORKSPACE, solve_frame, tcp_position
from workspace_core import audited_model, evaluate_batch

DATA = PROJECT / "data/recovery_preview"
VIS = PROJECT / "visualization/recovery_preview"
DURATIONS_S = (0., .10, .20, .30)
ERROR_BAND_MM = 5.


def recovery_targets(duration, t, status, raw, q_initial, settings, model, tcp, bounds):
    q = q_initial.copy()
    lower_limit = bounds[:, 0] + np.deg2rad(settings["joint_limit_margin_deg"])
    upper_limit = bounds[:, 1] - np.deg2rad(settings["joint_limit_margin_deg"])
    commands = raw.copy()
    positions, saturations = [], []
    start_time = None
    for i, state in enumerate(status):
        capped = False
        if state == "tracking":
            if i and status[i-1] == "arm_low_confidence":
                start_time = t[i]
                held = tcp_position(model, tcp, q)
            if duration > 0 and start_time is not None and t[i] - start_time < duration:
                phase = (t[i] - start_time) / duration
                blend = phase * phase * (3 - 2 * phase)
                commands[i] = held + blend * (raw[i] - held)
            step = np.deg2rad(settings["visual_step_limit_deg_per_s"] * (t[i] - t[i-1]))
            previous = q
            q = solve_frame(model, tcp, commands[i], previous, np.maximum(lower_limit, previous - step),
                            np.minimum(upper_limit, previous + step), settings["posture_weight_m_per_rad"])
            capped = bool(np.isclose(np.abs(q - previous), step, atol=1e-7, rtol=0).any())
        elif state == "arm_low_confidence":
            start_time = None
        positions.append(q.copy())
        saturations.append(capped)
    return np.array(positions), commands, np.array(saturations)


def stats(t, q, cmd, raw, actual, tracked, recovery, gaps, capped, checked):
    error = np.linalg.norm(raw - actual, axis=1) * 1000
    internal = np.linalg.norm(cmd - actual, axis=1) * 1000
    step = np.r_[0., np.max(np.abs(np.diff(np.rad2deg(q), axis=0)), axis=1)]
    events = []
    for gap in gaps:
        i = gap["resume_frame"]
        remaining = np.flatnonzero(~tracked[i:])
        end = i + remaining[0] if len(remaining) else len(t)
        reached = np.flatnonzero(error[i:end] <= ERROR_BAND_MM)
        event = {
            "source_time_s": float(t[i]),
            "command_jump_from_held_mm": float(np.linalg.norm(cmd[i] - actual[i-1]) * 1000),
            "raw_target_error_at_resume_mm": float(error[i]),
            "first_joint_step_deg": float(step[i]),
            "first_time_within_5mm_s": float(t[i + reached[0]] - t[i]) if len(reached) else None,
            "initial_window_p95_mm": float(np.percentile(error[i:min(end, np.searchsorted(t, t[i] + .20, side="right"))], 95)),
        }
        events.append(event)
    return {
        "raw_target_error": error_distribution(error[tracked]),
        "internal_target_error": error_distribution(internal[tracked]),
        "first_0_20_s_recovery_error": error_distribution(error[recovery]),
        "max_joint_step_deg": float(step.max()),
        "frames_at_step_limit": int(capped.sum()), "trusted_frames": int(tracked.sum()),
        "dense_states_checked": checked, "dense_collision_states": 0, "recovery_events": events,
    }


def plot(t, variants, raw, status, gaps):
    fig, axs = plt.subplots(3, 1, figsize=(10, 8.2), sharex=True, layout="constrained")
    colors = ["#445164", "#2676ae", "#087e62", "#a85c2e"]
    for color, (key, (q, cmd, actual, measured)) in zip(colors, variants.items(), strict=True):
        xx = np.linalg.norm(raw - actual, axis=1) * 1000
        delta = np.r_[np.nan, np.rad2deg(np.max(np.abs(np.diff(q, axis=0)), axis=1))]
        # This curve exposes how far the displayed transition target has moved from the raw target.
        blend_offset = np.linalg.norm(raw - cmd, axis=1) * 1000
        label = "Direct" if key == "direct" else f"{key[:3]} ms blend"
        axs[0].plot(t, xx, color=color, label=label)
        axs[1].plot(t, blend_offset, color=color)
        axs[2].plot(t, delta, color=color)
    axs[0].set(title="Same recording and joint bounds · recovery comparison",
               ylabel="Raw TCP error (mm)")
    axs[0].legend(ncols=4, fontsize=8)
    axs[1].set(ylabel="Raw / blended target\nseparation (mm)")
    axs[2].set(ylabel="Max joint step (deg)", xlabel="Recording time (s)")
    for ax in axs:
        ax.fill_between(t, 0, 1, where=status == "arm_low_confidence", transform=ax.get_xaxis_transform(),
                        color="#9ba7b4", step="mid", alpha=.25, zorder=0)
        for gap in gaps:
            ax.axvline(gap["resume_s"], color="#666666", ls=":", lw=.8)
        ax.grid(alpha=.2)
    fig.savefig(VIS / "recovery_comparison.png", dpi=165)
    plt.close(fig)


def main():
    settings = json.loads((OUT / "summary.json").read_text())
    if sha256(RECORDING.read_bytes()).hexdigest() != settings["source_sha256"]:
        raise RuntimeError("Recording differs from the archived preview")
    with np.load(OUT / "recorded_tcp_preview.npz") as data:
        t, raw, status, original, capped_old = (data[key] for key in (
            "source_time_s", "target_shoulder_m", "status", "position_preview_rad", "step_bound_active"))
    tracked = status == "tracking"
    cohorts, _, gaps = classify(t, status, raw)
    ref = original[0]
    model, tcp = audited_model()
    with np.load(WORKSPACE / "data/joint_samples/sobol.npz") as data:
        bounds = data["limits_rad"]
    variants = {}
    hashes = None
    rclpy.init()
    node = rclpy.create_node("phase9_recovery_comparison")
    try:
        hashes = active_model(node, bounds)
        if any(value != settings[key] for key, value in hashes.items()):
            raise RuntimeError("Live simulation differs from the archived preview")
        for duration in DURATIONS_S:
            name = "direct" if duration == 0 else f"{round(duration * 1000)}ms"
            q, target, capped = recovery_targets(duration, t, status, raw, ref, settings, model, tcp, bounds)
            if duration == 0:
                np.testing.assert_allclose(original, q, atol=1e-10, rtol=0)
                np.testing.assert_array_equal(capped_old, capped)
            actual, _ = evaluate_batch(model, tcp, q)
            _, dense = densify(t, q)
            if np.any(dense < bounds[:, 0]) or np.any(dense > bounds[:, 1]):
                raise RuntimeError(f"{name} exceeds the provisional limits")
            collision = live_collisions(node, dense)
            if collision.any():
                raise RuntimeError(f"{name} has {int(collision.sum())} invalid sampled states")
            measured = stats(t, q, target, raw, actual, tracked, cohorts["recovery"], gaps, capped, len(dense))
            variants[name] = (q, target, actual, measured)
            print(name, json.dumps(measured), flush=True)
    finally:
        node.destroy_node()
        rclpy.shutdown()

    DATA.mkdir(exist_ok=True)
    VIS.mkdir(exist_ok=True)
    for key, (q, cmd, actual, _) in variants.items():
        np.savez_compressed(DATA / f"{key}.npz", source_time_s=t, position_preview_rad=q,
                            target_shoulder_m=raw, command_shoulder_m=cmd,
                            actual_shoulder_m=actual, status=status)
    report = {
        **hashes, "source_sha256": settings["source_sha256"], "displacement_scale": settings["displacement_scale"],
        "visual_step_limit_deg_per_s": settings["visual_step_limit_deg_per_s"], "recovery_error_band_mm": ERROR_BAND_MM,
        "check_step_max_s": settings["check_step_max_s"], "check_step_max_deg": settings["check_step_max_deg"],
        "variants": {key: val[3] for key, val in variants.items()},
    }
    (DATA / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    plot(t, variants, raw, status, gaps)


if __name__ == "__main__":
    main()
