"""Default Phase 9 retargeting: posture-following imitation with forearm roll (J1-J5).

J1-J4 drive the robot's upper-arm and forearm unit directions onto the human arm
measured in the torso frame; J5 (forearm roll) follows the human hand roll about
the forearm axis, estimated from the pinky -> index hand landmarks relative to
the elbow bend plane, low-pass filtered and rate limited like the arm joints.

    residual(q) = [ (u_r(q) - u_h) , (f_r(q) - f_h) , prior_weight * (q - q_prev) ]

Inputs : <session>/pose_frames.jsonl (+ capture.json, optional hip_recovery hints)
Outputs: <out>/preview_summary.json, <out>/local_tcp_preview.npz (replay format)

This is the default mapping of `validate_local_position.py` (`--mapping posture`);
the legacy TCP-position mapping stays available through `--mapping position`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import yaml

from analyze_validation_session import find_hints, image_scale, read_session
from arm5dof.limits import load_limits
from arm5dof.poe import forward_kinematics
from human_arm import measure_forearm_roll
from pose_gate import CONFIDENCE, track_signals

PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT.parent / "Phase8_Workspace_Analysis"

# Single source of truth: config/limits.yaml profile "geometric" (CAD prescan
# boundaries shrunk by safety_margin_deg). Kept as a module constant for the
# existing call sites and report fields.
GEOMETRIC_LIMITS_DEG = load_limits().profile("geometric").bounds_array("deg")
DIRECTION_WEIGHT = 1.0
ROLL_CUTOFF_HZ = 3.0
ROLL_FILTER_MODES = ("lowpass", "one_euro")
DEFAULT_ROLL_FILTER = "one_euro"
ONE_EURO_MIN_CUTOFF_HZ = 1.5
ONE_EURO_BETA = 0.08
ONE_EURO_D_CUTOFF_HZ = 1.0
J5_REFERENCE_DEG = 0.0
DEFAULT_RATE_DEG_S = 400.0
DEFAULT_PRIOR_WEIGHT = .002
# Branch boundary is kept this far away from the collinear elbow pose, where
# the bend plane (and therefore robot_hand_roll) becomes singular.
ELBOW_BRANCH_EPSILON_DEG = 0.1
# Below this many valid samples in the neutral window the roll neutral (and a
# calibrated J5 zero derived from it) is still computed, but flagged in reports.
ROLL_MIN_NEUTRAL_SAMPLES = 3


def wrap_deg(angle):
    """Wrap an angle (or array) in degrees to [-180, 180)."""
    return (np.asarray(angle, dtype=float) + 180.) % 360. - 180.


def settings():
    preview = yaml.safe_load((PROJECT / "config/position_preview.yaml").read_text())
    phase8 = yaml.safe_load((WORKSPACE / "config/analysis_config.yaml").read_text())
    return preview, phase8["upright_display"]


def transform_torso_segment(segment, *, mirror=False, front_flip=False):
    """Map a torso-frame (right, forward, up) direction pair to the target frame.

    ``mirror`` reflects left-right (right arm -> left arm).  ``front_flip``
    turns 180 deg about the vertical (up) axis so human forward maps to the
    robot front; it must never flip the up axis (doing the turn in base_link
    coordinates would roll about display-y instead and invert up/down).
    """
    out = np.array(segment, dtype=float, copy=True)
    if mirror:
        out[:, 0] *= -1.0
    if front_flip:
        out[:, :2] *= -1.0
    return out


def elbow_straight_q4(shape):
    """J4 angle (rad) at which the upper arm and forearm links are collinear.

    The search interval is the configured geometric J4 range from limits.yaml
    (derived CAD prescan bounds), not a hard-coded window.  It intentionally
    does not depend on the ``limits`` profile passed to ``solve()``: the
    straight-elbow pose is a property of the kinematic model, and the current
    simulation profile's J4 range contains the same root.  The reported field
    keeps the geometric value even when another profile is solved.
    """
    from scipy.optimize import minimize_scalar

    lower, upper = np.deg2rad(GEOMETRIC_LIMITS_DEG[3])

    def bend(q4):
        probe = np.zeros(5)
        probe[3] = q4
        u, f = shape.tcp_and_segments(probe)[1]
        return float(np.arccos(np.clip(u @ f, -1., 1.)))

    return float(minimize_scalar(bend, bounds=(lower, upper), method="bounded",
                                 options={"xatol": 1e-10}).x)


def elbow_branch_limits(lower, upper, straight_q4, elbow_branch,
                        epsilon_deg=ELBOW_BRANCH_EPSILON_DEG):
    """Copy joint bounds with J4 restricted to one elbow branch.

    The branch boundary excludes the collinear pose by ``epsilon_deg`` so the
    solver never sits on the singular bend plane where robot_hand_roll is
    numerically undefined.
    """
    low = np.array(lower, dtype=float, copy=True)
    high = np.array(upper, dtype=float, copy=True)
    if elbow_branch == "any":
        return low, high
    if elbow_branch not in ("positive", "negative"):
        raise ValueError(f"Unknown elbow_branch: {elbow_branch}")
    epsilon = np.deg2rad(float(epsilon_deg))
    if elbow_branch == "positive":
        low[3] = max(low[3], straight_q4 + epsilon)
    else:
        high[3] = min(high[3], straight_q4 - epsilon)
    if low[3] > high[3]:
        raise ValueError(f"elbow_branch {elbow_branch} leaves no valid J4 range")
    return low, high


def fit_directions(shape, seed, target, bias, prior_weight, lower, upper, max_nfev=120):
    """Least-squares fit of q to the two unit segment directions with a prior on bias."""
    def residual(q):
        return np.r_[(shape.tcp_and_segments(q)[1] - target).ravel(), prior_weight * (q - bias)]

    def jacobian(q):
        return np.vstack((shape.tcp_and_segments(q)[3].reshape(6, 5), prior_weight * np.eye(5)))

    seed = np.clip(seed, lower, upper)
    return least_squares(residual, seed, jac=jacobian, bounds=(lower, upper),
                         ftol=1e-9, xtol=1e-9, gtol=1e-9, max_nfev=max_nfev)


def direction_error(shape, q, target):
    u = shape.tcp_and_segments(q)[1]
    return float(np.linalg.norm(u - target))


def angular_deg(a, b):
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.rad2deg(np.arccos(np.clip((a * b).sum(-1), -1, 1)))


def calibrate(shape, neutral, lower, upper, seeds):
    """Pick a start posture that matches the human neutral arm shape with margin."""
    candidates = []
    for seed in seeds:
        result = fit_directions(shape, seed, neutral, seed, 0.0, lower, upper, max_nfev=100)
        if not np.isfinite(result.x).all():
            continue
        error = direction_error(shape, result.x, neutral)
        margin = float(np.min(np.minimum(result.x - lower, upper - result.x)))
        candidates.append((error, margin, result.x.copy()))
    if not candidates:
        raise RuntimeError("No finite posture calibration found")
    good = [candidate for candidate in candidates if candidate[0] < 0.003]
    error, margin, solution = max(good, key=lambda c: c[1]) if good else min(candidates, key=lambda c: c[0])
    return solution, error, float(np.rad2deg(margin))


def robot_hand_roll(shape, model, q):
    """Signed roll (deg) of the tool0 x-axis about the forearm relative to the bend plane."""
    segments = shape.tcp_and_segments(q)[1]
    forearm = segments[1]
    normal = np.cross(segments[0], forearm)
    normal /= np.linalg.norm(normal)
    hand = forward_kinematics(model, q)[:3, 0]
    hand = hand - (hand @ forearm) * forearm
    hand /= np.linalg.norm(hand)
    return float(np.rad2deg(np.arctan2(np.cross(normal, hand) @ forearm, normal @ hand)))


def j5_sign(shape, model, q):
    """+1 when a positive J5 rotation increases the hand roll measured by robot_hand_roll."""
    probe = np.asarray(q, dtype=float).copy()
    probe[4] += np.deg2rad(1.)
    delta = robot_hand_roll(shape, model, probe) - robot_hand_roll(shape, model, q)
    return 1. if float(wrap_deg(delta)) > 0 else -1.


def aligned_j5_reference_deg(shape, model, q0, human_neutral_deg, mirror,
                             base_deg=J5_REFERENCE_DEG):
    """J5 reference that aligns the fist/tool axis with the (mirrored) human hand.

    Both axes are directed: the human side uses pinky -> index and the robot
    side uses tool0 +x, with the elbow bend-plane normal as zero roll (see
    human_arm.measure_forearm_roll).  The offset is therefore resolved modulo
    360 degrees; folding into +-90 degrees would align the undirected line and
    can flip the wrist by 180 degrees when the mirrored target crosses the
    vertical plane.
    """
    probe = np.asarray(q0, dtype=float).copy()
    probe[4] = np.deg2rad(base_deg)
    current = robot_hand_roll(shape, model, probe)
    target = -human_neutral_deg if mirror else human_neutral_deg
    error = float(wrap_deg(target - current))
    sign = j5_sign(shape, model, probe)
    return float(wrap_deg(base_deg + error / sign))


def circular_median_deg(samples):
    """Circular median (deg) of finite angles; NaN when the sample is empty."""
    sample = np.asarray(samples, dtype=float)
    sample = sample[np.isfinite(sample)]
    if len(sample) == 0:
        return np.nan
    radians = np.deg2rad(sample)
    return float(np.rad2deg(np.arctan2(np.median(np.sin(radians)), np.median(np.cos(radians)))))


def roll_neutral_deg(window_phi, fallback_phi=None,
                     min_samples=ROLL_MIN_NEUTRAL_SAMPLES):
    """Roll neutral from the calibration window, with explicit sample metadata.

    Uses the finite samples in the window; only when the window has none does
    it fall back to the supplied samples (whole recording offline, frames seen
    so far online).  Windows with fewer than ``min_samples`` valid samples are
    still used for backward compatibility but flagged with ``low_sample`` and
    ``warning`` so single-frame noise is never silently treated as a reliable
    neutral.  Shared by the batch solver and PostureEngine.
    """
    window = np.asarray(window_phi, dtype=float)
    sample = window[np.isfinite(window)]
    source = "window"
    if len(sample) == 0:
        fallback = np.asarray([] if fallback_phi is None else fallback_phi, dtype=float)
        sample = fallback[np.isfinite(fallback)]
        source = "fallback" if len(sample) else "none"
    if len(sample) == 0:
        return {"neutral_deg": np.nan, "source": "none", "samples": 0,
                "low_sample": False, "warning": None}
    low = len(sample) < int(min_samples)
    warning = (f"roll neutral uses only {len(sample)} valid sample(s) "
               f"(recommended >= {int(min_samples)})") if low else None
    return {"neutral_deg": circular_median_deg(sample), "source": source,
            "samples": int(len(sample)), "low_sample": bool(low), "warning": warning}


def roll_targets(hints, window, side="right", confidence=CONFIDENCE):
    """Human forearm roll per frame (deg) and the neutral-relative delta series."""
    count = len(hints)
    phi = np.full(count, np.nan)
    for i, frame in enumerate(hints):
        observation = measure_forearm_roll(frame, side, confidence)
        if observation["status"] == "visible":
            phi[i] = observation["roll_deg"]
    finite = np.isfinite(phi)
    neutral_info = roll_neutral_deg(phi[window], phi[finite])
    neutral = neutral_info["neutral_deg"]
    meta = {"neutral_source": neutral_info["source"],
            "neutral_samples": neutral_info["samples"],
            "neutral_low_sample": neutral_info["low_sample"],
            "neutral_warning": neutral_info["warning"]}
    if not np.isfinite(neutral):
        return {"neutral_deg": np.nan, "phi_deg": phi, "delta_deg": np.full(count, np.nan),
                "valid_frames": int(finite.sum()), **meta}
    delta = np.full(count, np.nan)
    delta[finite] = wrap_deg(phi[finite] - neutral)
    return {"neutral_deg": neutral, "phi_deg": phi, "delta_deg": delta,
            "valid_frames": int(finite.sum()), **meta}


class OneEuroRollFilter:
    """Causal One-Euro low-pass on wrapped angle deltas (degrees).

    cutoff_hz = min_cutoff_hz + beta * |rate|, where rate is the low-passed
    angular rate (deg/s).  Fast forearm flips raise the cutoff (less lag);
    slow/static input stays near min_cutoff_hz (more jitter suppression).
    NaN targets hold the last output; the first finite target initializes the
    filter directly.
    """

    def __init__(self, min_cutoff_hz=ONE_EURO_MIN_CUTOFF_HZ, beta=ONE_EURO_BETA,
                 d_cutoff_hz=ONE_EURO_D_CUTOFF_HZ):
        self.min_cutoff_hz = float(min_cutoff_hz)
        self.beta = float(beta)
        self.d_cutoff_hz = float(d_cutoff_hz)
        self.value = 0.0
        self.rate = 0.0
        self.started = False

    @staticmethod
    def _alpha(cutoff_hz, dt):
        tau = 1.0 / (2.0 * np.pi * max(cutoff_hz, 1e-6))
        return 1.0 / (1.0 + tau / dt)

    def update(self, target_deg, dt):
        if np.isfinite(target_deg):
            target = float(target_deg)
            if not self.started:
                self.value = target
                self.rate = 0.0
                self.started = True
            else:
                dt = min(max(float(dt), 1e-4), 0.1)
                rate = float(wrap_deg(target - self.value)) / dt
                alpha_d = self._alpha(self.d_cutoff_hz, dt)
                self.rate = alpha_d * rate + (1.0 - alpha_d) * self.rate
                cutoff = self.min_cutoff_hz + self.beta * abs(self.rate)
                alpha = self._alpha(cutoff, dt)
                self.value = self.value + alpha * float(wrap_deg(target - self.value))
        return float(wrap_deg(self.value))


def filter_roll(target, t, cutoff_hz=ROLL_CUTOFF_HZ, *, mode="lowpass",
                min_cutoff_hz=ONE_EURO_MIN_CUTOFF_HZ, beta=ONE_EURO_BETA,
                d_cutoff_hz=ONE_EURO_D_CUTOFF_HZ):
    """Causal smoothing over wrapped deltas; NaN stretches hold the last value.

    mode="lowpass": fixed first-order low-pass at cutoff_hz (RT-05 baseline).
    mode="one_euro": adaptive One-Euro filter (default in solve()/engine).
    """
    out = np.zeros(len(t))
    if mode == "lowpass":
        value = 0.
        for i in range(len(t)):
            if np.isfinite(target[i]):
                dt = min(t[i] - t[i - 1], 1. / 30.) if i else 0.
                alpha = 1. if dt <= 0 else 1. - np.exp(-2. * np.pi * cutoff_hz * dt)
                value += alpha * float(wrap_deg(target[i] - value))
            out[i] = value
        return out
    if mode == "one_euro":
        filt = OneEuroRollFilter(min_cutoff_hz, beta, d_cutoff_hz)
        for i in range(len(t)):
            dt = t[i] - t[i - 1] if i else 0.
            out[i] = filt.update(target[i], dt)
        return out
    raise ValueError(f"Unknown roll filter mode: {mode}")


def component_similarity(error_deg):
    error = np.asarray(error_deg, dtype=float)
    return float(np.mean(np.clip(1. - error / 90., 0., 1.)))


def similarity_summary(upper_error, forearm_error, elbow_error, roll_error):
    block = {
        "definition": "per frame clip(1 - |error| / 90 deg, 0, 1) averaged; full = mean(upper, forearm, elbow, roll)",
        "upper": component_similarity(upper_error),
        "forearm": component_similarity(forearm_error),
        "elbow": component_similarity(elbow_error),
    }
    block["arm_shape"] = float(np.mean([block["upper"], block["forearm"], block["elbow"]]))
    if roll_error is not None and len(roll_error):
        block["roll"] = component_similarity(roll_error)
        block["full"] = float(np.mean([block["upper"], block["forearm"], block["elbow"], block["roll"]]))
    else:
        block["roll"] = None
        block["full"] = block["arm_shape"]
    return block


def solve(session, *, rate_limit_deg_s=DEFAULT_RATE_DEG_S, prior_weight=DEFAULT_PRIOR_WEIGHT,
          limits="geometric", hold_j5=False, audit=True, timing=None,
          roll_filter=DEFAULT_ROLL_FILTER, side=None, mirror=False, front_flip=False,
          elbow_branch="any", neutral_frames=None, calibrate_j5_zero=False,
          wrist_gate=True):
    """Compute the posture-follow trajectory (J1-J5) and its metrics.

    When ``timing`` is a dict it is filled with the seconds spent in each stage
    (``read_parse``, ``gate_track``, ``setup``, ``targets_neutral``,
    ``calibration``, ``roll_targets``, ``solve_loop``, ``evaluate``,
    ``densify``, ``collision_setup``, ``collision_check``, ``metrics``) plus
    per-frame lists ``gate_frames`` and ``solve_frames``. Measurement only:
    the trajectory and report are identical with or without it.
    """
    from align_recorded_posture import ShapeModel
    from collision_filter import live_collisions
    from plan_grasp_paths import CHECK_ANGLE_DEG, CHECK_TIME_S, active_model, densify
    from workspace_core import audited_model, evaluate_batch

    timed = timing is not None
    if timed:
        last_lap = perf_counter()
        timing.setdefault("gate_frames", [])
        timing.setdefault("solve_frames", [])

    def lap(name):
        nonlocal last_lap
        if not timed:
            return
        now = perf_counter()
        timing[name] = timing.get(name, 0.) + (now - last_lap)
        last_lap = now

    frames, t, stages = read_session(session)
    lap("read_parse")
    hints, hint_source = find_hints(session, frames)
    preview_cfg, upright = settings()
    if side is None:
        side = preview_cfg.get("side", "right")
    if neutral_frames is None:
        neutral_frames = int(preview_cfg.get("neutral_frames", 12))
    if int(neutral_frames) < 1:
        raise ValueError("neutral_frames must be positive")
    neutral_frames = int(neutral_frames)
    scale = image_scale(session, hints)
    tracked = track_signals(frames, hints, t, scale,
                            timing=timing["gate_frames"] if timed else None,
                            side=side, neutral_frames=neutral_frames, wrist_gate=wrist_gate)
    valid = tracked["status"] == "tracking"
    segments = tracked["segments"]
    count = len(t)
    lap("gate_track")

    display = Rotation.from_euler("xyz", upright["rpy_rad"])
    model, tcp = audited_model()
    shape = ShapeModel(model, tcp)
    limits_config = load_limits()
    sim_bounds = limits_config.profile("simulation").bounds_array("rad")
    geometric_bounds_deg = limits_config.profile("geometric").bounds_array("deg")
    joint_margin = np.deg2rad(limits_config.safety_margin.value)
    if limits == "geometric":
        joint_limits = np.deg2rad(geometric_bounds_deg)
    elif limits == "simulation":
        joint_limits = sim_bounds + np.array([[joint_margin, -joint_margin]])
    else:
        raise ValueError(f"Unknown joint limits profile: {limits}")
    lower, upper = joint_limits[:, 0].copy(), joint_limits[:, 1].copy()
    straight_q4 = elbow_straight_q4(shape)
    lower, upper = elbow_branch_limits(lower, upper, straight_q4, elbow_branch)
    lap("setup")

    # Human targets in the base frame: human (torso frame = display axes) -> base
    targets = np.full((count, 2, 3), np.nan)
    for i in range(count):
        if np.isfinite(segments[i, 0]).all():
            segment = transform_torso_segment(segments[i], mirror=mirror, front_flip=front_flip)
            targets[i] = display.inv().apply(segment)
    ok = valid & np.isfinite(targets[:, 0, 0])

    first = int(np.flatnonzero(valid)[0])
    window = slice(max(0, first + 1 - neutral_frames), first + 1)
    neutral = np.median(targets[window], axis=0)
    neutral /= np.linalg.norm(neutral, axis=1, keepdims=True)
    lap("targets_neutral")

    rng = np.random.default_rng(9)
    seeds = [np.deg2rad(preview_cfg["reference_q_deg"]), np.zeros(5), *rng.uniform(lower, upper, (60, 5))]
    q0, calibration_error, calibration_margin = calibrate(shape, neutral, lower, upper, seeds)
    q0[4] = np.deg2rad(J5_REFERENCE_DEG)
    lap("calibration")

    # Forearm roll targets for J5: human deltas at tracking frames, smoothed by
    # the selected causal roll filter (One-Euro by default, 3 Hz lowpass legacy).
    roll = roll_targets(hints, window, side=side)
    human_delta_series = roll["delta_deg"]
    if mirror:
        human_delta_series = -human_delta_series
    roll_available = bool(np.isfinite(roll["neutral_deg"])) and not hold_j5
    j5_reference = J5_REFERENCE_DEG
    j5_reference_source = "default"
    if calibrate_j5_zero and roll_available:
        j5_reference = aligned_j5_reference_deg(shape, model, q0, roll["neutral_deg"], mirror)
        q0[4] = np.deg2rad(j5_reference)
        j5_reference_source = "calibrated_hand_axis"
    elif not roll_available:
        j5_reference_source = "held"
    sign = j5_sign(shape, model, q0)
    if roll_available:
        roll_target = np.where(ok, human_delta_series, np.nan)
        roll_filtered = filter_roll(roll_target, t, mode=roll_filter)
        desired_j5 = np.deg2rad(j5_reference + sign * roll_filtered)
    else:
        roll_target = np.full(count, np.nan)
        roll_filtered = np.zeros(count)
        desired_j5 = np.full(count, q0[4])
    lap("roll_targets")

    q = q0.copy()
    poses = np.zeros((count, 5))
    step_active = np.zeros(count, dtype=bool)
    j5_step_active = np.zeros(count, dtype=bool)
    j5_updated = 0
    failed = []
    for i in range(count):
        if timed:
            frame_start = perf_counter()
        dt = t[i] - t[i - 1] if i else 0.
        step = np.deg2rad(rate_limit_deg_s * dt)
        candidate = q.copy()
        if i and ok[i]:
            lo = np.maximum(lower, q - step)
            hi = np.minimum(upper, q + step)
            result = fit_directions(shape, q, targets[i], q, prior_weight, lo, hi)
            if np.isfinite(result.x).all():
                candidate = result.x
                step_active[i] = bool(np.any(np.isclose(np.abs(candidate - q), step, atol=1e-7, rtol=0)))
            else:
                failed.append(i)
            j5 = float(np.clip(desired_j5[i], max(lower[4], q[4] - step), min(upper[4], q[4] + step)))
            if roll_available and np.isfinite(roll_target[i]):
                j5_updated += 1
            j5_step_active[i] = bool(np.isclose(abs(j5 - q[4]), step, atol=1e-7, rtol=0))
            candidate[4] = j5
        else:
            candidate[4] = q[4]
        q = candidate
        poses[i] = q
        if timed:
            timing["solve_frames"].append(perf_counter() - frame_start)
    lap("solve_loop")

    actual, _ = evaluate_batch(model, tcp, poses)
    lap("evaluate")
    dense_t, dense_q = densify(t, poses)
    lap("densify")
    if np.any(dense_q < joint_limits[:, 0]) or np.any(dense_q > joint_limits[:, 1]):
        raise RuntimeError("Posture trajectory exceeds the chosen joint limits after densify")
    if audit:
        import rclpy
        rclpy.init()
        node = rclpy.create_node("phase9_posture_follow_audit")
        try:
            hashes = active_model(node, sim_bounds)
            lap("collision_setup")
            collisions = live_collisions(node, dense_q)
            lap("collision_check")
        finally:
            node.destroy_node()
            rclpy.shutdown()
    else:
        hashes = {}
        collisions = np.zeros(len(dense_q), dtype=bool)

    robot_dirs = np.array([shape.tcp_and_segments(qi)[1] for qi in poses])
    upper_error = angular_deg(robot_dirs[ok, 0], targets[ok, 0])
    forearm_error = angular_deg(robot_dirs[ok, 1], targets[ok, 1])
    flex_h = np.rad2deg(np.arccos(np.clip((targets[ok, 0] * targets[ok, 1]).sum(-1), -1, 1)))
    flex_r = np.rad2deg(np.arccos(np.clip((robot_dirs[ok, 0] * robot_dirs[ok, 1]).sum(-1), -1, 1)))
    flex_error = np.abs(flex_h - flex_r)

    robot_roll = np.array([robot_hand_roll(shape, model, qi) for qi in poses])
    roll_ok = ok & np.isfinite(human_delta_series)
    roll_summary = None
    roll_error = None
    if roll["valid_frames"] >= 3 and np.any(roll_ok):
        robot_delta = wrap_deg(robot_roll[roll_ok] - robot_roll[0])
        human_delta = human_delta_series[roll_ok]
        roll_error = np.abs(wrap_deg(robot_delta - human_delta))
        roll_summary = {
            "neutral_deg": roll["neutral_deg"],
            "neutral_source": roll["neutral_source"],
            "neutral_samples": roll["neutral_samples"],
            "neutral_low_sample": roll["neutral_low_sample"],
            "neutral_warning": roll["neutral_warning"],
            "valid_frames": int(roll["valid_frames"]),
            "tracked_frames": int(roll_ok.sum()),
            "human_delta_range_deg": [float(human_delta.min()), float(human_delta.max())],
            "robot_delta_range_deg": [float(robot_delta.min()), float(robot_delta.max())],
            "error_deg": {"median": float(np.median(roll_error)),
                          "p95": float(np.percentile(roll_error, 95)),
                          "max": float(roll_error.max())},
        }

    similarity = similarity_summary(upper_error, forearm_error, flex_error,
                                    roll_error if roll_available else None)
    steps = np.abs(np.diff(np.rad2deg(poses), axis=0))
    report = {
        **hashes,
        "mapping": "posture_follow",
        "side": side,
        "mirror": bool(mirror),
        "front_flip": bool(front_flip),
        "elbow_branch": elbow_branch,
        "hints": hint_source,
        "image_size": None if scale is None else [float(x) for x in scale],
        "collision_audit": "moveit" if audit else "skipped",
        "joint_limits_profile": limits,
        "joint_limits_deg": np.rad2deg(np.column_stack((lower, upper))).tolist(),
        "joint_limits_profile_deg": np.rad2deg(joint_limits).tolist(),
        "elbow_straight_q4_deg": float(np.rad2deg(straight_q4)),
        "elbow_branch_epsilon_deg": ELBOW_BRANCH_EPSILON_DEG,
        "effective_j4_limits_deg": [float(np.rad2deg(lower[3])), float(np.rad2deg(upper[3]))],
        "visual_step_limit_deg_per_s": rate_limit_deg_s,
        "shape_weight_m_per_rad": prior_weight,
        "direction_weight": DIRECTION_WEIGHT,
        "check_step_max_s": CHECK_TIME_S, "check_step_max_deg": CHECK_ANGLE_DEG,
        "calibration": {
            "start_q_deg": np.rad2deg(q0).tolist(),
            "direction_residual": calibration_error,
            "min_limit_margin_deg": calibration_margin,
            "neutral_frames": neutral_frames,
            "j5_reference_deg": j5_reference,
            "j5_reference_source": j5_reference_source,
            "calibrate_j5_zero": bool(calibrate_j5_zero),
            "roll_neutral_deg": None if not np.isfinite(roll["neutral_deg"]) else roll["neutral_deg"],
            "roll_neutral_source": roll["neutral_source"],
            "roll_neutral_samples": roll["neutral_samples"],
            "roll_neutral_low_sample": roll["neutral_low_sample"],
            "roll_neutral_warning": roll["neutral_warning"],
        },
        "frames": int(count), "trusted_frames": int(ok.sum()),
        "upper_direction_error_deg": {"median": float(np.median(upper_error)),
                                      "p95": float(np.percentile(upper_error, 95)),
                                      "max": float(upper_error.max())},
        "forearm_direction_error_deg": {"median": float(np.median(forearm_error)),
                                        "p95": float(np.percentile(forearm_error, 95)),
                                        "max": float(forearm_error.max())},
        "elbow_flexion": {
            "human_deg": [float(flex_h.min()), float(np.median(flex_h)), float(flex_h.max())],
            "robot_deg": [float(flex_r.min()), float(np.median(flex_r)), float(flex_r.max())],
            "correlation": float(np.corrcoef(flex_h, flex_r)[0, 1]),
            "mean_abs_difference_deg": float(flex_error.mean()),
        },
        "forearm_roll": roll_summary,
        "j5": {
            "mode": "forearm_roll" if roll_available else "held",
            "reference_deg": j5_reference,
            "reference_source": j5_reference_source,
            "calibrate_j5_zero": bool(calibrate_j5_zero),
            "sign": sign,
            "cutoff_hz": ROLL_CUTOFF_HZ,
            "roll_filter": roll_filter,
            "filter_params": {
                "lowpass_cutoff_hz": ROLL_CUTOFF_HZ,
                "one_euro_min_cutoff_hz": ONE_EURO_MIN_CUTOFF_HZ,
                "one_euro_beta": ONE_EURO_BETA,
                "one_euro_d_cutoff_hz": ONE_EURO_D_CUTOFF_HZ},
            "updated_frames": int(j5_updated),
            "step_limited_frames": int(j5_step_active.sum()),
            "range_deg": [float(np.rad2deg(poses[:, 4].min())), float(np.rad2deg(poses[:, 4].max()))],
        },
        "similarity": similarity,
        "step_bound_active_frames": int(step_active.sum()),
        "solver_failed_frames": failed,
        "max_joint_step_deg": float(steps.max()) if len(steps) else 0.,
        "peak_joint_rate_deg_s": float((steps / np.diff(t)[:, None]).max()) if len(steps) else 0.,
        "joint_range_deg": np.rad2deg(np.column_stack((poses.min(0), poses.max(0)))).round(2).tolist(),
        "full_candidate_checked_states": int(len(dense_q)),
        "full_candidate_collisions": int(collisions.sum()),
        "dense_collision_states": int(collisions.sum()),
        "replayed_frames": int(count),
    }
    arrays = {"source_time_s": t, "position_preview_rad": poses, "target_shoulder_m": actual,
              "actual_shoulder_m": actual, "status": tracked["status"]}
    lap("metrics")
    return arrays, report


def run(session, out, *, rate_limit_deg_s=DEFAULT_RATE_DEG_S, prior_weight=DEFAULT_PRIOR_WEIGHT,
        limits="geometric", hold_j5=False, audit=True, roll_filter=DEFAULT_ROLL_FILTER,
        side=None, mirror=False, front_flip=False, elbow_branch="any",
        neutral_frames=None, calibrate_j5_zero=False, wrist_gate=True):
    session = Path(session).resolve()
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    arrays, report = solve(session, rate_limit_deg_s=rate_limit_deg_s, prior_weight=prior_weight,
                           limits=limits, hold_j5=hold_j5, audit=audit, roll_filter=roll_filter,
                           side=side, mirror=mirror, front_flip=front_flip, elbow_branch=elbow_branch,
                           neutral_frames=neutral_frames, calibrate_j5_zero=calibrate_j5_zero,
                           wrist_gate=wrist_gate)
    (out / "preview_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    np.savez_compressed(out / "local_tcp_preview.npz", **arrays)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--out", type=Path, default=None,
                        help="output directory (default: the session directory)")
    parser.add_argument("--rate-limit-deg-s", type=float, default=DEFAULT_RATE_DEG_S)
    parser.add_argument("--prior-weight", type=float, default=DEFAULT_PRIOR_WEIGHT)
    parser.add_argument("--limits", choices=("geometric", "simulation"), default="geometric")
    parser.add_argument("--hold-j5", action="store_true",
                        help="keep J5 at the reference angle instead of following the forearm roll")
    parser.add_argument("--roll-filter", choices=ROLL_FILTER_MODES, default=DEFAULT_ROLL_FILTER,
                        help="J5 forearm-roll smoothing (one_euro default, lowpass = 3 Hz legacy)")
    parser.add_argument("--side", choices=("right", "left"), default=None,
                        help="human arm side to read (default: side from position_preview.yaml)")
    parser.add_argument("--mirror", action="store_true",
                        help="mirror the human arm left-right for the left-handed robot arm and negate forearm roll")
    parser.add_argument("--front-flip", action="store_true",
                        help="turn targets 180 deg about the robot vertical axis (front is opposite "
                             "current reach); can saturate geometric limits on the archived session")
    parser.add_argument("--elbow-branch", choices=("any", "positive", "negative"), default="any",
                        help="restrict J4 to one side of the straight-elbow pose "
                             "(negative = left-arm natural flex; collinear boundary excluded by "
                             f"{ELBOW_BRANCH_EPSILON_DEG} deg)")
    parser.add_argument("--neutral-frames", type=int, default=None,
                        help="tracking/gate calibration frames (default from position_preview.yaml); "
                             "small windows are flagged in the report")
    parser.add_argument("--calibrate-j5-zero", action="store_true",
                        help="align J5 reference with the directed (mirrored) human neutral hand axis "
                             "(mod 360 deg)")
    parser.add_argument("--no-wrist-gate", dest="wrist_gate", action="store_false",
                        help="disable the 2D wrist confidence/palm-overlap gate (offline synthetic/smoothed sessions)")
    parser.add_argument("--no-audit", action="store_true",
                        help="skip the MoveIt state-validity audit (development only)")
    args = parser.parse_args()
    report = run(args.session, args.out or args.session, rate_limit_deg_s=args.rate_limit_deg_s,
                 prior_weight=args.prior_weight, limits=args.limits, hold_j5=args.hold_j5,
                 audit=not args.no_audit, roll_filter=args.roll_filter,
                 side=args.side, mirror=args.mirror, front_flip=args.front_flip,
                 elbow_branch=args.elbow_branch, neutral_frames=args.neutral_frames,
                 calibrate_j5_zero=args.calibrate_j5_zero, wrist_gate=args.wrist_gate)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
