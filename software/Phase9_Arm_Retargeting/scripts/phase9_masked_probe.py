"""ROG-19 C2 Phase 9 offline probe: masked keypoint completion and roll forecasting.

Two offline probe tasks on top of the unmodified analytic Phase 9 retargeting
backbone (numpy/scipy only, CPU, no new dependencies):

* Task A (masked completion): right arm wrist/elbow and right hand
  index/pinky/thumb ``xyz_m`` and ``image_xy`` are removed for contiguous
  intervals of 0.2 / 0.5 / 0.9 s (6 / 15 / 27 frames at nominal 30 fps) on the
  held-out test segment 24-41 s.  A ridge regression trained on masks placed
  inside the training segment 0-24 s predicts the torso-frame upper/forearm
  unit directions and forearm roll delta for every masked frame; baselines are
  hold-last (current gate semantics), linear extrapolation and constant-velocity
  extrapolation over the last K=12 valid frames before the mask.
* Task B (roll forecasting): past K=12 valid hand-hint frames predict the current
  forearm roll delta on the 883 valid roll frames, compared with the 3 Hz
  low-pass and One-Euro (min_cutoff 1.5 Hz, beta 0.08).

Labels are pseudo-labels computed by the same analytic pipeline on unmasked
frames.  The probe therefore only measures whether a learned temporal component
can repair the analytic output when keypoints are missing; it cannot establish
generalisation to new subjects or real robot motion quality.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import multiprocessing as mp
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
PROJECT = SCRIPTS.parent
SOFTWARE = PROJECT.parent
for _entry in (SCRIPTS, SOFTWARE, SOFTWARE / "Phase8_Workspace_Analysis/scripts"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

from analyze_validation_session import image_scale, read_session  # noqa: E402
from human_arm import measure_arm, measure_forearm_roll, normed, read_frames  # noqa: E402
from online_safety import SafetyChecker  # noqa: E402
from pose_gate import CONFIDENCE, track_signals  # noqa: E402
from posture_follow_preview import (angular_deg, filter_roll, robot_hand_roll,  # noqa: E402
                                    similarity_summary, wrap_deg)
from realtime_engine import PostureEngine  # noqa: E402
from workspace_core import audited_model  # noqa: E402

DEFAULT_SESSION = PROJECT / "assets/local_validation_01_gate"
DEFAULT_ROBUSTNESS = PROJECT / "data/robustness"
DEFAULT_OUT = PROJECT / "data/masked_probe/phase9_masked_probe.json"

SEED = 20261222
K_CONTEXT = 12
MASK_LENGTHS_S = (0.2, 0.5, 0.9)
MASK_FRAMES = (6, 15, 27)
NOMINAL_FPS = 30.0
TRAIN_END_S = 24.0
TEST_END_S = 41.0
ROLL_NEUTRAL_WINDOW = 12
MASKED_LANDMARKS = ("right_elbow", "right_wrist", "right_index", "right_pinky", "right_thumb")
METHODS = ("hold", "linear", "const_velocity", "ridge")
RIDGE_LAMBDAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6)
HAND_HALF_LENGTH_M = 0.05
ROLL_FILTER_ONE_EURO = {"mode": "one_euro", "min_cutoff_hz": 1.5, "beta": 0.08, "d_cutoff_hz": 1.0}


# ---------------------------------------------------------------------------
# data and reference series
# ---------------------------------------------------------------------------
def point_array(landmarks, name):
    point = landmarks.get(name)
    if point is None:
        return None
    xyz = np.asarray(point.get("xyz_m", []), dtype=float)
    if xyz.shape != (3,) or not np.isfinite(xyz).all():
        return None
    if min(point.get("visibility", 0.0), point.get("presence", 0.0)) < CONFIDENCE:
        return None
    return xyz


def torso_frame(frame, confidence=CONFIDENCE):
    """Shoulder centre and torso basis (right, forward, up), or None."""
    landmarks = frame["landmarks"]
    needed = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
    if not all(point_array(landmarks, name) is not None for name in needed):
        return None
    ls, rs, lh, rh = (point_array(landmarks, name) for name in needed)
    shoulder_center = (ls + rs) / 2.
    hip_center = (lh + rh) / 2.
    try:
        right = normed(rs - ls, .05)
        torso = shoulder_center - hip_center
        up = normed(torso - (torso @ right) * right, .05)
    except ValueError:
        return None
    forward = np.cross(up, right)
    basis = np.column_stack([right, forward, up])
    return shoulder_center, basis


def torso_body(frame, name):
    torso = torso_frame(frame)
    if torso is None:
        return None
    shoulder_center, basis = torso
    xyz = point_array(frame["landmarks"], name)
    if xyz is None:
        return None
    return (xyz - shoulder_center) @ basis, shoulder_center, basis


def hand_perpendicular_torso(frame):
    """Unit index-pinky vector perpendicular to the forearm, in the torso frame."""
    torso = torso_frame(frame)
    if torso is None:
        return None
    shoulder_center, basis = torso
    points = {}
    for name in ("right_elbow", "right_wrist", "right_index", "right_pinky"):
        xyz = point_array(frame["landmarks"], name)
        if xyz is None:
            return None
        points[name] = (xyz - shoulder_center) @ basis
    try:
        forearm = normed(points["right_wrist"] - points["right_elbow"], .04)
    except ValueError:
        return None
    hand = points["right_index"] - points["right_pinky"]
    perpendicular = hand - (hand @ forearm) * forearm
    length = np.linalg.norm(perpendicular)
    if length < 1e-9:
        return None
    return perpendicular / length


def build_reference(frames, t, scale):
    """Per-frame analytic labels: directions, roll delta, validity, bone lengths."""
    tracked = track_signals(frames, frames, t, scale)
    status = tracked["status"]
    segments = tracked["segments"]
    count = len(frames)
    phi = np.full(count, np.nan)
    for i, frame in enumerate(frames):
        observation = measure_forearm_roll(frame, "right", CONFIDENCE)
        if observation["status"] == "visible":
            phi[i] = observation["roll_deg"]
    finite = np.isfinite(phi)
    tracked_idx = np.flatnonzero(status == "tracking")
    neutral = np.nan
    if len(tracked_idx):
        first = int(tracked_idx[0])
        window = slice(max(0, first + 1 - ROLL_NEUTRAL_WINDOW), first + 1)
        sample = phi[window][finite[window]]
        if len(sample) < 3:
            sample = phi[finite]
        if len(sample) >= 3:
            radians = np.deg2rad(sample)
            neutral = float(np.rad2deg(np.arctan2(np.median(np.sin(radians)),
                                                  np.median(np.cos(radians)))))
    delta = np.full(count, np.nan)
    if np.isfinite(neutral):
        delta[finite] = wrap_deg(phi[finite] - neutral)
    dir_ok = (status == "tracking") & np.isfinite(segments[:, 0, 0]) & np.isfinite(segments[:, 1, 0])
    roll_ok = dir_ok & np.isfinite(delta)
    lengths = np.full((count, 2), np.nan)
    for i, frame in enumerate(frames):
        elbow = point_array(frame["landmarks"], "right_elbow")
        wrist = point_array(frame["landmarks"], "right_wrist")
        shoulder = point_array(frame["landmarks"], "right_shoulder")
        if elbow is not None and wrist is not None and shoulder is not None:
            lengths[i] = [np.linalg.norm(elbow - shoulder), np.linalg.norm(wrist - elbow)]
    return {
        "status": status, "segments": segments, "phi": phi, "delta": delta,
        "neutral": neutral, "valid_frames": int(finite.sum()),
        "dir_ok": dir_ok, "roll_ok": roll_ok, "valid": roll_ok,
        "lengths": lengths, "tracked": tracked,
    }


def load_gate_session(folder):
    folder = Path(folder)
    frames, t, stages = read_session(folder)
    scale = image_scale(folder, frames)
    ref = build_reference(frames, t, scale)
    return frames, t, stages, scale, ref


def load_variant(folder):
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    scale = np.asarray(meta.get("image_size", [1280., 720.]), dtype=np.float32)
    with (folder / "pose_frames.jsonl").open(encoding="utf-8") as stream:
        frames = list(read_frames(stream))
    t = np.array([frame["source_time_ms"] for frame in frames], dtype=float) / 1000.
    return frames, t, scale, meta


# ---------------------------------------------------------------------------
# masking and metrics
# ---------------------------------------------------------------------------
def remove_landmarks(frame, names=MASKED_LANDMARKS):
    """Copy one frame with the selected landmarks removed from the pose."""
    copy = dict(frame)
    landmarks = dict(frame["landmarks"])
    for name in names:
        landmarks.pop(name, None)
    copy["landmarks"] = landmarks
    return copy


def masked_frames(frames, start, end, names=MASKED_LANDMARKS):
    """Copy the frame list with [start, end] masked (non-mutating)."""
    result = list(frames)
    for j in range(start, end + 1):
        result[j] = remove_landmarks(frames[j], names)
    return result


def error_stats(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"n": 0, "median": None, "p95": None, "max": None}
    return {"n": int(len(values)), "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)), "max": float(values.max())}


def sample_intervals(t, start_s, end_s, n_frames, repeats, rng):
    """Random frame intervals fully inside [start_s, end_s]."""
    count = len(t)
    eligible = []
    for i in range(count):
        last = i + n_frames - 1
        if last >= count:
            break
        if t[i] >= start_s and t[last] <= end_s:
            eligible.append(i)
    eligible = np.asarray(eligible, dtype=int)
    if len(eligible) < repeats:
        raise ValueError(f"not enough eligible placements ({len(eligible)}) for {n_frames} frames")
    chosen = rng.choice(eligible, size=repeats, replace=False)
    return [(int(i), int(i + n_frames - 1)) for i in chosen]


def history_indices(ref, start, k=K_CONTEXT):
    valid = np.flatnonzero(ref["valid"])
    position = int(np.searchsorted(valid, start, side="left"))
    if position < k:
        return None
    return valid[position - k:position]


def task_a_features(ref, t, history, target_index, duration_s):
    directions = ref["segments"][history].reshape(len(history), 6)
    differences = np.zeros_like(directions)
    differences[1:] = np.diff(directions, axis=0)
    roll = ref["delta"][history]
    times = t[history]
    offsets = times[-1] - times
    steps = np.r_[0., np.diff(times)]
    elapsed = t[target_index] - times[-1]
    return np.r_[directions.ravel(), differences.ravel(), roll, offsets, steps,
                 elapsed, duration_s]


def history_bundle(ref, t, history):
    return {
        "directions": ref["segments"][history].reshape(len(history), 6).copy(),
        "roll": ref["delta"][history].copy(),
        "times": t[history].copy(),
        "last_time": float(t[history[-1]]),
        "lengths": ref["lengths"][history[-1]].copy(),
    }


# ---------------------------------------------------------------------------
# ridge regression (numpy only)
# ---------------------------------------------------------------------------
def fit_ridge(x, y, lam):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mean = x.mean(0)
    scale = x.std(0)
    scale[scale < 1e-9] = 1.0
    xs = (x - mean) / scale
    target_mean = y.mean(0)
    system = xs.T @ xs + float(lam) * np.eye(x.shape[1])
    weights = np.linalg.solve(system, xs.T @ (y - target_mean))
    return {"mean": mean, "scale": scale, "target_mean": target_mean, "weights": weights,
            "lambda": float(lam)}


def predict_ridge(model, x):
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[None, :]
    return ((x - model["mean"]) / model["scale"]) @ model["weights"] + model["target_mean"]


def normalize_pair(values):
    values = np.asarray(values, dtype=float).copy()
    for block in (slice(0, 3), slice(3, 6)):
        norm = np.linalg.norm(values[block])
        if norm > 1e-9:
            values[block] /= norm
    return values


def predict_baseline(bundle, target_time, method):
    directions = bundle["directions"]
    roll = bundle["roll"]
    times = bundle["times"]
    if method == "hold":
        return np.r_[directions[-1], roll[-1]]
    if method == "linear":
        if len(times) < 2:
            return np.r_[directions[-1], roll[-1]]
        x = times - times[-1]
        design = np.column_stack([np.ones(len(x)), x])
        coefficients, *_ = np.linalg.lstsq(design, directions, rcond=None)
        at = np.array([1., target_time - times[-1]]) @ coefficients
        unwrapped = roll[-1] + wrap_deg(roll - roll[-1])
        roll_coefficients, *_ = np.linalg.lstsq(design, unwrapped, rcond=None)
        roll_at = float(np.array([1., target_time - times[-1]]) @ roll_coefficients)
        return normalize_pair(np.r_[at, wrap_deg(roll_at)])
    if method == "const_velocity":
        if len(times) < 2 or times[-1] <= times[-2]:
            return np.r_[directions[-1], roll[-1]]
        ratio = (target_time - times[-1]) / (times[-1] - times[-2])
        directions_at = directions[-1] + ratio * (directions[-1] - directions[-2])
        roll_at = roll[-1] + ratio * float(wrap_deg(roll[-1] - roll[-2]))
        return normalize_pair(np.r_[directions_at, wrap_deg(roll_at)])
    raise ValueError(f"Unknown baseline method: {method}")


def frame_prediction(ref, t, history, target_index, duration_s, method, ridge_model=None):
    bundle = history_bundle(ref, t, history)
    if method == "ridge":
        feature = task_a_features(ref, t, history, target_index, duration_s)
        # Task A ridge is fitted in residual form around the hold-last baseline.
        hold = predict_baseline(bundle, float(t[target_index]), "hold")
        prediction = hold + predict_ridge(ridge_model, feature)[0]
        prediction[6] = float(wrap_deg(prediction[6]))
        return normalize_pair(prediction)
    return predict_baseline(bundle, float(t[target_index]), method)


# ---------------------------------------------------------------------------
# pose reconstruction for replay
# ---------------------------------------------------------------------------
def reconstruct_frame(frame, upper, forearm, delta_pred, bone_lengths, neutral,
                      image_anchor=None, fallback_torso=None):
    """Return a copy of ``frame`` with right arm/hand landmarks synthesised.

    ``upper`` / ``forearm`` are unit directions in the torso frame and
    ``delta_pred`` is the neutral-relative forearm roll in degrees.
    ``fallback_torso`` is an optional (shoulder_centre, basis) pair used when
    the current frame's torso landmarks are missing (torso-cache frames).
    """
    torso = torso_frame(frame)
    if torso is None:
        torso = fallback_torso
    if torso is None:
        return None
    shoulder_center, basis = torso
    shoulder = point_array(frame["landmarks"], "right_shoulder")
    if shoulder is None:
        return None
    upper = np.asarray(upper, dtype=float)
    forearm = np.asarray(forearm, dtype=float)
    if np.linalg.norm(upper) < 1e-9 or np.linalg.norm(forearm) < 1e-9:
        return None
    upper = upper / np.linalg.norm(upper)
    forearm = forearm / np.linalg.norm(forearm)
    if not np.isfinite(bone_lengths).all() or np.any(bone_lengths <= 0.04):
        return None
    shoulder_body = (shoulder - shoulder_center) @ basis
    elbow_body = shoulder_body + bone_lengths[0] * upper
    wrist_body = elbow_body + bone_lengths[1] * forearm
    normal = np.cross(upper, forearm)
    normal_norm = np.linalg.norm(normal)
    if normal_norm < 1e-6:
        # Collinear arm: pick any perpendicular so the hand points stay valid.
        candidate = np.array([1., 0., 0.]) if abs(upper[0]) < 0.9 else np.array([0., 1., 0.])
        normal = np.cross(upper, candidate)
        normal /= np.linalg.norm(normal)
    else:
        normal = normal / normal_norm
    phi = np.deg2rad(wrap_deg(neutral + delta_pred)) if np.isfinite(neutral) else 0.0
    perpendicular = np.cos(phi) * normal + np.sin(phi) * np.cross(forearm, normal)
    index_body = wrist_body + HAND_HALF_LENGTH_M * perpendicular
    pinky_body = wrist_body - HAND_HALF_LENGTH_M * perpendicular
    thumb_body = wrist_body + 0.3 * HAND_HALF_LENGTH_M * perpendicular + 0.15 * HAND_HALF_LENGTH_M * forearm

    def to_camera(body):
        return (shoulder_center + body @ basis.T).tolist()

    copy = dict(frame)
    landmarks = dict(frame["landmarks"])
    anchor = image_anchor or {}

    def make_point(body, name):
        point = {"xyz_m": to_camera(body), "visibility": 1.0, "presence": 1.0}
        if name in anchor:
            point["image_xy"] = list(anchor[name])
        return point

    landmarks["right_elbow"] = make_point(elbow_body, "right_elbow")
    landmarks["right_wrist"] = make_point(wrist_body, "right_wrist")
    landmarks["right_index"] = make_point(index_body, "right_index")
    landmarks["right_pinky"] = make_point(pinky_body, "right_pinky")
    landmarks["right_thumb"] = make_point(thumb_body, "right_thumb")
    copy["landmarks"] = landmarks
    return copy


def image_anchor_from_frame(frame, names=MASKED_LANDMARKS):
    anchor = {}
    for name in names:
        point = frame["landmarks"].get(name)
        if point is not None and "image_xy" in point:
            anchor[name] = point["image_xy"]
    return anchor


def reconstruct_hand_roll(frame, phi_deg, image_anchor=None):
    """Replace right index/pinky/thumb so measure_forearm_roll reads phi_deg."""
    torso = torso_frame(frame)
    if torso is None:
        return None
    shoulder_center, basis = torso
    shoulder = point_array(frame["landmarks"], "right_shoulder")
    elbow = point_array(frame["landmarks"], "right_elbow")
    wrist = point_array(frame["landmarks"], "right_wrist")
    if shoulder is None or elbow is None or wrist is None:
        return None
    shoulder_body = (shoulder - shoulder_center) @ basis
    elbow_body = (elbow - shoulder_center) @ basis
    wrist_body = (wrist - shoulder_center) @ basis
    try:
        upper = normed(elbow_body - shoulder_body, .04)
        forearm = normed(wrist_body - elbow_body, .04)
    except ValueError:
        return None
    normal = np.cross(upper, forearm)
    if np.linalg.norm(normal) < np.sin(np.deg2rad(20.)):
        return None
    normal /= np.linalg.norm(normal)
    phi = np.deg2rad(phi_deg)
    perpendicular = np.cos(phi) * normal + np.sin(phi) * np.cross(forearm, normal)
    index_body = wrist_body + HAND_HALF_LENGTH_M * perpendicular
    pinky_body = wrist_body - HAND_HALF_LENGTH_M * perpendicular
    thumb_body = wrist_body + 0.3 * HAND_HALF_LENGTH_M * perpendicular + 0.15 * HAND_HALF_LENGTH_M * forearm

    def to_camera(body):
        return (shoulder_center + body @ basis.T).tolist()

    copy = dict(frame)
    landmarks = dict(frame["landmarks"])
    anchor = image_anchor or {}
    for name, body in (("right_index", index_body), ("right_pinky", pinky_body),
                       ("right_thumb", thumb_body)):
        point = {"xyz_m": to_camera(body), "visibility": 1.0, "presence": 1.0}
        existing = frame["landmarks"].get(name)
        if existing is not None and "image_xy" in existing:
            point["image_xy"] = existing["image_xy"]
        elif name in anchor:
            point["image_xy"] = list(anchor[name])
        landmarks[name] = point
    copy["landmarks"] = landmarks
    return copy


# ---------------------------------------------------------------------------
# engine replay and metrics
# ---------------------------------------------------------------------------
def _engine_shared():
    model, tcp = audited_model()
    from align_recorded_posture import ShapeModel
    from posture_follow_preview import settings
    from scipy.spatial.transform import Rotation
    preview_cfg, upright = settings()
    display = Rotation.from_euler("xyz", upright["rpy_rad"])
    shape = ShapeModel(model, tcp)
    return {"model": model, "tcp": tcp, "shape": shape, "display": display,
            "preview_cfg": preview_cfg}


def metrics_from_replay(engine, results, ref, t, interval, scale, safety, shapes):
    """Metrics for one replay of the test segment [24, 41] s."""
    start, end = interval
    count = len(results)
    qs = [None if result["q_rad"] is None else np.asarray(result["q_rad"], dtype=float)
          for result in results]
    statuses = np.asarray([result["status"] for result in results], dtype=object)
    calibrated = np.asarray([bool(result["calibrated"]) for result in results], dtype=bool)
    tracking = calibrated & (statuses == "tracking")

    robot_dirs = {}
    for i, q in enumerate(qs):
        if q is not None:
            robot_dirs[i] = shapes["shape"].tcp_and_segments(q)[1]
    display_inv = engine._display_inv

    def similarity_on(indices, tracking_only=True):
        valid_dirs = []
        for i in indices:
            if i not in robot_dirs or not ref["dir_ok"][i]:
                continue
            if tracking_only and not tracking[i]:
                continue
            target = display_inv.apply(ref["segments"][i])
            valid_dirs.append((target, robot_dirs[i]))
        if not valid_dirs:
            return None
        targets = np.asarray([item[0] for item in valid_dirs])
        robots = np.asarray([item[1] for item in valid_dirs])
        upper_error = angular_deg(robots[:, 0], targets[:, 0])
        forearm_error = angular_deg(robots[:, 1], targets[:, 1])
        flex_h = np.rad2deg(np.arccos(np.clip((targets[:, 0] * targets[:, 1]).sum(-1), -1, 1)))
        flex_r = np.rad2deg(np.arccos(np.clip((robots[:, 0] * robots[:, 1]).sum(-1), -1, 1)))
        flex_error = np.abs(flex_h - flex_r)
        roll_errors = []
        if engine.q0 is not None:
            roll0 = robot_hand_roll(shapes["shape"], shapes["model"], engine.q0)
        else:
            roll0 = 0.0
        for i in indices:
            if i not in robot_dirs or not ref["dir_ok"][i] or not np.isfinite(ref["delta"][i]):
                continue
            if tracking_only and not tracking[i]:
                continue
            if qs[i] is None:
                continue
            robot_delta = wrap_deg(robot_hand_roll(shapes["shape"], shapes["model"], qs[i]) - roll0)
            roll_errors.append(abs(float(wrap_deg(robot_delta - ref["delta"][i]))))
        block = similarity_summary(upper_error, forearm_error, flex_error,
                                   np.asarray(roll_errors) if len(roll_errors) >= 3 else None)
        block["n_direction_frames"] = int(len(valid_dirs))
        block["n_roll_frames"] = int(len(roll_errors))
        block["upper_error"] = error_stats(upper_error)
        block["forearm_error"] = error_stats(forearm_error)
        block["roll_error"] = error_stats(roll_errors)
        return block

    interval_indices = list(range(start, end + 1))
    test_indices = list(range(count))
    sim_masked = similarity_on(interval_indices, tracking_only=True)
    sim_masked_all = similarity_on(interval_indices, tracking_only=False)
    sim_test = similarity_on(test_indices, tracking_only=True)
    sim_test_all = similarity_on(test_indices, tracking_only=False)

    # Frame-to-frame joint step P95 (max absolute joint step per transition).
    steps = []
    for i in range(1, count):
        if qs[i - 1] is None or qs[i] is None:
            continue
        steps.append(float(np.max(np.abs(np.rad2deg(qs[i] - qs[i - 1])))))

    # Segment direction jump count > 10 deg on adjacent tracking frames.
    jumps = {10: 0, 20: 0, 30: 0}
    jump_values = []
    for i in range(1, count):
        if not (tracking[i - 1] and tracking[i]):
            continue
        if (t[i] - t[i - 1]) > 0.1:
            continue
        prev_target = results[i - 1].get("target")
        next_target = results[i].get("target")
        if prev_target is None or next_target is None:
            continue
        for segment in (0, 1):
            angle = float(angular_deg(prev_target[segment], next_target[segment]))
            jump_values.append(angle)
            for threshold in jumps:
                if angle > threshold:
                    jumps[threshold] += 1

    # Recovery time: every non-tracking gap overlapping this mask interval.
    lost_inside = int(np.sum(~tracking[start:end + 1]))
    gaps = []
    i = 0
    while i < count:
        if tracking[i]:
            i += 1
            continue
        j = i
        while j < count and not tracking[j]:
            j += 1
        if j > start and i <= end and i > 0 and j < count and tracking[i - 1] and tracking[j]:
            gaps.append(float(t[j] - t[i - 1]))
        i = j
    recovery_s = max(gaps) if gaps else 0.0

    # Proxy safety check over the whole replayed test segment.
    violations = 0
    violation_types = {}
    min_clearance = None
    min_clearance_frame = None
    near_singular = 0
    for i, q in enumerate(qs):
        if q is None:
            continue
        previous = qs[i - 1] if i else None
        dt = (t[i] - t[i - 1]) if i else None
        report = safety.check(q, previous, dt)
        if not report["ok"]:
            violations += 1
            for name in report["violations"]:
                violation_types[name] = violation_types.get(name, 0) + 1
        if min_clearance is None or report["min_clearance_mm"] < min_clearance:
            min_clearance = float(report["min_clearance_mm"])
            min_clearance_frame = int(i)
        if report["near_singular"]:
            near_singular += 1

    return {
        "interval": [int(start), int(end)],
        "lost_frames_inside_mask": lost_inside,
        "recovery_s": recovery_s,
        "similarity_masked": sim_masked,
        "similarity_masked_all_gt": sim_masked_all,
        "similarity_test_segment": sim_test,
        "similarity_test_segment_all_gt": sim_test_all,
        "frame_step_max_joint_deg": error_stats(steps),
        "direction_jumps_gt10": int(jumps[10]),
        "direction_jumps_gt20": int(jumps[20]),
        "direction_jumps_gt30": int(jumps[30]),
        "direction_jump_angles": error_stats(jump_values),
        "safety": {
            "violations": int(violations),
            "violation_types": violation_types,
            "min_clearance_mm": min_clearance,
            "min_clearance_frame": min_clearance_frame,
            "near_singular_frames": int(near_singular),
        },
        "tracking_frames": int(tracking.sum()),
        "calibrated": bool(engine.calibrated),
        "solver_failed_frames": len(engine.solver_failed_frames),
    }


_REPLAY_STATE = {}


def build_torso_cache(frames):
    """Per-frame (shoulder centre, torso basis) mirroring GateTracker's cache."""
    cache = []
    last = None
    for frame in frames:
        torso = torso_frame(frame)
        if torso is not None:
            last = torso
        cache.append(last)
    return cache


def _replay_initializer(session_dir):
    frames, t, stages, scale, ref = load_gate_session(session_dir)
    meta = json.loads((Path(session_dir) / "capture.json").read_text(encoding="utf-8"))
    stages_out = np.full(len(t), "", dtype="<U16")
    for stage in meta["stages"]:
        selected = (t >= stage["start_s"]) & (t < stage["end_s"])
        stages_out[selected] = stage["id"]
    shapes = _engine_shared()
    test_start = int(np.flatnonzero(t >= 24.0)[0])
    # Pre-calibrate the engine on the unmasked 0-24 s segment once per worker;
    # each replay deep-copies this state and only steps through the test segment.
    template = PostureEngine(image_scale=scale, **{
        "model": shapes["model"], "tcp": shapes["tcp"], "shape": shapes["shape"],
        "display": shapes["display"], "preview_cfg": shapes["preview_cfg"]})
    for i in range(test_start):
        template.step(frames[i], frames[i], float(t[i]))
    _REPLAY_STATE.update({
        "frames": frames, "t": t, "stages": stages_out, "scale": scale, "ref": ref,
        "shapes": shapes, "safety": SafetyChecker(), "test_start": test_start,
        "torso_cache": build_torso_cache(frames), "engine_template": template,
    })


def _replay_task(payload):
    state = _REPLAY_STATE
    frames_all = state["frames"]
    t = state["t"]
    ref = state["ref"]
    scale = state["scale"]
    test_start = state["test_start"]
    shapes = state["shapes"]
    method = payload["method"]
    start, end = payload["interval"]
    duration_s = payload["duration_s"]
    predictions = payload.get("predictions")
    anchor = payload.get("anchor")
    bone_lengths = payload.get("bone_lengths")
    neutral = payload.get("neutral", ref["neutral"])
    torso_cache = state["torso_cache"]

    frames = list(frames_all[test_start:])
    local_start, local_end = start - test_start, end - test_start
    if method == "hold":
        for j in range(local_start, local_end + 1):
            frames[j] = remove_landmarks(frames[j], MASKED_LANDMARKS)
    else:
        for offset, j in enumerate(range(local_start, local_end + 1)):
            prediction = predictions[offset]
            fallback = torso_cache[test_start + j]
            rebuilt = reconstruct_frame(
                frames[j], prediction[0:3], prediction[3:6], float(prediction[6]),
                bone_lengths, neutral, anchor, fallback_torso=fallback)
            frames[j] = rebuilt if rebuilt is not None else remove_landmarks(frames[j], MASKED_LANDMARKS)

    engine = deepcopy(state["engine_template"])
    t_test = t[test_start:]
    results = [engine.step(frame, frame, float(t_test[i])) for i, frame in enumerate(frames)]
    ref_test = {
        "segments": ref["segments"][test_start:], "delta": ref["delta"][test_start:],
        "dir_ok": ref["dir_ok"][test_start:], "neutral": ref["neutral"],
    }
    metrics = metrics_from_replay(engine, results, ref_test, t_test,
                                  (local_start, local_end), scale, state["safety"], shapes)
    metrics["interval"] = [int(start), int(end)]
    return metrics


def summarize_replays(items):
    if not items:
        return None

    def collect_scalar(items_in, path, field=None):
        values = []
        for item in items_in:
            value = item
            for key in path:
                value = value.get(key) if isinstance(value, dict) else None
            if field is not None:
                value = value.get(field) if isinstance(value, dict) else None
            if value is not None and np.isfinite(value):
                values.append(float(value))
        return error_stats(values)

    sim_masked = [item["similarity_masked"] for item in items if item["similarity_masked"]]
    sim_masked_all = [item["similarity_masked_all_gt"] for item in items
                      if item["similarity_masked_all_gt"]]
    sim_test = [item["similarity_test_segment"] for item in items if item["similarity_test_segment"]]
    sim_test_all = [item["similarity_test_segment_all_gt"] for item in items
                    if item["similarity_test_segment_all_gt"]]
    violation_types = {}
    for item in items:
        for name, count in item["safety"]["violation_types"].items():
            violation_types[name] = violation_types.get(name, 0) + int(count)

    def block_summary(blocks):
        if not blocks:
            return None
        return {
            "arm_shape_median": error_stats([block["arm_shape"] for block in blocks])["median"],
            "full_median": error_stats([block["full"] for block in blocks])["median"],
            "arm_shape_min": float(np.min([block["arm_shape"] for block in blocks])),
            "full_min": float(np.min([block["full"] for block in blocks])),
            "roll_error_median_deg": error_stats(
                [block["roll_error"]["median"] for block in blocks
                 if block.get("roll_error") and block["roll_error"]["median"] is not None])["median"],
            "roll_error_p95_deg": error_stats(
                [block["roll_error"]["p95"] for block in blocks
                 if block.get("roll_error") and block["roll_error"]["p95"] is not None]),
            "upper_error_p95_deg": error_stats(
                [block["upper_error"]["p95"] for block in blocks
                 if block.get("upper_error") and block["upper_error"]["p95"] is not None]),
            "forearm_error_p95_deg": error_stats(
                [block["forearm_error"]["p95"] for block in blocks
                 if block.get("forearm_error") and block["forearm_error"]["p95"] is not None]),
            "n_blocks": len(blocks),
        }

    return {
        "n_replays": len(items),
        "lost_frames_inside_mask": error_stats([item["lost_frames_inside_mask"] for item in items]),
        "recovery_s": error_stats([item["recovery_s"] for item in items if item["recovery_s"] is not None]),
        "similarity_masked": block_summary(sim_masked),
        "similarity_masked_all_gt": block_summary(sim_masked_all),
        "similarity_test_segment": block_summary(sim_test),
        "similarity_test_segment_all_gt": block_summary(sim_test_all),
        "frame_step_max_joint_deg": collect_scalar(items, ["frame_step_max_joint_deg"], "p95"),
        "direction_jumps_gt10": error_stats([item["direction_jumps_gt10"] for item in items]),
        "safety": {
            "violations_total": int(sum(item["safety"]["violations"] for item in items)),
            "violation_types": violation_types,
            "min_clearance_mm": float(np.min([item["safety"]["min_clearance_mm"]
                                              for item in items
                                              if item["safety"]["min_clearance_mm"] is not None]))
            if any(item["safety"]["min_clearance_mm"] is not None for item in items) else None,
            "near_singular_frames_total": int(sum(item["safety"]["near_singular_frames"]
                                                  for item in items)),
        },
    }


# ---------------------------------------------------------------------------
# Task A
# ---------------------------------------------------------------------------
def build_task_a_dataset(ref, t, train_end=TRAIN_END_S, repeats=40, seed=SEED):
    rng = np.random.default_rng(seed)
    features, targets, holds, start_times, lengths_used = [], [], [], [], []
    for length_s, n_frames in zip(MASK_LENGTHS_S, MASK_FRAMES):
        intervals = sample_intervals(t, 0.0, train_end, n_frames, repeats, rng)
        for start, end in intervals:
            history = history_indices(ref, start)
            if history is None:
                continue
            bundle = history_bundle(ref, t, history)
            for j in range(start, end + 1):
                if not ref["valid"][j]:
                    continue
                feature = task_a_features(ref, t, history, j, length_s)
                target = np.r_[ref["segments"][j, 0], ref["segments"][j, 1], ref["delta"][j]]
                hold = predict_baseline(bundle, float(t[j]), "hold")
                features.append(feature)
                targets.append(target)
                holds.append(hold)
                start_times.append(float(t[start]))
                lengths_used.append(length_s)
    return {
        "X": np.asarray(features, dtype=float),
        "Y": np.asarray(targets, dtype=float),
        "hold": np.asarray(holds, dtype=float),
        "start_time": np.asarray(start_times, dtype=float),
        "length_s": np.asarray(lengths_used, dtype=float),
    }


def fit_task_a_model(dataset, train_end=TRAIN_END_S):
    x, y, hold = dataset["X"], dataset["Y"], dataset["hold"]
    residual = y - hold
    residual[:, 6] = wrap_deg(residual[:, 6])
    split_time = train_end * 0.8
    train_mask = dataset["start_time"] < split_time
    validation_mask = ~train_mask
    if train_mask.sum() < 30 or validation_mask.sum() < 10:
        raise RuntimeError("task A dataset too small for validation split")
    selection = []
    best = None
    for lam in RIDGE_LAMBDAS:
        model = fit_ridge(x[train_mask], residual[train_mask], lam)
        prediction = hold[validation_mask] + predict_ridge(model, x[validation_mask])
        prediction[:, 6] = wrap_deg(prediction[:, 6])
        predicted = np.asarray([normalize_pair(row) for row in prediction])
        target = y[validation_mask]
        upper = angular_deg(predicted[:, 0:3], target[:, 0:3])
        forearm = angular_deg(predicted[:, 3:6], target[:, 3:6])
        combined = np.r_[upper, forearm]
        roll = np.abs(wrap_deg(predicted[:, 6] - target[:, 6]))
        score = float(np.percentile(combined, 95))
        entry = {"lambda": float(lam), "val_direction_p95_deg": score,
                 "val_direction_median_deg": float(np.median(combined)),
                 "val_roll_p95_deg": float(np.percentile(roll, 95))}
        selection.append(entry)
        if best is None or score < best[0]:
            best = (score, lam, entry)
    final = fit_ridge(x, residual, best[1])
    return final, {"parameterization": "residual_from_hold", "split_time_s": split_time,
                   "validation": selection,
                   "selected_lambda": float(best[1]),
                   "train_samples": int(train_mask.sum()),
                   "validation_samples": int(validation_mask.sum()),
                   "all_train_samples": int(len(x)), "feature_dim": int(x.shape[1])}


def evaluate_task_a_predictions(ref, t, intervals_by_length, ridge_model):
    summary = {}
    for length_s, n_frames, intervals in intervals_by_length:
        method_errors = {method: {"upper": [], "forearm": [], "roll": []} for method in METHODS}
        valid_frames_by_length = 0
        for start, end in intervals:
            history = history_indices(ref, start)
            if history is None:
                continue
            for j in range(start, end + 1):
                if ref["dir_ok"][j]:
                    valid_frames_by_length += 1
                for method in METHODS:
                    prediction = frame_prediction(ref, t, history, j, length_s, method, ridge_model)
                    if ref["dir_ok"][j]:
                        upper = float(angular_deg(prediction[0:3], ref["segments"][j, 0]))
                        forearm = float(angular_deg(prediction[3:6], ref["segments"][j, 1]))
                        method_errors[method]["upper"].append(upper)
                        method_errors[method]["forearm"].append(forearm)
                    if np.isfinite(ref["delta"][j]):
                        roll = float(abs(wrap_deg(prediction[6] - ref["delta"][j])))
                        method_errors[method]["roll"].append(roll)
        block = {"length_s": float(length_s), "frames": int(n_frames),
                 "n_intervals": len(intervals), "masked_frames_with_direction_gt": int(valid_frames_by_length),
                 "methods": {}}
        for method in METHODS:
            upper = np.asarray(method_errors[method]["upper"])
            forearm = np.asarray(method_errors[method]["forearm"])
            combined = np.r_[upper, forearm]
            block["methods"][method] = {
                "direction_combined": error_stats(combined),
                "upper": error_stats(upper),
                "forearm": error_stats(forearm),
                "roll": error_stats(method_errors[method]["roll"]),
            }
        summary[f"{length_s:.1f}s"] = block
    return summary


def test_intervals(t, repeats, seed):
    rng = np.random.default_rng(seed + 101)
    result = []
    for length_s, n_frames in zip(MASK_LENGTHS_S, MASK_FRAMES):
        intervals = sample_intervals(t, TRAIN_END_S, TEST_END_S, n_frames, repeats, rng)
        result.append((length_s, n_frames, intervals))
    return result


def replay_task_a(frames, t, scale, ref, intervals_by_length, ridge_model, *,
                  repeats_for_replay=20, workers=8, seed=SEED, session_dir=DEFAULT_SESSION,
                  progress=None):
    tasks = []
    neutral = ref["neutral"]
    for length_s, n_frames, intervals in intervals_by_length:
        chosen = intervals[:repeats_for_replay]
        for start, end in chosen:
            history = history_indices(ref, start)
            if history is None:
                continue
            anchor = image_anchor_from_frame(frames[int(history[-1])])
            bone_lengths = ref["lengths"][int(history[-1])]
            for method in METHODS:
                payload = {"method": method, "interval": (start, end), "duration_s": length_s,
                           "anchor": anchor, "bone_lengths": bone_lengths, "neutral": neutral}
                if method != "hold":
                    predictions = np.asarray([
                        frame_prediction(ref, t, history, j, length_s, method, ridge_model)
                        for j in range(start, end + 1)])
                    payload["predictions"] = predictions
                tasks.append((f"{length_s:.1f}s", method, payload))
    results = {f"{length_s:.1f}s": {method: [] for method in METHODS}
               for length_s, _, _ in intervals_by_length}
    if workers <= 1:
        _replay_initializer(str(session_dir))
        for label, method, payload in tasks:
            results[label][method].append(_replay_task(payload))
    else:
        context = mp.get_context("fork")
        with context.Pool(processes=workers, initializer=_replay_initializer,
                          initargs=(str(session_dir),)) as pool:
            for index, ((label, method, _), metrics) in enumerate(
                    zip(tasks, pool.imap(_replay_task, [item[2] for item in tasks], chunksize=1), strict=True)):
                results[label][method].append(metrics)
                if progress and index % 20 == 0:
                    progress(f"replay {index + 1}/{len(tasks)}")
    return {label: {method: summarize_replays(items) for method, items in methods.items()}
            for label, methods in results.items()}


# ---------------------------------------------------------------------------
# Task B
# ---------------------------------------------------------------------------
def task_b_features(ref, t, history, hand_vectors, target_index, angles=False):
    roll = ref["delta"][history]
    hand = hand_vectors[history]
    times = t[history]
    offsets = t[target_index] - times
    steps = np.r_[0., np.diff(times)]
    return np.r_[roll, hand.ravel(), offsets, steps]


def build_task_b_dataset(ref, t, hand_vectors, include_current=False):
    valid = np.flatnonzero(ref["valid"])
    first_position = K_CONTEXT - 1 if include_current else K_CONTEXT
    features, targets, lasts, times = [], [], [], []
    for position in range(first_position, len(valid)):
        index = int(valid[position])
        if include_current:
            history = valid[position - K_CONTEXT + 1:position + 1]
            last = float(ref["delta"][history[-2]])
        else:
            history = valid[position - K_CONTEXT:position]
            last = float(ref["delta"][history[-1]])
        if not np.isfinite(hand_vectors[history]).all():
            continue
        features.append(task_b_features(ref, t, history, hand_vectors, index))
        targets.append(float(ref["delta"][index]))
        lasts.append(last)
        times.append(float(t[index]))
    return {"X": np.asarray(features, dtype=float), "y": np.asarray(targets, dtype=float),
            "last": np.asarray(lasts, dtype=float), "time": np.asarray(times, dtype=float)}


def fit_task_b_model(dataset, train_end=TRAIN_END_S, *, residual_from_last):
    train_all = dataset["time"] < train_end
    split_time = train_end * 0.8
    train_mask = dataset["time"] < split_time
    validation_mask = train_all & ~train_mask
    if train_mask.sum() < 30 or validation_mask.sum() < 5:
        raise RuntimeError("task B dataset too small for validation split")
    target = dataset["y"] - dataset["last"] if residual_from_last else dataset["y"]
    selection = []
    best = None
    for lam in RIDGE_LAMBDAS:
        model = fit_ridge(dataset["X"][train_mask], target[train_mask, None], lam)
        predicted = predict_ridge(model, dataset["X"][validation_mask])[:, 0]
        if residual_from_last:
            predicted = predicted + dataset["last"][validation_mask]
        errors = np.abs(wrap_deg(predicted - dataset["y"][validation_mask]))
        score = float(np.percentile(errors, 95))
        entry = {"lambda": float(lam), "val_p95_deg": score,
                 "val_median_deg": float(np.median(errors))}
        selection.append(entry)
        if best is None or score < best[0]:
            best = (score, lam)
    final = fit_ridge(dataset["X"][train_all], target[train_all, None], best[1])
    final["subtract_last"] = bool(residual_from_last)
    return final, {"parameterization": "residual_from_last_past" if residual_from_last else "absolute",
                   "subtract_last": bool(residual_from_last),
                   "split_time_s": split_time, "validation": selection,
                   "selected_lambda": float(best[1]),
                   "train_samples": int(train_mask.sum()),
                   "validation_samples": int(validation_mask.sum()),
                   "all_train_samples": int(train_all.sum()),
                   "feature_dim": int(dataset["X"].shape[1])}


def roll_jitter(series, t, mask, max_gap_s=0.1):
    values = []
    indices = np.flatnonzero(mask)
    for a, b in zip(indices[:-1], indices[1:]):
        if b != a + 1 or t[b] - t[a] > max_gap_s:
            continue
        if np.isfinite(series[a]) and np.isfinite(series[b]):
            values.append(abs(float(wrap_deg(series[b] - series[a]))))
    return error_stats(values)


def task_b_series(ref, t, hand_vectors, model, *, include_current):
    count = len(t)
    valid = np.flatnonzero(ref["valid"])
    series = np.full(count, np.nan)
    first_position = K_CONTEXT - 1 if include_current else K_CONTEXT
    for position in range(first_position, len(valid)):
        index = int(valid[position])
        history = (valid[position - K_CONTEXT + 1:position + 1] if include_current
                   else valid[position - K_CONTEXT:position])
        if not np.isfinite(hand_vectors[history]).all():
            continue
        feature = task_b_features(ref, t, history, hand_vectors, index)
        prediction = float(predict_ridge(model, feature)[0, 0])
        if model["subtract_last"]:
            prediction += float(ref["delta"][history[-2] if include_current else history[-1]])
        series[index] = float(wrap_deg(prediction))
    return series


def evaluate_task_b(ref, t, stages, hand_vectors, models):
    count = len(t)
    valid = ref["valid"]
    delta = ref["delta"]
    roll_target = np.where(valid, delta, np.nan)
    lowpass = filter_roll(roll_target, t, mode="lowpass")
    one_euro = filter_roll(roll_target, t, **ROLL_FILTER_ONE_EURO)
    archived_beta = filter_roll(roll_target, t, mode="one_euro",
                                min_cutoff_hz=1.5, beta=0.15, d_cutoff_hz=1.0)
    hold = np.zeros(count)
    value = 0.0
    for i in range(count):
        if np.isfinite(roll_target[i]):
            value = roll_target[i]
        hold[i] = value
    series_by_method = {
        "raw": delta, "hold": hold, "lowpass_3hz": lowpass,
        "one_euro_1.5_0.08": one_euro, "one_euro_1.5_0.15_reference": archived_beta,
        "ridge_history_k12": task_b_series(ref, t, hand_vectors, models["history"],
                                           include_current=False),
        "ridge_window_k12": task_b_series(ref, t, hand_vectors, models["window"],
                                          include_current=True),
    }
    test_mask = valid & (t >= TRAIN_END_S)
    train_mask = valid & (t < TRAIN_END_S)
    still_mask = valid & (t >= 0.0) & (t <= 5.0)
    finite_all = np.ones(count, dtype=bool)
    for series in series_by_method.values():
        finite_all &= np.isfinite(series)
    common_test = test_mask & finite_all
    common_still = still_mask & finite_all
    results = {
        "frames_valid_total": int(valid.sum()),
        "frames_valid_train": int(train_mask.sum()),
        "frames_valid_test": int(test_mask.sum()),
        "common_test_frames": int(common_test.sum()),
        "common_still_frames": int(common_still.sum()),
        "methods": {},
        "note": ("raw/hold errors are zero on valid frames because the gate passes the current "
                 "observation through; their jitter reflects the unfiltered signal. All methods "
                 "are scored on identical common frames (finite predictions for every method)."),
    }
    for name, series in series_by_method.items():
        error = np.abs(wrap_deg(series[common_test] - delta[common_test]))
        results["methods"][name] = {
            "test_error_deg": error_stats(error),
            "test_error_median_deg": error_stats(error)["median"],
            "full_error_deg": error_stats(
                np.abs(wrap_deg(series[valid & np.isfinite(series)] - delta[valid & np.isfinite(series)]))),
            "jitter_still_p95_deg": roll_jitter(series, t, common_still)["p95"],
            "jitter_still_deg": roll_jitter(series, t, common_still),
            "jitter_test_deg": roll_jitter(series, t, common_test),
        }
    results["model_series"] = series_by_method["ridge_history_k12"]
    results["window_series"] = series_by_method["ridge_window_k12"]
    return results


def replay_unmasked(frames, t, scale, ref, roll_override=None, session_dir=None):
    """Replay the test segment through PostureEngine (optionally overriding hand roll)."""
    shapes = _engine_shared()
    safety = SafetyChecker()
    test_start = int(np.flatnonzero(t >= TRAIN_END_S)[0])
    t_test = t[test_start:]
    frames_test = []
    for index in range(test_start, len(frames)):
        frame = frames[index]
        if roll_override is not None and np.isfinite(roll_override[index]):
            rebuilt = reconstruct_hand_roll(frame, ref["neutral"] + float(roll_override[index]))
            frames_test.append(rebuilt if rebuilt is not None else frame)
        else:
            frames_test.append(frame)
    engine = PostureEngine(image_scale=scale, **{
        "model": shapes["model"], "tcp": shapes["tcp"], "shape": shapes["shape"],
        "display": shapes["display"], "preview_cfg": shapes["preview_cfg"]})
    results = [engine.step(frame, frame, float(t_test[i])) for i, frame in enumerate(frames_test)]
    ref_test = {"segments": ref["segments"][test_start:], "delta": ref["delta"][test_start:],
                "dir_ok": ref["dir_ok"][test_start:], "neutral": ref["neutral"]}
    return metrics_from_replay(engine, results, ref_test, t_test,
                               (0, len(t_test) - 1), scale, safety, shapes)


# ---------------------------------------------------------------------------
# robustness zero-shot completion
# ---------------------------------------------------------------------------
def complete_variant_frames(frames, t, scale, ref, ridge_model):
    """Fill gate-blocking missing right arm landmarks with the Task A ridge model.

    Only frames missing the right elbow or wrist are completed; frames whose arm
    is intact but whose hand hints are missing already track through the gate and
    are left untouched (roll is Task B's scope, not Task A's gate repair).
    """
    completed = list(frames)
    torso_cache = build_torso_cache(frames)
    applied = 0
    skipped_no_history = 0
    skipped_torso = 0
    skipped_hand_only = 0
    valid = ref["valid"]
    for index in range(len(frames)):
        frame = frames[index]
        arm_missing = (point_array(frame["landmarks"], "right_elbow") is None or
                       point_array(frame["landmarks"], "right_wrist") is None)
        if not arm_missing:
            if any(point_array(frame["landmarks"], name) is None for name in MASKED_LANDMARKS):
                skipped_hand_only += 1
            continue
        history_valid = np.flatnonzero(valid[:index])
        if len(history_valid) < K_CONTEXT:
            skipped_no_history += 1
            continue
        history = history_valid[-K_CONTEXT:]
        if point_array(frame["landmarks"], "right_shoulder") is None or torso_cache[index] is None:
            skipped_torso += 1
            continue
        anchor = image_anchor_from_frame(frames[int(history[-1])])
        bone_lengths = ref["lengths"][int(history[-1])]
        duration_s = 0.5
        prediction = frame_prediction(ref, t, history, index, duration_s, "ridge", ridge_model)
        rebuilt = reconstruct_frame(frame, prediction[0:3], prediction[3:6],
                                    float(prediction[6]), bone_lengths, ref["neutral"], anchor,
                                    fallback_torso=torso_cache[index])
        if rebuilt is None:
            skipped_torso += 1
            continue
        completed[index] = rebuilt
        applied += 1
    return completed, {"applied_frames": applied, "skipped_no_history": skipped_no_history,
                       "skipped_torso": skipped_torso, "skipped_hand_only": skipped_hand_only}


def evaluate_robustness_probe(root, ridge_model, seed=SEED):
    from evaluate_robustness import continuity_metrics, similarity_metrics
    root = Path(root)
    sessions = sorted(path for path in root.iterdir()
                      if path.is_dir() and (path / "pose_frames.jsonl").is_file()
                      and (path / "meta.json").is_file())
    archived = {}
    summary_path = root / "summary.json"
    if summary_path.is_file():
        archived = json.loads(summary_path.read_text(encoding="utf-8")).get("sessions", {})
    shapes = _engine_shared()
    output = {}
    for session in sessions:
        frames, t, scale, meta = load_variant(session)
        ref = build_reference(frames, t, scale)

        def run(stream):
            engine = PostureEngine(image_scale=scale, **{
                "model": shapes["model"], "tcp": shapes["tcp"], "shape": shapes["shape"],
                "display": shapes["display"], "preview_cfg": shapes["preview_cfg"]})
            results = [engine.step(frame, frame, float(t[i])) for i, frame in enumerate(stream)]
            continuity = continuity_metrics(t, [r["status"] for r in results],
                                             [r["calibrated"] for r in results])
            similarity = similarity_metrics(engine, results)
            return {
                "tracking_frames": continuity["tracking_frames"],
                "tracking_fraction": continuity["tracking_fraction"],
                "first_tracking_time_s": continuity["first_tracking_time_s"],
                "status_counts": continuity["status_counts"],
                "recovery_count": continuity["recovery_count"],
                "longest_gap_s": continuity["longest_gap_s"],
                "similarity": similarity,
            }

        baseline = run(frames)
        completed_frames, completion_stats = complete_variant_frames(frames, t, scale, ref, ridge_model)
        completed = run(completed_frames)
        archived_session = archived.get(session.name, {})
        archived_cont = archived_session.get("continuity", {})
        archived_sim = archived_session.get("similarity") or {}
        output[session.name] = {
            "frames": len(frames),
            "baseline": baseline,
            "completed": completed,
            "completion": completion_stats,
            "archived": {
                "tracking_fraction": archived_cont.get("tracking_fraction"),
                "tracking_frames": archived_cont.get("tracking_frames"),
                "S_full": archived_sim.get("full"),
                "S_arm": archived_sim.get("arm_shape"),
            },
        }
    return output


# ---------------------------------------------------------------------------
# baseline reproduction
# ---------------------------------------------------------------------------
def baseline_reproduction(session_dir, frames, t, stages, scale, ref):
    import posture_follow_preview as pfp
    shapes = _engine_shared()
    archived_preview = json.loads((Path(session_dir) / "preview_summary.json").read_text(encoding="utf-8"))
    solve_reports = {}
    for mode in ("one_euro", "lowpass"):
        _, report = pfp.solve(Path(session_dir), audit=False, roll_filter=mode)
        solve_reports[mode] = {
            "forearm_roll": report["forearm_roll"],
            "j5": report["j5"],
            "similarity": report["similarity"],
            "step_bound_active_frames": report["step_bound_active_frames"],
            "max_joint_step_deg": report["max_joint_step_deg"],
        }
    # Full-session engine run (default one_euro beta 0.08) and test-segment slice.
    safety = SafetyChecker()
    engine = PostureEngine(image_scale=scale, **{
        "model": shapes["model"], "tcp": shapes["tcp"], "shape": shapes["shape"],
        "display": shapes["display"], "preview_cfg": shapes["preview_cfg"]})
    results = [engine.step(frame, frame, float(t[i])) for i, frame in enumerate(frames)]
    full_metrics = metrics_from_replay(engine, results, ref, t, (0, len(t) - 1), scale, safety, shapes)
    test_start = int(np.flatnonzero(t >= TRAIN_END_S)[0])
    engine_test = PostureEngine(image_scale=scale, **{
        "model": shapes["model"], "tcp": shapes["tcp"], "shape": shapes["shape"],
        "display": shapes["display"], "preview_cfg": shapes["preview_cfg"]})
    t_test = t[test_start:]
    results_test = []
    for i, frame in enumerate(frames[test_start:]):
        results_test.append(engine_test.step(frame, frame, float(t_test[i])))
    ref_test = {"segments": ref["segments"][test_start:], "delta": ref["delta"][test_start:],
                "dir_ok": ref["dir_ok"][test_start:], "neutral": ref["neutral"]}
    test_metrics = metrics_from_replay(engine_test, results_test, ref_test, t_test,
                                       (0, len(t_test) - 1), scale, safety, shapes)
    test_mask = (t >= TRAIN_END_S) & (t <= TEST_END_S)
    baseline = {
        "archived_preview_summary": {
            "forearm_roll_error_deg": archived_preview["forearm_roll"]["error_deg"],
            "similarity": archived_preview["similarity"],
            "j5": {k: archived_preview["j5"].get(k) for k in
                   ("mode", "updated_frames", "step_limited_frames", "range_deg", "roll_filter")},
        },
        "solve_reports": solve_reports,
        "engine_full": full_metrics,
        "engine_test_segment": test_metrics,
        "test_segment_frames": int(test_mask.sum()),
        "test_segment_valid_direction_frames": int((ref["dir_ok"] & test_mask).sum()),
        "test_segment_valid_roll_frames": int((ref["roll_ok"] & test_mask).sum()),
    }
    return baseline


# ---------------------------------------------------------------------------
# main probe
# ---------------------------------------------------------------------------
def run_probe(session=DEFAULT_SESSION, robustness=DEFAULT_ROBUSTNESS, out=DEFAULT_OUT,
              seed=SEED, repeats=20, train_repeats=40, replay_repeats=20, workers=8,
              progress=None):
    started = perf_counter()
    def note(message):
        if progress:
            progress(f"[{perf_counter() - started:6.1f}s] {message}")

    session = Path(session)
    note("loading gate session")
    frames, t, stages, scale, ref = load_gate_session(session)
    hand_vectors = np.full((len(frames), 3), np.nan)
    for i, frame in enumerate(frames):
        if ref["valid"][i]:
            vector = hand_perpendicular_torso(frame)
            if vector is not None:
                hand_vectors[i] = vector

    note("reproducing baseline")
    baseline = baseline_reproduction(session, frames, t, stages, scale, ref)

    note("task A: building training dataset")
    dataset_a = build_task_a_dataset(ref, t, TRAIN_END_S, train_repeats, seed)
    model_a, model_a_info = fit_task_a_model(dataset_a)

    note("task A: evaluating prediction metrics")
    intervals_a = test_intervals(t, repeats, seed)
    task_a_predictions = evaluate_task_a_predictions(ref, t, intervals_a, model_a)

    note("task A: replaying through PostureEngine")
    task_a_replay = replay_task_a(
        frames, t, scale, ref, intervals_a, model_a, repeats_for_replay=replay_repeats,
        workers=workers, seed=seed, session_dir=session, progress=note)

    note("task B: building dataset and evaluating filters")
    dataset_b_history = build_task_b_dataset(ref, t, hand_vectors, include_current=False)
    dataset_b_window = build_task_b_dataset(ref, t, hand_vectors, include_current=True)
    model_b_history, model_b_history_info = fit_task_b_model(dataset_b_history, residual_from_last=True)
    model_b_window, model_b_window_info = fit_task_b_model(dataset_b_window, residual_from_last=False)
    model_b_info = {"history_k12": model_b_history_info, "window_k12": model_b_window_info}
    task_b = evaluate_task_b(ref, t, stages, hand_vectors,
                             {"history": model_b_history, "window": model_b_window})
    model_series = task_b.pop("model_series")
    task_b.pop("window_series")

    note("task B: replaying unmasked test segment")
    replay_b_baseline = replay_unmasked(frames, t, scale, ref, roll_override=None)
    replay_b_model = replay_unmasked(frames, t, scale, ref, roll_override=model_series)

    note("criterion 2: unmasked Task A replay (no completion invoked)")
    replay_unmasked_a = replay_unmasked(frames, t, scale, ref, roll_override=None)

    note("criterion 3: robustness variants zero-shot completion")
    robustness_probe = evaluate_robustness_probe(robustness, model_a, seed)
    archived_robustness = json.loads((Path(robustness) / "summary.json").read_text(encoding="utf-8"))["sessions"] \
        if (Path(robustness) / "summary.json").is_file() else {}

    # ---- criteria -------------------------------------------------------
    criteria = {}

    def method_p95(length_key, method):
        return task_a_predictions[length_key]["methods"][method]["direction_combined"]["p95"]

    hold_05 = method_p95("0.5s", "hold")
    ridge_05 = method_p95("0.5s", "ridge")
    ratio_05 = ridge_05 / hold_05 if hold_05 else None
    short_ok = all(method_p95(key, "ridge") <= method_p95(key, "hold")
                   for key in ("0.2s", "0.9s"))
    criteria["1_task_a_masked_direction"] = {
        "rule": "0.5 s ridge/hold direction P95 <= 0.70; 0.2 s and 0.9 s ridge P95 <= hold P95",
        "hold_p95_0.5s": hold_05, "ridge_p95_0.5s": ridge_05, "ratio_0.5s": ratio_05,
        "ratio_0.2s": method_p95("0.2s", "ridge") / method_p95("0.2s", "hold"),
        "ratio_0.9s": method_p95("0.9s", "ridge") / method_p95("0.9s", "hold"),
        "short_and_long_not_worse": bool(short_ok),
        "passed": bool(ratio_05 is not None and ratio_05 <= 0.70 and short_ok),
    }

    def relative_change(new, old):
        if new is None or old is None or old == 0:
            return None
        return float((new - old) / old)

    baseline_roll_test = baseline["engine_test_segment"]["similarity_test_segment"]["roll_error"]["p95"]
    base_dirs_upper = baseline["engine_test_segment"]["similarity_test_segment"]["upper_error"]
    base_dirs_fore = baseline["engine_test_segment"]["similarity_test_segment"]["forearm_error"]
    task_a_unmasked = replay_unmasked_a
    dir_change = max(
        abs(relative_change(task_a_unmasked["similarity_test_segment"]["upper_error"]["p95"],
                            base_dirs_upper["p95"]) or 0.0),
        abs(relative_change(task_a_unmasked["similarity_test_segment"]["forearm_error"]["p95"],
                            base_dirs_fore["p95"]) or 0.0))
    roll_change_a = abs(relative_change(
        task_a_unmasked["similarity_test_segment"]["roll_error"]["p95"], baseline_roll_test) or 0.0)
    step_base = baseline["engine_test_segment"]["frame_step_max_joint_deg"]["p95"]
    step_a = task_a_unmasked["frame_step_max_joint_deg"]["p95"]
    step_change_a = relative_change(step_a, step_base)
    criteria["2_unmasked_no_degradation"] = {
        "rule": "unmasked test segment direction/roll error relative change <= +5%; step P95 increase <= 10%",
        "direction_relative_change": dir_change, "roll_relative_change": roll_change_a,
        "step_p95_baseline_deg": step_base, "step_p95_task_a_deg": step_a,
        "step_relative_change": step_change_a,
        "task_b_roll_error_p95_change": relative_change(
            replay_b_model["similarity_test_segment"]["roll_error"]["p95"], baseline_roll_test),
        "task_b_step_p95_change": relative_change(
            replay_b_model["frame_step_max_joint_deg"]["p95"], step_base),
        "passed": bool(dir_change <= 0.05 and roll_change_a <= 0.05
                       and (step_change_a is None or step_change_a <= 0.10)),
    }

    robust_rows = {}
    robust_ok = True
    for name, block in robustness_probe.items():
        archived_cont = (archived_robustness.get(name) or {}).get("continuity", {})
        archived_sim = (archived_robustness.get(name) or {}).get("similarity") or {}
        baseline_frac = archived_cont.get("tracking_fraction",
                                          block["baseline"]["tracking_fraction"])
        baseline_full = archived_sim.get("full",
                                         (block["baseline"]["similarity"] or {}).get("full"))
        completed_frac = block["completed"]["tracking_fraction"]
        completed_sim = block["completed"]["similarity"] or {}
        completed_full = completed_sim.get("full")
        row_ok = (completed_frac >= baseline_frac - 1e-12 and
                  completed_full is not None and baseline_full is not None and
                  completed_full >= baseline_full - 0.005)
        robust_ok = robust_ok and row_ok
        robust_rows[name] = {
            "tracking_fraction_baseline": baseline_frac,
            "tracking_fraction_completed": completed_frac,
            "S_full_baseline": baseline_full,
            "S_full_completed": completed_full,
            "S_full_delta": None if (completed_full is None or baseline_full is None)
            else float(completed_full - baseline_full),
            "completion_applied_frames": block["completion"]["applied_frames"],
            "passed": bool(row_ok),
        }
    criteria["3_robustness_zero_shot"] = {
        "rule": "tracking coverage >= archived default; S_full drop <= 0.005",
        "variants": robust_rows, "passed": bool(robust_ok),
    }

    b_methods = task_b["methods"]
    oe_p95 = b_methods["one_euro_1.5_0.08"]["test_error_deg"]["p95"]
    oe_jitter = b_methods["one_euro_1.5_0.08"]["jitter_still_deg"]["p95"]
    variants = {}
    for variant in ("ridge_history_k12", "ridge_window_k12"):
        ridge_p95 = b_methods[variant]["test_error_deg"]["p95"]
        ridge_jitter = b_methods[variant]["jitter_still_deg"]["p95"]
        ratio = None if (ridge_p95 is None or not oe_p95) else float(ridge_p95 / oe_p95)
        jitter_ratio = None if (ridge_jitter is None or not oe_jitter) else float(
            ridge_jitter / oe_jitter)
        variants[variant] = {
            "ridge_test_error_p95_deg": ridge_p95, "ratio_p95": ratio,
            "ridge_still_jitter_p95_deg": ridge_jitter, "jitter_ratio": jitter_ratio,
            "passed": bool(ridge_p95 is not None and oe_p95 and ridge_p95 <= 0.80 * oe_p95
                           and ridge_jitter is not None and oe_jitter is not None
                           and ridge_jitter <= 1.10 * oe_jitter),
        }
    criteria["4_task_b_roll_forecast"] = {
        "rule": ("ridge roll error P95 <= 0.80 * One-Euro P95 (>=20% lower) and still-segment "
                 "jitter P95 <= 1.10 * One-Euro; primary model is strictly past K=12 history, "
                 "window variant includes the current frame"),
        "one_euro_test_error_p95_deg": oe_p95,
        "one_euro_still_jitter_p95_deg": oe_jitter,
        "variants": variants,
        "passed": bool(any(entry["passed"] for entry in variants.values())),
    }

    elapsed = perf_counter() - started
    result = {
        "probe": "ROG-19 C2 Phase 9 masked completion and roll forecasting offline probe",
        "seed": int(seed),
        "hyperparameters": {
            "K_context": K_CONTEXT, "mask_lengths_s": list(MASK_LENGTHS_S),
            "mask_frames": list(MASK_FRAMES), "nominal_fps": NOMINAL_FPS,
            "repeats": int(repeats), "train_repeats": int(train_repeats),
            "replay_repeats": int(replay_repeats), "train_end_s": TRAIN_END_S,
            "test_start_s": TRAIN_END_S, "test_end_s": TEST_END_S,
            "ridge_lambdas": list(RIDGE_LAMBDAS),
            "task_a_model": model_a_info, "task_b_model": model_b_info,
            "one_euro": ROLL_FILTER_ONE_EURO,
        },
        "data": {
            "session": str(session), "frames": len(frames),
            "valid_direction_frames": int(ref["dir_ok"].sum()),
            "valid_roll_frames": int(ref["roll_ok"].sum()),
            "roll_neutral_deg": float(ref["neutral"]),
            "test_frames": int((t >= TRAIN_END_S).sum()),
            "test_valid_direction_frames": int((ref["dir_ok"] & (t >= TRAIN_END_S)).sum()),
            "test_valid_roll_frames": int((ref["roll_ok"] & (t >= TRAIN_END_S)).sum()),
        },
        "baseline": baseline,
        "task_a": {
            "training_dataset": {
                "samples": int(len(dataset_a["Y"])),
                "mask_start_time_range_s": [float(dataset_a["start_time"].min()),
                                            float(dataset_a["start_time"].max())],
                "counts_by_length": {f"{length_s:.1f}s": int((dataset_a["length_s"] == length_s).sum())
                                     for length_s in MASK_LENGTHS_S},
            },
            "prediction_metrics": task_a_predictions,
            "replay_metrics": task_a_replay,
        },
        "task_b": task_b,
        "task_b_note": ("Task B error is measured against the raw analytic roll delta (pseudo-label). "
                        "Strictly-past history K=12 is the primary model; the window variant also "
                        "sees the current frame like the causal filters."),
        "replays_unmasked": {
            "baseline_one_euro": replay_b_baseline,
            "task_b_model_roll": replay_b_model,
            "task_a_unmasked": replay_unmasked_a,
        },
        "robustness": robustness_probe,
        "criteria": criteria,
        "elapsed_s": float(elapsed),
        "commands": {
            "run": (f"source /opt/ros/jazzy/setup.bash && cd {SOFTWARE} && "
                    f"/usr/bin/python3 Phase9_Arm_Retargeting/scripts/phase9_masked_probe.py "
                    f"--out {out} --seed {seed} --repeats {repeats} "
                    f"--train-repeats {train_repeats} --replay-repeats {replay_repeats} "
                    f"--workers {workers}")
        },
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--session", type=Path, default=DEFAULT_SESSION)
    parser.add_argument("--robustness", type=Path, default=DEFAULT_ROBUSTNESS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--train-repeats", type=int, default=40)
    parser.add_argument("--replay-repeats", type=int, default=20)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    result = run_probe(args.session, args.robustness, args.out, args.seed, args.repeats,
                       args.train_repeats, args.replay_repeats, args.workers,
                       progress=lambda message: print(message, flush=True))
    args.out = Path(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                        encoding="utf-8")
    print(json.dumps({"out": str(args.out), "criteria": result["criteria"],
                      "elapsed_s": result["elapsed_s"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
