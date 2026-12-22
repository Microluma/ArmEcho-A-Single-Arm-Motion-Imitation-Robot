"""Incremental (single-frame) Phase 9 posture-follow engine (RT-01).

Stateful form of the default `posture_follow_preview.solve` mapping:
  pose frame -> GateTracker (torso cache / wrist overlap)
             -> neutral calibration (first neutral_frames frames ending at the
                first tracking frame, directions + forearm-roll neutral)
             -> mirror / front_flip torso-frame target transform (torso frame
                first, then display inverse) and optional elbow_branch J4 limits
             -> J1-J4 direction least-squares fit with prior + 400 deg/s step
                window + joint limits
             -> optional J5 zero calibration against the directed human hand
                axis, then forearm-roll One-Euro/lowpass + step window
             -> joint vector q (rad)

No ROS dependency: one `step()` call per frame, frame records use the same
`phase9.human_pose.v1` schema as `pose_frames.jsonl`.  Feeding an archived
session reproduces `assets/local_validation_01_gate/local_tcp_preview.npz`
(see `tests/test_realtime_engine.py`).

Differences from the batch solve (edge cases only, documented on purpose):
  * nothing is emitted before calibration completes (`q_rad` is None while the
    first `neutral_frames` frames are buffered; the batch solve reports the
    calibrated q0 for those past frames);
  * when the calibration window holds no valid hand-roll sample, the online
    roll neutral falls back to the samples seen so far instead of the whole
    recording (the batch solver sees future frames).  Window/sample/warning
    fields match whenever the window has at least one valid sample, which is
    covered by the offline-online consistency tests.
"""

from __future__ import annotations

from pathlib import Path
import sys
from time import perf_counter
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

PROJECT = Path(__file__).resolve().parents[1]
SOFTWARE = PROJECT.parent
# Allow running the online scripts directly (python3 Phase9/scripts/realtime_node.py).
for _entry in (SOFTWARE, SOFTWARE / "Phase8_Workspace_Analysis/scripts"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

from arm5dof.se3 import se3_exp  # noqa: E402
from human_arm import measure_forearm_roll, read_frames  # noqa: E402
from pose_gate import CONFIDENCE, GateTracker  # noqa: E402
from posture_follow_preview import (DEFAULT_PRIOR_WEIGHT, DEFAULT_RATE_DEG_S,  # noqa: E402
                                    DEFAULT_ROLL_FILTER,
                                    GEOMETRIC_LIMITS_DEG, J5_REFERENCE_DEG,
                                    ROLL_CUTOFF_HZ, ROLL_FILTER_MODES, OneEuroRollFilter,
                                    aligned_j5_reference_deg, calibrate, elbow_branch_limits,
                                    elbow_straight_q4, fit_directions, j5_sign, roll_neutral_deg,
                                    settings, transform_torso_segment, wrap_deg)
from workspace_core import audited_model  # noqa: E402

URDF = SOFTWARE / "ros2_ws/src/arm5dof_description/urdf/arm_5dof.urdf"


def _origin_matrix(joint):
    origin = joint.find("origin")
    matrix = np.eye(4)
    matrix[:3, 3] = np.fromstring(origin.attrib["xyz"], sep=" ")
    matrix[:3, :3] = Rotation.from_euler("xyz", np.fromstring(origin.attrib["rpy"], sep=" ")).as_matrix()
    return matrix


class ShapeKinematics:
    """URDF-free copy of align_recorded_posture.ShapeModel (same numbers, no rclpy)."""

    def __init__(self, model, tcp):
        self.screws = model.slist.T
        self.home_tcp = (model.M @ tcp)[:3, 3]
        joints = {n.attrib["name"]: n for n in ET.parse(URDF).getroot().findall("joint")}
        pose = np.eye(4)
        points = []
        for i in range(1, 6):
            pose = pose @ _origin_matrix(joints[f"J{i}"])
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


DEFAULT_PREDICT_DAMPING = 0.5
DEFAULT_PREDICT_TAU_S = 0.05
DEFAULT_PREDICT_MAX_LEAD_DEG = 8.0


def update_velocity_ema(velocity, q, q_prev, dt, *, tau_s, active=True):
    """Exponential moving average of joint velocity (rad/s) for RT-07 lead.

    ``active`` means the step actually tracked a new input; inactive/hold
    frames decay the estimate towards zero so holds never extrapolate.
    """
    velocity = np.asarray(velocity, dtype=float)
    tau = max(float(tau_s), 1e-4)
    dt = max(float(dt), 0.0)
    if active and q is not None and q_prev is not None and dt > 0.0:
        raw = (np.asarray(q, dtype=float) - np.asarray(q_prev, dtype=float)) / max(dt, 1e-4)
        alpha = 1. - np.exp(-dt / tau)
        return alpha * raw + (1. - alpha) * velocity
    return velocity * np.exp(-dt / tau)


def prediction_lead_rad(velocity, *, predict_s, damping, max_lead_deg):
    """Clipped, damped velocity feed-forward: predict_s * damping * omega."""
    velocity = np.asarray(velocity, dtype=float)
    if predict_s <= 0.0 or damping <= 0.0:
        return np.zeros_like(velocity)
    max_lead = np.deg2rad(max(float(max_lead_deg), 0.0))
    return np.clip(float(predict_s) * float(damping) * velocity, -max_lead, max_lead)


class PostureEngine:
    """Frame-by-frame J1-J5 posture imitation with the offline defaults."""

    def __init__(self, *, model=None, tcp=None, shape=None, display=None, limits_deg=None,
                 preview_cfg=None, rate_limit_deg_s=DEFAULT_RATE_DEG_S,
                 prior_weight=DEFAULT_PRIOR_WEIGHT, hold_j5=False, wrist_gate=True,
                 side="right", confidence=CONFIDENCE, image_scale=None, seed=9, timing=None,
                 roll_filter=DEFAULT_ROLL_FILTER, mirror=False, front_flip=False,
                 elbow_branch="any", neutral_frames=None, calibrate_j5_zero=False,
                 predict_s=0.0, predict_damping=DEFAULT_PREDICT_DAMPING,
                 predict_tau_s=DEFAULT_PREDICT_TAU_S,
                 predict_max_lead_deg=DEFAULT_PREDICT_MAX_LEAD_DEG):
        if roll_filter not in ROLL_FILTER_MODES:
            raise ValueError(f"Unknown roll filter mode: {roll_filter}")
        if elbow_branch not in ("any", "positive", "negative"):
            raise ValueError(f"Unknown elbow_branch: {elbow_branch}")
        if neutral_frames is not None and int(neutral_frames) < 1:
            raise ValueError("neutral_frames must be positive")
        if not 0.0 <= float(predict_s) <= 0.2:
            raise ValueError("predict_s must be within [0, 0.2] seconds")
        if not 0.0 <= float(predict_damping) <= 1.0:
            raise ValueError("predict_damping must be within [0, 1]")
        if float(predict_tau_s) <= 0.0 or float(predict_max_lead_deg) < 0.0:
            raise ValueError("predict_tau_s must be > 0 and predict_max_lead_deg >= 0")
        upright = None
        if preview_cfg is None or display is None:
            preview_cfg, upright = settings()
        self.preview_cfg = preview_cfg
        self.neutral_frames = int(preview_cfg["neutral_frames"] if neutral_frames is None else neutral_frames)
        if model is None or tcp is None:
            model, tcp = audited_model()
        self.model = model
        self.shape = shape or ShapeKinematics(model, tcp)
        self.display = display if display is not None else Rotation.from_euler("xyz", upright["rpy_rad"])
        self._display_inv = self.display.inv()
        limits_deg = GEOMETRIC_LIMITS_DEG if limits_deg is None else limits_deg
        self.joint_limits = np.deg2rad(np.asarray(limits_deg, dtype=float))
        self.elbow_straight_q4 = elbow_straight_q4(self.shape)
        self.lower, self.upper = elbow_branch_limits(
            self.joint_limits[:, 0], self.joint_limits[:, 1], self.elbow_straight_q4, elbow_branch)
        self.rate_limit_deg_s = float(rate_limit_deg_s)
        self.prior_weight = float(prior_weight)
        self.hold_j5 = bool(hold_j5)
        self.side = side
        self.confidence = confidence
        self.image_scale = image_scale
        self.seed = seed
        self.timing = timing
        self.roll_filter = roll_filter
        self.mirror = bool(mirror)
        self.front_flip = bool(front_flip)
        self.elbow_branch = elbow_branch
        self.calibrate_j5_zero = bool(calibrate_j5_zero)
        self._j5_reference = J5_REFERENCE_DEG
        self._roll_neutral_info = {"neutral_deg": np.nan, "source": "none", "samples": 0,
                                   "low_sample": False, "warning": None}
        self._one_euro = OneEuroRollFilter() if roll_filter == "one_euro" else None
        self.predict_s = float(predict_s)
        self.predict_damping = float(predict_damping)
        self.predict_tau_s = float(predict_tau_s)
        self.predict_max_lead_deg = float(predict_max_lead_deg)
        self._velocity = np.zeros(5)
        self._velocity_q = None
        self.gate = GateTracker(side=side, confidence=confidence,
                                neutral_frames=self.neutral_frames,
                                wrist_gate=wrist_gate)

        self.calibrated = False
        self.q = None
        self.q0 = None
        self.calibration = None
        self.solver_failed_frames = []
        self._index = 0
        self._prev_t = None
        self._buffer = []          # last neutral_frames (target, phi_deg) pairs
        self._phi_seen = []        # finite roll samples seen before calibration
        self._roll_neutral = np.nan
        self._roll_available = False
        self._roll_value = 0.0
        self._roll_delta = None
        self._sign = 1.0

    # -- calibration -----------------------------------------------------
    def _neutral_roll(self, window_phi):
        return roll_neutral_deg(window_phi, self._phi_seen)

    def _calibrate(self, targets, phis):
        neutral = np.median(np.stack(targets), axis=0)
        neutral = neutral / np.linalg.norm(neutral, axis=1, keepdims=True)
        rng = np.random.default_rng(self.seed)
        reference = np.deg2rad(self.preview_cfg["reference_q_deg"])
        seeds = [reference, np.zeros(5), *rng.uniform(self.lower, self.upper, (60, 5))]
        q0, error, margin = calibrate(self.shape, neutral, self.lower, self.upper, seeds)
        q0[4] = np.deg2rad(J5_REFERENCE_DEG)
        info = self._neutral_roll(phis)
        self._roll_neutral_info = info
        self._roll_neutral = info["neutral_deg"]
        self._roll_available = bool(np.isfinite(self._roll_neutral)) and not self.hold_j5
        self._j5_reference = J5_REFERENCE_DEG
        j5_reference_source = "default"
        if self.calibrate_j5_zero and self._roll_available:
            self._j5_reference = aligned_j5_reference_deg(
                self.shape, self.model, q0, self._roll_neutral, self.mirror)
            q0[4] = np.deg2rad(self._j5_reference)
            j5_reference_source = "calibrated_hand_axis"
        elif not self._roll_available:
            j5_reference_source = "held"
        self.q0 = q0.copy()
        self.q = q0.copy()
        self._sign = j5_sign(self.shape, self.model, q0)
        self.calibration = {"direction_residual": float(error), "min_limit_margin_deg": margin,
                            "roll_neutral_deg": None if not np.isfinite(self._roll_neutral)
                            else float(self._roll_neutral),
                            "roll_neutral_source": info["source"],
                            "roll_neutral_samples": info["samples"],
                            "roll_neutral_low_sample": info["low_sample"],
                            "roll_neutral_warning": info["warning"],
                            "j5_reference_deg": float(self._j5_reference),
                            "j5_reference_source": j5_reference_source,
                            "calibrate_j5_zero": self.calibrate_j5_zero,
                            "j5_sign": self._sign,
                            "roll_available": self._roll_available}
        self.calibrated = True
        self._buffer = []
        self._phi_seen = []

    # -- one frame --------------------------------------------------------
    def step(self, frame, hint=None, time_s=None, image_scale=None):
        """Process one pose frame and return its joint state and diagnostics."""
        hint = frame if hint is None else hint
        started = perf_counter()
        t = frame["source_time_ms"] / 1000. if time_s is None else float(time_s)
        scale = self.image_scale if image_scale is None else image_scale
        index, prev_t = self._index, self._prev_t
        self._index += 1

        obs = self.gate.update(frame, hint, t, scale)
        gate_ms = (perf_counter() - started) * 1000.
        segments = obs["segments"]
        if segments is not None and np.isfinite(segments[0]).all():
            transformed = transform_torso_segment(segments, mirror=self.mirror,
                                                  front_flip=self.front_flip)
            target = self._display_inv.apply(transformed)
        else:
            target = None
        roll_started = perf_counter()
        phi_obs = measure_forearm_roll(hint, self.side, self.confidence)
        phi = float(phi_obs["roll_deg"]) if phi_obs["status"] == "visible" else np.nan
        roll_ms = (perf_counter() - roll_started) * 1000.
        if np.isfinite(phi):
            self._phi_seen.append(phi)
        self._buffer.append((target if target is not None else np.full((2, 3), np.nan), phi))
        if len(self._buffer) > self.neutral_frames:
            self._buffer.pop(0)

        calibrate_ms = 0.
        if (not self.calibrated and obs["status"] == "tracking" and target is not None):
            calibrate_started = perf_counter()
            targets = [item[0] for item in self._buffer]
            phis = [item[1] for item in self._buffer]
            self._calibrate(targets, phis)
            calibrate_ms = (perf_counter() - calibrate_started) * 1000.

        ok = (self.calibrated and obs["status"] == "tracking" and target is not None)
        dt = None if prev_t is None else t - prev_t

        solver_failed = step_limited = False
        delta = None
        filter_ms = 0.
        if self._roll_available and ok and np.isfinite(phi):
            filter_started = perf_counter()
            delta = float(wrap_deg(phi - self._roll_neutral))
            if self.mirror:
                delta = -delta
            if self._one_euro is not None:
                self._roll_value = float(self._one_euro.update(delta, 0. if dt is None else dt))
            else:
                dt_filter = 0. if dt is None else min(dt, 1. / 30.)
                alpha = 1. if dt_filter <= 0 else 1. - np.exp(-2. * np.pi * ROLL_CUTOFF_HZ * dt_filter)
                self._roll_value += alpha * float(wrap_deg(delta - self._roll_value))
            filter_ms = (perf_counter() - filter_started) * 1000.
        self._roll_delta = delta

        solve_ms = 0.
        solved_now = False
        if self.calibrated:
            if ok and index > 0:
                solve_started = perf_counter()
                step_rad = np.deg2rad(self.rate_limit_deg_s * (0. if dt is None else dt))
                lo = np.maximum(self.lower, self.q - step_rad)
                hi = np.minimum(self.upper, self.q + step_rad)
                result = fit_directions(self.shape, self.q, target, self.q, self.prior_weight, lo, hi)
                candidate = self.q.copy()
                if np.isfinite(result.x).all():
                    candidate = result.x.copy()
                    step_limited = bool(np.any(np.isclose(np.abs(candidate - self.q), step_rad,
                                                           atol=1e-7, rtol=0)))
                else:
                    self.solver_failed_frames.append(index)
                    solver_failed = True
                lead = prediction_lead_rad(self._velocity, predict_s=self.predict_s,
                                           damping=self.predict_damping,
                                           max_lead_deg=self.predict_max_lead_deg)
                if self.predict_s > 0.0 and not solver_failed and np.any(lead != 0.0):
                    candidate = np.clip(candidate + lead, self.lower, self.upper)
                    candidate = np.clip(candidate, lo, hi)
                if self._roll_available:
                    desired = np.deg2rad(self._j5_reference + self._sign * self._roll_value)
                else:
                    desired = np.deg2rad(self._j5_reference)
                if self.predict_s > 0.0:
                    desired = desired + float(lead[4])
                j5 = float(np.clip(desired, max(self.lower[4], self.q[4] - step_rad),
                                   min(self.upper[4], self.q[4] + step_rad)))
                candidate[4] = j5
                q_prev = self.q
                self.q = candidate
                solved_now = True
                dt_v = 0. if dt is None else dt
                self._velocity = update_velocity_ema(
                    self._velocity, self.q, q_prev, dt_v, tau_s=self.predict_tau_s,
                    active=not solver_failed)
                self._velocity_q = self.q.copy()
                solve_ms = (perf_counter() - solve_started) * 1000.
            # frames that are not tracking (or index 0) hold the previous pose
        if self.calibrated and self.predict_s > 0.0 and not solved_now:
            self._velocity = update_velocity_ema(
                self._velocity, None, None, 0. if dt is None else dt,
                tau_s=self.predict_tau_s, active=False)

        self._prev_t = t
        if self.calibrated:
            q = self.q.copy()
        else:
            q = self.q if self.q is None else self.q.copy()
        if self.timing is not None:
            self.timing.append({"gate_ms": gate_ms, "roll_ms": roll_ms, "calibrate_ms": calibrate_ms,
                                "filter_ms": filter_ms, "solve_ms": solve_ms,
                                "total_ms": (perf_counter() - started) * 1000.})
        return {
            "frame_id": frame.get("frame_id", index), "time_s": t,
            "status": obs["status"], "torso": obs["torso"], "wrist": obs["wrist"],
            "calibrated": self.calibrated, "q_rad": q,
            "target": None if target is None else target.copy(),
            "roll_deg": None if not np.isfinite(phi) else phi,
            "roll_delta_deg": delta,
            "roll_filtered_deg": float(self._roll_value) if self._roll_available else None,
            "velocity_rad_s": self._velocity.copy(),
            "solver_failed": solver_failed, "step_limited": step_limited,
        }


def run_session(session, *, engine=None, image_scale=None, frames=None, hints=None):
    """Feed one archived session through a fresh engine; returns (engine, results)."""
    session = Path(session)
    if frames is None:
        with (session / "pose_frames.jsonl").open(encoding="utf-8") as stream:
            frames = list(read_frames(stream))
    hints = frames if hints is None else hints
    if engine is None:
        engine = PostureEngine(image_scale=image_scale)
    results = [engine.step(frame, hint, frame["source_time_ms"] / 1000.)
               for frame, hint in zip(frames, hints, strict=True)]
    return engine, results
