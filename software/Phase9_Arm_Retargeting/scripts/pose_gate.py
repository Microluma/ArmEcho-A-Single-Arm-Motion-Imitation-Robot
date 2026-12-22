"""Shared Phase 9 tracking gate: torso short-term cache + independent wrist check.

This is the default tracking layer for the video-driven position preview
(`analyze_validation_session.py` -> `validate_local_position.py` and
`solve_position_preview.py`). Parameters are the ones validated in the
local-recording A/B (`assets/local_validation_01/hip_recovery/report.md`):

* torso: when a hip landmark drops below the confidence threshold while both
  shoulders remain valid, reuse the last valid torso basis for at most
  0.30 s, and stop if the shoulder axis rotates more than 15 deg;
* wrist: judge the tracked wrist independently of the torso -- landmark
  confidence plus a 2D palm-region test built from the opposite wrist and the
  hand landmarks (image tolerance = 12 % of shoulder width); resuming needs two
  consecutive clean frames.

Without `image_xy` / hand landmarks in the input (e.g. the archived public
recording), the 2D wrist test degrades to the plain confidence check and only
the torso cache is active. With both switches off the result matches the
pre-gate `DiagnosticPreview` behaviour exactly.
"""

from __future__ import annotations

from time import perf_counter

import numpy as np

from human_arm import DiagnosticPreview, measure_arm, normed

CONFIDENCE = .60
NEUTRAL_FRAMES = 12
MAX_CACHE_S = .30
MAX_SHOULDER_DRIFT_DEG = 15.
MAX_PALM_DISTANCE = .12
CLEAN_FRAMES = 2


def reliable(landmarks, name, confidence=CONFIDENCE):
    point = landmarks.get(name)
    return point is not None and min(point["visibility"], point["presence"]) >= confidence


def camera_point(landmarks, name):
    return np.asarray(landmarks[name]["xyz_m"], dtype=float)


def shoulders(landmarks, confidence=CONFIDENCE):
    """Unit shoulder-line direction (left -> right), or None when unreliable."""
    names = ("left_shoulder", "right_shoulder")
    if not all(reliable(landmarks, name, confidence) for name in names):
        return None
    try:
        return normed(camera_point(landmarks, "right_shoulder") - camera_point(landmarks, "left_shoulder"), .05)
    except ValueError:
        return None


def wrist_landmark_names(side="right"):
    """Tracked wrist plus the opposite hand landmarks used for the overlap test."""
    other = "left" if side == "right" else "right"
    return (f"{side}_wrist", f"{other}_wrist", f"{other}_index", f"{other}_pinky", f"{other}_thumb")


def image_wrist_status(landmarks, scale, *, side="right", confidence=CONFIDENCE,
                       palm_margin=MAX_PALM_DISTANCE):
    """Confidence + 2D palm-overlap judgement for the tracked wrist."""
    tracked, *other = wrist_landmark_names(side)
    if not reliable(landmarks, tracked, confidence):
        return "wrist_low_confidence"
    available = [name for name in other if reliable(landmarks, name, confidence)]
    if (len(available) < 3 or scale is None or shoulders(landmarks, confidence) is None
            or any("image_xy" not in landmarks[name]
                   for name in (tracked, *available, "left_shoulder", "right_shoulder"))):
        return "visible"
    import cv2  # local import: the 2D test is optional, the rest needs no OpenCV

    def image_xy(name):
        return np.asarray(landmarks[name]["image_xy"], dtype=np.float32) * scale

    width = np.linalg.norm(image_xy("right_shoulder") - image_xy("left_shoulder"))
    if width < 1:
        return "visible"
    polygon = cv2.convexHull(np.stack([image_xy(name) for name in available]))
    if cv2.contourArea(polygon) < 1:
        return "visible"
    distance = cv2.pointPolygonTest(polygon, tuple(map(float, image_xy(tracked))), True)
    return "wrist_overlap" if distance >= -palm_margin * width else "visible"


def has_hand_hints(hints, side="right"):
    """True when the hint records carry 2D hand detail for the palm-overlap test."""
    other = "left" if side == "right" else "right"
    needed = (f"{other}_index", f"{other}_pinky", f"{other}_thumb")
    for hint in list(hints)[:50]:
        landmarks = hint["landmarks"]
        tracked = landmarks.get(f"{side}_wrist")
        if tracked is not None and "image_xy" in tracked and all(name in landmarks for name in needed):
            return True
    return False


class GateTracker:
    """Stateful single-frame form of the torso-cache + wrist-overlap gate.

    Feed frames in timestamp order with :meth:`update`; each result is the
    record ``track_signals`` would append for that frame.  Both paths share
    this implementation, so an online stream and the offline batch run stay
    numerically identical for the same frame sequence.
    """

    def __init__(self, *, side="right", confidence=CONFIDENCE, neutral_frames=NEUTRAL_FRAMES,
                 max_cache_s=MAX_CACHE_S, max_shoulder_rotation_deg=MAX_SHOULDER_DRIFT_DEG,
                 palm_margin=MAX_PALM_DISTANCE, clean_frames=CLEAN_FRAMES,
                 torso_cache=True, wrist_gate=True):
        self.side = side
        self.confidence = confidence
        self.neutral_frames = neutral_frames
        self.max_cache_s = max_cache_s
        self.max_shoulder_rotation_deg = max_shoulder_rotation_deg
        self.palm_margin = palm_margin
        self.clean_frames = clean_frames
        self.torso_cache = torso_cache
        self.wrist_gate = wrist_gate
        self.normal = DiagnosticPreview(neutral_frames)
        self.last_basis = None
        self.last_shoulder = None
        self.last_time = -np.inf
        self.clean_after_block = clean_frames
        self.tracked_wrist = f"{side}_wrist"

    def update(self, frame, hint, t, image_scale=None):
        side, confidence = self.side, self.confidence
        points = hint["landmarks"]
        wrist = frame["landmarks"].get(self.tracked_wrist)
        quality = min(wrist["presence"], wrist["visibility"]) if wrist else 0.
        arm = measure_arm(frame, side, confidence)
        current_shoulder = shoulders(points, confidence)
        torso = arm["status"]
        if (current_shoulder is not None and torso != "torso_degenerate"
                and all(reliable(points, name, confidence) for name in ("left_hip", "right_hip"))):
            shoulder_center = (camera_point(points, "left_shoulder") + camera_point(points, "right_shoulder")) / 2
            hip_center = (camera_point(points, "left_hip") + camera_point(points, "right_hip")) / 2
            up = shoulder_center - hip_center
            up = normed(up - (up @ current_shoulder) * current_shoulder, .05)
            self.last_basis = np.column_stack([current_shoulder, np.cross(up, current_shoulder), up])
            self.last_shoulder, self.last_time = current_shoulder, t
            torso = "torso_current"
        elif (self.torso_cache and self.normal.reference is not None and torso == "torso_low_confidence"
              and self.last_basis is not None and current_shoulder is not None
              and t - self.last_time <= self.max_cache_s
              and current_shoulder @ self.last_shoulder >= np.cos(np.deg2rad(self.max_shoulder_rotation_deg))):
            torso = "torso_cached"
            if all(reliable(points, name, confidence) for name in (f"{side}_elbow", f"{side}_wrist")):
                delta = camera_point(points, f"{side}_wrist") - camera_point(points, f"{side}_shoulder")
                arm = {"status": "visible", "shoulder_to_wrist_m": delta @ self.last_basis}
            else:
                arm = {"status": "arm_low_confidence"}

        wrist_status = (image_wrist_status(points, image_scale, side=side, confidence=confidence,
                                           palm_margin=self.palm_margin)
                        if self.wrist_gate else "visible")
        if wrist_status != "visible":
            self.clean_after_block = 0
        else:
            self.clean_after_block += 1
            if self.clean_after_block < self.clean_frames:
                wrist_status = "wrist_reacquiring"
        if self.normal.reference is not None and wrist_status != "visible":
            arm = {"status": wrist_status}

        segments = lengths = None
        if arm["status"] == "visible" and self.last_basis is not None:
            shoulder = camera_point(points, f"{side}_shoulder")
            elbow = camera_point(points, f"{side}_elbow")
            wrist_point = camera_point(points, f"{side}_wrist")
            upper, forearm = elbow - shoulder, wrist_point - elbow
            segments = np.stack([normed(upper @ self.last_basis), normed(forearm @ self.last_basis)])
            lengths = np.array([np.linalg.norm(upper), np.linalg.norm(forearm)])

        target = self.normal.update(arm)
        return {"signal": target["displacement_m"], "status": target["status"],
                "torso": torso, "wrist": wrist_status, "segments": segments,
                "lengths": lengths, "quality": quality}


def track_signals(frames, hints, t, image_scale=None, *, side="right", confidence=CONFIDENCE,
                  neutral_frames=NEUTRAL_FRAMES, max_cache_s=MAX_CACHE_S,
                  max_shoulder_rotation_deg=MAX_SHOULDER_DRIFT_DEG,
                  palm_margin=MAX_PALM_DISTANCE, clean_frames=CLEAN_FRAMES,
                  torso_cache=True, wrist_gate=True, timing=None):
    """Track the wrist displacement through the torso cache and wrist gate.

    ``frames`` are the original pose records, ``hints`` are records that may
    carry extra landmarks / ``image_xy`` (pass the same list for plain input).
    Returns a dict of per-frame arrays: signal (N,3, NaN when not tracking),
    status, torso, wrist, segments (N,2,3 direction of upper arm / forearm in
    the torso basis), lengths (N,2, metres) and quality (wrist confidence).
    When ``timing`` is a list, each frame's gate processing time in seconds is
    appended to it (measurement only; results are identical either way).
    """
    frames = list(frames)
    hints = list(hints)
    t = np.asarray(t, dtype=float).reshape(-1)
    if not (len(frames) == len(hints) == len(t)):
        raise ValueError("frames, hints and timestamps must have the same length")
    count = len(t)
    signal = np.full((count, 3), np.nan)
    segments = np.full((count, 2, 3), np.nan)
    lengths = np.full((count, 2), np.nan)
    quality = np.zeros(count)
    state, torso_state, wrist_state = [], [], []
    # The plain confidence path has no occlusion episode to recover from, so the
    # palm-overlap gate is only engaged when the hints actually carry hand detail.
    gate = GateTracker(side=side, confidence=confidence, neutral_frames=neutral_frames,
                       max_cache_s=max_cache_s, max_shoulder_rotation_deg=max_shoulder_rotation_deg,
                       palm_margin=palm_margin, clean_frames=clean_frames, torso_cache=torso_cache,
                       wrist_gate=bool(wrist_gate and has_hand_hints(hints, side)))
    timed = timing is not None
    for i, (frame, hint) in enumerate(zip(frames, hints, strict=True)):
        if timed:
            frame_start = perf_counter()
        obs = gate.update(frame, hint, t[i], image_scale)
        quality[i] = obs["quality"]
        if obs["signal"] is not None:
            signal[i] = obs["signal"]
        if obs["segments"] is not None:
            segments[i] = obs["segments"]
            lengths[i] = obs["lengths"]
        state.append(obs["status"])
        torso_state.append(obs["torso"])
        wrist_state.append(obs["wrist"])
        if timed:
            timing.append(perf_counter() - frame_start)

    return {
        "signal": signal,
        "status": np.asarray(state),
        "torso": np.asarray(torso_state),
        "wrist": np.asarray(wrist_state),
        "segments": segments,
        "lengths": lengths,
        "quality": quality,
    }


def new_signals(frames, hints, t, image_scale=None, **kwargs):
    """Backward-compatible 5-tuple view: signal, status, torso, wrist, segments."""
    tracked = track_signals(frames, hints, t, image_scale, **kwargs)
    return (tracked["signal"], tracked["status"], tracked["torso"], tracked["wrist"],
            tracked["segments"])
