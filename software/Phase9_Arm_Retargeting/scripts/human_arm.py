"""Human arm measurements in a right-handed, body-relative coordinate frame."""

import json

import numpy as np

SCHEMA = "phase9.human_pose.v1"
LANDMARKS = {
    "left_shoulder": 11, "right_shoulder": 12,
    "left_elbow": 13, "right_elbow": 14,
    "left_wrist": 15, "right_wrist": 16,
    "left_hip": 23, "right_hip": 24,
}
TORSO = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
ARMS = ("shoulder", "elbow", "wrist")
EDGES = (
    ("left_shoulder", "right_shoulder"), ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"), ("left_hip", "right_hip"),
    *((f"{side}_{first}", f"{side}_{second}") for side in ("left", "right")
      for first, second in zip(ARMS[:-1], ARMS[1:])),
)


def normed(vector, min_length=1e-6):
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length < min_length:
        raise ValueError("Degenerate segment")
    return vector / length


ROLL_MIN_FLEXION_DEG = 20.
ROLL_MIN_HAND_RATIO = .04


def reliable_points(frame, confidence):
    points = {}
    for name, point in frame["landmarks"].items():
        xyz = np.asarray(point["xyz_m"], dtype=float)
        if xyz.shape == (3,) and np.isfinite(xyz).all() and min(point["visibility"], point["presence"]) >= confidence:
            points[name] = xyz
    return points


def torso_body_points(points):
    """Body-frame coordinates (right, forward, up) relative to the shoulder centre."""
    shoulder_center = (points["left_shoulder"] + points["right_shoulder"]) / 2
    hip_center = (points["left_hip"] + points["right_hip"]) / 2
    right = normed(points["right_shoulder"] - points["left_shoulder"], .05)
    torso = shoulder_center - hip_center
    up = normed(torso - (torso @ right) * right, .05)
    forward = np.cross(up, right)
    basis = np.column_stack([right, forward, up])
    return {name: (xyz - shoulder_center) @ basis for name, xyz in points.items()}


def measure_forearm_roll(frame, side="right", confidence=.60, min_flexion_deg=ROLL_MIN_FLEXION_DEG,
                         min_hand_ratio=ROLL_MIN_HAND_RATIO):
    """Signed hand roll (deg) about the forearm axis, relative to the elbow bend plane.

    The zero reference is the elbow bend-plane normal (upper arm x forearm) and the
    measured vector is the hand's pinky -> index axis projected perpendicular to the
    forearm. Positive angles follow the right-hand rule about the forearm direction.
    The torso frame (right, forward, up) is right-handed, so values compare directly
    with the robot hand roll expressed in the display frame.
    """
    points = reliable_points(frame, confidence)
    if not frame["landmarks"]:
        return {"status": "no_pose"}
    if not all(name in points for name in TORSO):
        return {"status": "torso_low_confidence"}
    names = [f"{side}_{part}" for part in (*ARMS, "index", "pinky")]
    if not all(name in points for name in names):
        return {"status": "hand_low_confidence"}
    try:
        body = torso_body_points(points)
    except ValueError:
        return {"status": "torso_degenerate"}
    shoulder, elbow, wrist, index, pinky = [body[name] for name in names]
    try:
        upper = normed(elbow - shoulder, .04)
        forearm_length = np.linalg.norm(wrist - elbow)
        forearm = normed(wrist - elbow, .04)
        if np.linalg.norm(np.cross(upper, forearm)) < np.sin(np.deg2rad(min_flexion_deg)):
            return {"status": "arm_straight"}
        hand = index - pinky
        perpendicular = hand - (hand @ forearm) * forearm
        if np.linalg.norm(perpendicular) < min_hand_ratio * forearm_length:
            return {"status": "hand_degenerate"}
        perpendicular = normed(perpendicular)
        normal = normed(np.cross(upper, forearm))
    except ValueError:
        return {"status": "arm_degenerate"}
    roll = np.rad2deg(np.arctan2(np.cross(normal, perpendicular) @ forearm, normal @ perpendicular))
    return {"status": "visible", "roll_deg": float(roll)}


def pose_record(frame_id, time_ms, points, source, inference_ms=None):
    return {
        "schema": SCHEMA, "frame_id": frame_id, "source_time_ms": time_ms,
        "landmark_frame": "model_hip_origin" if source != "synthetic" else "synthetic_camera",
        "source": source, "landmarks": points, "inference_ms": inference_ms,
    }


def read_frames(stream):
    last_id = last_time = -1
    for index, raw in enumerate(stream, 1):
        frame = json.loads(raw)
        if frame.get("schema") != SCHEMA:
            raise ValueError(f"Unsupported frame schema on line {index}")
        number, timestamp = frame["frame_id"], frame["source_time_ms"]
        if (not isinstance(number, int) or not isinstance(timestamp, int) or
                number < 0 or timestamp < 0):
            raise ValueError(f"Invalid frame ID or timestamp on line {index}")
        if number <= last_id or timestamp <= last_time:
            raise ValueError(f"Out-of-order frame on line {index}")
        last_id, last_time = number, timestamp
        yield frame


def measure_arm(frame, side, confidence):
    points = {}
    for name, point in frame["landmarks"].items():
        xyz = np.asarray(point["xyz_m"], dtype=float)
        if xyz.shape == (3,) and np.isfinite(xyz).all() and min(point["visibility"], point["presence"]) >= confidence:
            points[name] = xyz
    if not frame["landmarks"]:
        return {"status": "no_pose"}
    if not all(name in points for name in TORSO):
        return {"status": "torso_low_confidence"}

    shoulder_center = (points["left_shoulder"] + points["right_shoulder"]) / 2
    hip_center = (points["left_hip"] + points["right_hip"]) / 2
    try:
        right = normed(points["right_shoulder"] - points["left_shoulder"], .05)
        torso = shoulder_center - hip_center
        up = normed(torso - (torso @ right) * right, .05)
        forward = np.cross(up, right)
        basis = np.column_stack([right, forward, up])
    except ValueError:
        return {"status": "torso_degenerate"}

    body_points = {name: (xyz - shoulder_center) @ basis for name, xyz in points.items()}
    result = {"status": "arm_low_confidence", "points_body_m": body_points}
    names = [f"{side}_{part}" for part in ARMS]
    if not all(name in points for name in names):
        return result

    shoulder, elbow, wrist = [body_points[name] for name in names]
    try:
        upper = normed(elbow - shoulder, .04)
        forearm = normed(wrist - elbow, .04)
    except ValueError:
        result["status"] = "arm_degenerate"
        return result
    flexion = np.rad2deg(np.arctan2(np.linalg.norm(np.cross(upper, forearm)), upper @ forearm))
    result.update(status="visible", shoulder_to_wrist_m=wrist - shoulder,
                  elbow_flexion_deg=float(flexion), forearm_body=forearm)
    return result


class DiagnosticPreview:
    """Reference-relative point in a standalone visualization frame."""

    def __init__(self, neutral_frames):
        self.neutral_frames = neutral_frames
        self.reference = None
        self.samples = []

    def update(self, measurement):
        if measurement["status"] != "visible":
            if self.reference is None:
                self.samples.clear()
            return {"status": measurement["status"], "displacement_m": None}
        wrist = measurement["shoulder_to_wrist_m"]
        if self.reference is None:
            self.samples.append(wrist)
            if len(self.samples) < self.neutral_frames:
                return {"status": "calibrating", "displacement_m": None}
            self.reference = np.median(self.samples, axis=0)
            self.samples.clear()
        return {"status": "tracking", "displacement_m": wrist - self.reference}
