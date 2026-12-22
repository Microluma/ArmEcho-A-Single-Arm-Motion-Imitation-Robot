"""Regression tests for the Phase 9 default tracking gate (pose_gate.py).

Run from software:
    /usr/bin/python3 -m pytest -q -rs Phase9_Arm_Retargeting/tests

These tests cover the torso cache / wrist-overlap gate with synthetic frames and
check that the default path reproduces the archived A/B evidence bit for bit.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

PHASE9 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE9 / "scripts"))

from human_arm import DiagnosticPreview, measure_arm, read_frames  # noqa: E402
from pose_gate import track_signals  # noqa: E402

SHOULDER_CENTER = np.array([0., -0.5, 0.])
SCALE = np.array([1000., 1000.], dtype=np.float32)


def _point(xyz, visibility=0.99, image=None):
    point = {"xyz_m": [float(v) for v in xyz], "visibility": visibility, "presence": visibility}
    if image is not None:
        point["image_xy"] = [float(image[0]), float(image[1])]
    return point


def _landmarks(*, hips=True, shoulder_rot_deg=0., wrist_delta=(0., 0., 0.), image=None):
    angle = np.deg2rad(shoulder_rot_deg)
    right = np.array([np.cos(angle), 0., np.sin(angle)])
    left_shoulder = SHOULDER_CENTER - 0.18 * right
    right_shoulder = SHOULDER_CENTER + 0.18 * right
    elbow = right_shoulder + 0.29 * np.array([0.15, 0.85, -0.20])
    wrist = elbow + 0.26 * np.array([0.10, 0.80, 0.30]) + np.asarray(wrist_delta, dtype=float)
    low = 0.99 if hips else 0.20
    points = {
        "left_shoulder": _point(left_shoulder, image=None if image is None else image["left_shoulder"]),
        "right_shoulder": _point(right_shoulder, image=None if image is None else image["right_shoulder"]),
        "left_elbow": _point(left_shoulder + 0.28 * np.array([-0.2, 0.9, 0.1])),
        "right_elbow": _point(elbow),
        "left_wrist": _point(left_shoulder + 0.50 * np.array([-0.1, 0.9, 0.2]),
                             image=None if image is None else image.get("left_wrist")),
        "right_wrist": _point(wrist, image=None if image is None else image["right_wrist"]),
        "left_hip": _point((-0.10, 0., 0.), low),
        "right_hip": _point((0.10, 0., 0.), low),
    }
    if image is not None:
        for name in ("left_index", "left_pinky", "left_thumb"):
            points[name] = _point(np.array([-0.2, -0.2, 0.2]), 0.90, image=image[name])
    return points


def _frame(index, points):
    return {"frame_id": index, "source_time_ms": index * 100, "landmarks": points}


def test_torso_cache_survives_short_hip_dropout_and_expires():
    times = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7]
    hips = [True, True, True, True, False, False, False]
    frames = [_frame(i, _landmarks(hips=ok, wrist_delta=(0.01 * i, 0., 0.)))
              for i, ok in enumerate(hips)]
    tracked = track_signals(frames, frames, np.array(times), None, neutral_frames=2)
    assert tracked["status"][3] == "tracking"
    assert tracked["torso"][4] == "torso_cached" and tracked["status"][4] == "tracking"
    assert tracked["torso"][5] == "torso_cached" and tracked["status"][5] == "tracking"
    assert np.isfinite(tracked["signal"][4:6]).all()
    assert tracked["torso"][6] == "torso_low_confidence"
    assert tracked["status"][6] == "torso_low_confidence"
    assert not np.isfinite(tracked["signal"][6]).any()


def test_torso_cache_stops_when_shoulder_rotates():
    times = [0.0, 0.1, 0.2]
    frames = [_frame(0, _landmarks()), _frame(1, _landmarks()),
              _frame(2, _landmarks(hips=False, shoulder_rot_deg=25.))]
    tracked = track_signals(frames, frames, np.array(times), None, neutral_frames=2)
    assert tracked["status"][1] == "tracking"
    assert tracked["torso"][2] == "torso_low_confidence"
    assert tracked["status"][2] == "torso_low_confidence"


def test_wrist_overlap_gate_and_two_frame_recovery():
    pytest.importorskip("cv2")
    clean_image = {
        "left_shoulder": (0.35, 0.50), "right_shoulder": (0.65, 0.50),
        "left_wrist": (0.50, 0.62), "left_index": (0.44, 0.64),
        "left_pinky": (0.56, 0.64), "left_thumb": (0.50, 0.56),
        "right_wrist": (0.85, 0.30),
    }
    overlap_image = dict(clean_image, right_wrist=(0.505, 0.60))
    frames = [
        _frame(0, _landmarks(image=clean_image)),
        _frame(1, _landmarks(image=clean_image)),
        _frame(2, _landmarks(image=overlap_image)),
        _frame(3, _landmarks(image=clean_image)),
        _frame(4, _landmarks(image=clean_image)),
    ]
    times = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
    tracked = track_signals(frames, frames, times, SCALE, neutral_frames=2)
    assert tracked["status"][1] == "tracking"
    assert tracked["wrist"][2] == "wrist_overlap" and tracked["status"][2] == "wrist_overlap"
    assert tracked["wrist"][3] == "wrist_reacquiring"
    assert tracked["status"][3] == "wrist_reacquiring"
    assert tracked["status"][4] == "tracking"
    # without hand hints the 2D gate is disabled and only the confidence path runs
    plain = [{k: v for k, v in frame["landmarks"].items()
              if k in ("left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
                       "left_wrist", "right_wrist", "left_hip", "right_hip")}
             for frame in frames]
    plain_frames = [_frame(i, points) for i, points in enumerate(plain)]
    off = track_signals(plain_frames, plain_frames, times, SCALE, neutral_frames=2)
    assert set(off["wrist"]) == {"visible"}
    assert "wrist_overlap" not in set(off["status"])


def test_public_recording_matches_pre_gate_path():
    path = PHASE9 / "data/sample_video_pose.jsonl"
    if not path.is_file():
        pytest.skip("archived public recording not present")
    with path.open(encoding="utf-8") as stream:
        frames = list(read_frames(stream))
    stamps = np.array([f["source_time_ms"] for f in frames]) / 1000
    tracked = track_signals(frames, frames, stamps, None)
    preview = DiagnosticPreview(12)
    status, signal = [], np.full((len(frames), 3), np.nan)
    for i, frame in enumerate(frames):
        observation = preview.update(measure_arm(frame, "right", .60))
        status.append(observation["status"])
        if observation["displacement_m"] is not None:
            signal[i] = observation["displacement_m"]
    assert list(tracked["status"]) == status
    assert np.allclose(tracked["signal"], signal, equal_nan=True)


def test_gated_local_session_matches_archived_result():
    session = PHASE9 / "assets/local_validation_01"
    hints_path = session / "hip_recovery/pose_hints.jsonl"
    csv_path = session / "hip_recovery/wrist_xyz.csv"
    if not (hints_path.is_file() and csv_path.is_file()):
        pytest.skip("archived local validation session not present")
    with (session / "pose_frames.jsonl").open(encoding="utf-8") as stream:
        frames = list(read_frames(stream))
    with hints_path.open(encoding="utf-8") as stream:
        hints = list(read_frames(stream))
    times = np.array([f["source_time_ms"] for f in frames]) / 1000
    tracked = track_signals(frames, hints, times, np.array([1280., 720.], dtype=np.float32))
    with csv_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(frames)
    assert [r["status"] for r in rows] == list(tracked["status"])
    assert [r["torso_source"] for r in rows] == list(tracked["torso"])
    assert [r["wrist_gate"] for r in rows] == list(tracked["wrist"])
    archived = np.array([[float(r[k]) if r[k] else np.nan for k in ("right_m", "forward_m", "up_m")]
                         for r in rows])
    assert np.allclose(archived, tracked["signal"], equal_nan=True, atol=1e-12, rtol=0)


def test_image_scale_uses_archive_and_rejects_missing_hand_hints(tmp_path):
    pytest.importorskip("cv2")
    from analyze_validation_session import image_scale

    gate = PHASE9 / "assets/local_validation_01_gate"
    assert image_scale(gate).tolist() == [1280., 720.]

    clean_image = {
        "left_shoulder": (0.35, 0.50), "right_shoulder": (0.65, 0.50),
        "left_wrist": (0.50, 0.62), "left_index": (0.44, 0.64),
        "left_pinky": (0.56, 0.64), "left_thumb": (0.50, 0.56),
        "right_wrist": (0.85, 0.30),
    }
    hints = [_frame(0, _landmarks(image=clean_image))]
    manifest = tmp_path / "capture.json"
    manifest.write_text(json.dumps({"image_size": [640, 480]}))
    assert image_scale(tmp_path, hints).tolist() == [640., 480.]
    manifest.write_text(json.dumps({}))
    # No hand hints: the 2D gate is inactive anyway, so no scale is required.
    assert image_scale(tmp_path, hints=[_frame(0, _landmarks())]) is None
    with pytest.raises(RuntimeError, match="image_size"):
        image_scale(tmp_path, hints)
