"""End-to-end option tests for posture retargeting (offline solve/run and online engine).

Covers the P1/P2 remediation for ROG-15:
  * directed J5 zero alignment and elbow branch limits (test_arm_side_mapping);
  * offline solve() vs realtime PostureEngine parity for mirror/front_flip,
    elbow_branch, neutral_frames=1 and wrist_gate=False;
  * report fields (j5.reference_deg, roll-neutral sample warning, effective J4);
  * front_flip limit saturation and default-parameter regression on the archive;
  * realtime_node CLI wiring and validate_local_position option validation.

Run from software:
    source /opt/ros/jazzy/setup.bash
    /usr/bin/python3 -m pytest -q -rs Phase9_Arm_Retargeting/tests
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

# Offline posture solve imports MoveIt/ROS helpers; keep CI (no rclpy) green by
# skipping this module instead of failing on the missing ROS Python modules.
pytest.importorskip("rclpy", reason="posture end-to-end tests require ROS 2 rclpy")

PHASE9 = Path(__file__).resolve().parents[1]
SOFTWARE = PHASE9.parent
sys.path.insert(0, str(PHASE9 / "scripts"))
sys.path.insert(0, str(SOFTWARE))
sys.path.insert(0, str(SOFTWARE / "Phase8_Workspace_Analysis/scripts"))

from human_arm import read_frames  # noqa: E402
from posture_follow_preview import (ELBOW_BRANCH_EPSILON_DEG, GEOMETRIC_LIMITS_DEG,  # noqa: E402
                                    run, solve)
from realtime_engine import PostureEngine, run_session  # noqa: E402

SESSION = PHASE9 / "assets/local_validation_01_gate"
IMAGE_SCALE = np.array([1280., 720.], dtype=np.float32)
TRUNCATED_FRAMES = 150


def _archive_frames(count=None):
    path = SESSION / "pose_frames.jsonl"
    if not (path.is_file() and (SESSION / "capture.json").is_file()):
        pytest.skip("archived local validation session not present")
    with path.open(encoding="utf-8") as stream:
        frames = list(read_frames(stream))
    return frames if count is None else frames[:count]


def _truncated_session(tmp_path, count=TRUNCATED_FRAMES):
    """Small session directory with archive frames so option tests stay fast."""
    frames = _archive_frames(count)
    session = tmp_path / "session"
    session.mkdir()
    with (session / "pose_frames.jsonl").open("w", encoding="utf-8") as stream:
        for frame in frames:
            stream.write(json.dumps(frame) + "\n")
    capture = json.loads((SESSION / "capture.json").read_text())
    capture["frame_time_ms"] = [frame["source_time_ms"] for frame in frames]
    last_s = frames[-1]["source_time_ms"] / 1000. + 1.0
    capture["stages"] = [{"id": "all", "start_s": 0.0, "end_s": last_s}]
    capture["image_size"] = [1280, 720]
    (session / "capture.json").write_text(json.dumps(capture))
    return session, frames


OPTION_COMBOS = [
    ("mirror_front_flip_calibrated",
     dict(mirror=True, front_flip=True, elbow_branch="negative", calibrate_j5_zero=True)),
    ("neutral_frames_1",
     dict(mirror=True, front_flip=True, elbow_branch="negative", calibrate_j5_zero=True,
          neutral_frames=1)),
    ("side_left_mirror_no_wrist_gate",
     dict(side="left", mirror=True, wrist_gate=False)),
]


@pytest.mark.parametrize("name,kwargs", OPTION_COMBOS, ids=[item[0] for item in OPTION_COMBOS])
def test_offline_and_online_match_for_mapping_options(tmp_path, name, kwargs):
    session, frames = _truncated_session(tmp_path)
    arrays, report = solve(session, audit=False, **kwargs)
    engine = PostureEngine(image_scale=IMAGE_SCALE, **kwargs)
    engine, results = run_session(session, engine=engine, frames=frames, hints=frames)

    assert [result["status"] for result in results] == list(arrays["status"])
    first = next(i for i, result in enumerate(results) if result["calibrated"])
    q_online = np.stack([result["q_rad"] for result in results[first:]])
    assert np.allclose(q_online, arrays["position_preview_rad"][first:], atol=1e-8, rtol=0)

    # Shared calibration and report fields.
    assert report["j5"]["reference_deg"] == pytest.approx(report["calibration"]["j5_reference_deg"])
    assert engine.calibration["j5_reference_deg"] == pytest.approx(report["j5"]["reference_deg"])
    assert engine.calibration["roll_neutral_deg"] == pytest.approx(
        report["calibration"]["roll_neutral_deg"], abs=1e-9)
    assert report["calibration"]["roll_neutral_samples"] == engine.calibration["roll_neutral_samples"]
    assert report["calibration"]["roll_neutral_source"] == engine.calibration["roll_neutral_source"]
    assert report["calibration"]["roll_neutral_low_sample"] == engine.calibration["roll_neutral_low_sample"]
    assert report["calibration"]["roll_neutral_warning"] == engine.calibration["roll_neutral_warning"]
    if report["forearm_roll"] is not None:
        assert report["forearm_roll"]["neutral_deg"] == pytest.approx(engine.calibration["roll_neutral_deg"])
        assert report["forearm_roll"]["neutral_low_sample"] == engine.calibration["roll_neutral_low_sample"]

    # elbow_branch limits are effective in both paths and exclude the collinear pose.
    straight = report["elbow_straight_q4_deg"]
    low_j4, high_j4 = report["effective_j4_limits_deg"]
    assert (low_j4, high_j4) == pytest.approx(
        (np.rad2deg(engine.lower[3]), np.rad2deg(engine.upper[3])))
    if kwargs.get("elbow_branch") == "negative":
        assert high_j4 <= straight - ELBOW_BRANCH_EPSILON_DEG + 1e-9
        assert report["joint_limits_deg"][3][1] == pytest.approx(high_j4)
    if kwargs.get("neutral_frames") == 1:
        assert report["calibration"]["roll_neutral_low_sample"] is True
        assert report["calibration"]["roll_neutral_warning"]
        assert engine.calibration["roll_neutral_samples"] == 1


def test_run_writes_report_and_arrays_with_options(tmp_path):
    session, _ = _truncated_session(tmp_path)
    out = tmp_path / "out"
    report = run(session, out, audit=False, mirror=True, front_flip=True,
                 elbow_branch="negative", neutral_frames=1, calibrate_j5_zero=True,
                 wrist_gate=False)
    summary = json.loads((out / "preview_summary.json").read_text())
    assert summary["mapping"] == "posture_follow"
    assert summary["mirror"] is True and summary["front_flip"] is True
    assert summary["elbow_branch"] == "negative"
    assert summary["j5"]["reference_deg"] == pytest.approx(report["j5"]["reference_deg"])
    assert summary["j5"]["calibrate_j5_zero"] is True
    assert summary["calibration"]["roll_neutral_low_sample"] is True
    with np.load(out / "local_tcp_preview.npz") as archive:
        assert archive["position_preview_rad"].shape == (TRUNCATED_FRAMES, 5)


def test_front_flip_end_to_end_reports_limit_saturation():
    """front_flip is a valid 180-deg yaw, but the current archive saturates limits."""
    frames = _archive_frames()
    arrays, report = solve(SESSION, audit=False, front_flip=True)
    assert report["front_flip"] is True
    assert report["solver_failed_frames"] == []
    assert len(arrays["position_preview_rad"]) == len(frames) == 1229
    # Documented limitation: the flipped targets are mostly unreachable inside
    # the geometric limits, so J2 pins on its lower bound and similarity drops.
    j2_lower = GEOMETRIC_LIMITS_DEG[1, 0]
    assert report["joint_range_deg"][1][0] <= j2_lower + 0.02
    assert report["joint_range_deg"][3][1] >= GEOMETRIC_LIMITS_DEG[3, 1] - 0.1
    assert report["similarity"]["arm_shape"] < 0.92
    assert report["similarity"]["full"] < 0.94


def test_default_solve_parameters_regression():
    frames = _archive_frames()
    _, report = solve(SESSION, audit=False)
    assert report["frames"] == len(frames) == 1229
    assert report["trusted_frames"] == 1124
    assert report["mirror"] is False and report["front_flip"] is False
    assert report["elbow_branch"] == "any"
    assert report["joint_limits_deg"] == pytest.approx(GEOMETRIC_LIMITS_DEG, abs=1e-6)
    assert report["elbow_straight_q4_deg"] == pytest.approx(-28.214, abs=0.01)
    assert report["j5"]["reference_deg"] == 0.0
    assert report["calibration"]["direction_residual"] < 1e-6
    assert report["calibration"]["roll_neutral_low_sample"] is False
    assert report["similarity"]["arm_shape"] == pytest.approx(0.9999, abs=2e-4)
    assert report["similarity"]["full"] == pytest.approx(0.99564, abs=1e-3)
    assert report["j5"]["range_deg"] == pytest.approx([-33.19, 42.56], abs=0.1)
    assert report["forearm_roll"]["neutral_deg"] == pytest.approx(-93.077, abs=0.01)


def test_realtime_node_cli_passes_mapping_options(monkeypatch):
    import realtime_node
    path = SESSION / "pose_frames.jsonl"
    if not path.is_file():
        pytest.skip("archived local validation session not present")
    captured = {}

    def fake_run_node(stream, **kwargs):
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(realtime_node, "run_node", fake_run_node)
    monkeypatch.setattr(sys, "argv", [
        "realtime_node.py", "--no-ros", "--poses", str(path), "--side", "left",
        "--mirror", "--front-flip", "--elbow-branch", "negative", "--neutral-frames", "1",
        "--calibrate-j5-zero", "--no-wrist-gate"])
    realtime_node.main()
    engine_kwargs = captured["engine_kwargs"]
    assert engine_kwargs["side"] == "left"
    assert engine_kwargs["mirror"] is True
    assert engine_kwargs["front_flip"] is True
    assert engine_kwargs["elbow_branch"] == "negative"
    assert engine_kwargs["neutral_frames"] == 1
    assert engine_kwargs["calibrate_j5_zero"] is True
    assert engine_kwargs["wrist_gate"] is False
    assert captured["no_ros"] is True


def test_validate_local_position_rejects_posture_options_in_position_mode(tmp_path):
    if importlib.util.find_spec("rclpy") is None:
        pytest.skip("rclpy not available to import validate_local_position")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(SOFTWARE), str(SOFTWARE / "Phase8_Workspace_Analysis/scripts"),
         env.get("PYTHONPATH", "")])
    cmd = [sys.executable, str(PHASE9 / "scripts/validate_local_position.py"),
           str(tmp_path), "--mapping", "position", "--mirror", "--neutral-frames", "1",
           "--no-wrist-gate"]
    completed = subprocess.run(cmd, capture_output=True, text=True, timeout=60, env=env)
    assert completed.returncode == 2
    assert "posture-only" in completed.stderr
    for flag in ("--mirror", "--neutral-frames", "--no-wrist-gate"):
        assert flag in completed.stderr
