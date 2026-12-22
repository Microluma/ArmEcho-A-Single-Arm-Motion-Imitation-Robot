"""Tests for the Phase 9 pipeline benchmark helpers and timing hooks.

Run from software:
    /usr/bin/python3 -m pytest -q -rs Phase9_Arm_Retargeting/tests

The full-pipeline timing check needs ROS 2 (the Phase 8 kinematics modules
import rclpy) and is skipped when rclpy is unavailable, e.g. in the GitHub CI
runner without ROS.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PHASE9 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE9 / "scripts"))
sys.path.insert(0, str(PHASE9.parent))
sys.path.insert(0, str(PHASE9.parent / "Phase8_Workspace_Analysis/scripts"))

import benchmark_pipeline as bench  # noqa: E402
from human_arm import read_frames  # noqa: E402
from pose_gate import track_signals  # noqa: E402


def test_summarize_and_across_runs_statistics():
    stats = bench.summarize_ms([0.001, 0.002, 0.003, 0.004, 0.005])
    assert stats == {
        "n": 5,
        "median_ms": pytest.approx(3.),
        "p95_ms": pytest.approx(4.8),
        "p99_ms": pytest.approx(4.96),
        "min_ms": pytest.approx(1.),
        "max_ms": pytest.approx(5.),
        "mean_ms": pytest.approx(3.),
    }
    aggregate = bench.across_runs_ms([0.002, 0.001, 0.003])
    assert aggregate["n"] == 3
    assert aggregate["median_ms"] == pytest.approx(2.)
    assert aggregate["p95_ms"] == pytest.approx(2.9)
    assert bench.summarize_ms([]) == {"n": 0}


def test_track_signals_timing_hook_preserves_results():
    path = PHASE9 / "data/sample_video_pose.jsonl"
    if not path.is_file():
        pytest.skip("archived public recording not present")
    with path.open(encoding="utf-8") as stream:
        frames = list(read_frames(stream))
    times = np.array([frame["source_time_ms"] for frame in frames]) / 1000.
    base = track_signals(frames, frames, times, None)
    per_frame = []
    timed = track_signals(frames, frames, times, None, timing=per_frame)
    assert len(per_frame) == len(frames)
    assert all(value >= 0. for value in per_frame)
    assert list(timed["status"]) == list(base["status"])
    assert np.array_equal(timed["signal"], base["signal"], equal_nan=True)
    assert np.array_equal(timed["segments"], base["segments"], equal_nan=True)


def test_solve_timing_reproduces_archived_metrics():
    pytest.importorskip("rclpy")
    session = PHASE9 / "assets/local_validation_01_gate"
    if not (session / "pose_frames.jsonl").is_file() or not (session / "capture.json").is_file():
        pytest.skip("archived local validation session not present")
    from posture_follow_preview import solve
    timing = {}
    # The archived preview_summary.json is the 3 Hz low-pass baseline; RT-05 made
    # One-Euro the default, so reproduce the archive with the legacy filter.
    arrays, report = solve(session, audit=False, timing=timing, roll_filter="lowpass")
    assert report["j5"]["roll_filter"] == "lowpass"
    assert len(timing["gate_frames"]) == report["frames"]
    assert len(timing["solve_frames"]) == report["frames"]
    for name in ("read_parse", "gate_track", "setup", "targets_neutral", "calibration",
                 "roll_targets", "solve_loop", "evaluate", "densify", "metrics"):
        assert timing[name] > 0.
    check = bench.compare_with_archive(report, session / "preview_summary.json")
    assert check["available"] is True
    assert check["all_match"] is True
    assert check["fields"]["full_candidate_collisions"]["match"] == "not_measured"
    assert report["frames"] == 1229 and report["trusted_frames"] == 1124
    assert report["forearm_roll"]["tracked_frames"] == 883
    assert arrays["position_preview_rad"].shape == (1229, 5)

    # Exercise the gate scan's solver adapter against the same archived baseline.
    from scan_gate_sensitivity import (DEFAULTS, capture_scale, find_hints,
                                       posture_similarity, read_session)

    frames, times, _ = read_session(session)
    hints, _ = find_hints(session, frames)
    scale, _ = capture_scale(session)
    _, _, scan_report = posture_similarity(
        session, frames, hints, times, scale, DEFAULTS, DEFAULTS["neutral_frames"],
    )
    assert scan_report["j5"]["roll_filter"] == "lowpass"
    assert scan_report["similarity"] == report["similarity"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
