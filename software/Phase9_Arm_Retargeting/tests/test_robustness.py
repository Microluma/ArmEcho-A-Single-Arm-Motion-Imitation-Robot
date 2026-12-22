"""Regression tests for the RT-09 robustness baseline and evaluator."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

PHASE9 = Path(__file__).resolve().parents[1]
SOFTWARE = PHASE9.parent
for _entry in (PHASE9 / "scripts", SOFTWARE, SOFTWARE / "Phase8_Workspace_Analysis/scripts"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

from evaluate_robustness import continuity_metrics, evaluate  # noqa: E402

ROOT = PHASE9 / "data/robustness"


def test_continuity_metrics_counts_recovery_gaps():
    times = np.arange(9) / 30.
    statuses = np.array(["tracking", "tracking", "wrist_low_confidence", "wrist_low_confidence",
                         "tracking", "tracking", "tracking", "no_pose", "tracking"])
    metrics = continuity_metrics(times, statuses, np.ones(9, dtype=bool))
    assert metrics["frames"] == 9
    assert metrics["tracking_frames"] == 6
    assert metrics["tracking_fraction"] == pytest.approx(6 / 9)
    assert metrics["tracking_segments"] == 3
    assert metrics["first_tracking_time_s"] == 0.0
    assert metrics["recovery_count"] == 2
    assert metrics["recovery_s"]["median"] == pytest.approx((3 / 30. + 2 / 30.) / 2)
    assert metrics["longest_gap_s"] == pytest.approx(3 / 30.)
    assert metrics["status_counts"] == {"tracking": 6, "wrist_low_confidence": 2, "no_pose": 1}


def test_continuity_ignores_pre_calibration_and_tail_dropout():
    times = np.arange(6) / 30.
    statuses = np.array(["calibrating", "calibrating", "tracking", "tracking", "no_pose", "no_pose"])
    calibrated = np.array([False, False, True, True, True, True])
    metrics = continuity_metrics(times, statuses, calibrated)
    assert metrics["tracking_frames"] == 2
    assert metrics["first_tracking_time_s"] == pytest.approx(2 / 30.)
    assert metrics["recovery_count"] == 0          # tail dropout is not a recovery gap
    assert metrics["longest_gap_s"] == 0.0
    assert metrics["tracking_segments"] == 1


def test_committed_materials_are_landmarks_only():
    sessions = sorted(p for p in ROOT.iterdir() if p.is_dir())
    assert [p.name for p in sessions] == ["alt_clip", "camera_move", "dark", "fast_2x",
                                          "long_occlusion", "normal_fencing", "turn_foreshortened"]
    for session in sessions:
        names = {path.name for path in session.iterdir()}
        assert names == {"meta.json", "pose_frames.jsonl"}
        assert not any(path.suffix.lower() in {".mp4", ".avi", ".mov", ".png", ".jpg"}
                       for path in session.iterdir())
        meta = json.loads((session / "meta.json").read_text(encoding="utf-8"))
        assert meta["frames"] == 112
        assert meta["image_size"] == [848, 478]
        first = json.loads((session / "pose_frames.jsonl").open(encoding="utf-8").readline())
        assert set(first) <= {"schema", "frame_id", "source_time_ms", "landmarks", "inference_ms"}


@pytest.mark.skipif(not (ROOT / "summary.json").is_file(), reason="robustness baseline missing")
def test_evaluator_reproduces_archived_baseline():
    summary = evaluate(ROOT)
    sessions = summary["sessions"]
    baseline = json.loads((ROOT / "summary.json").read_text(encoding="utf-8"))["sessions"]
    assert set(sessions) == set(baseline)
    for name, block in sessions.items():
        assert block["continuity"]["tracking_fraction"] == pytest.approx(
            baseline[name]["continuity"]["tracking_fraction"], abs=0.02)
        assert block["continuity"]["recovery_count"] == baseline[name]["continuity"]["recovery_count"]
        assert block["solver_failed_frames"] == 0
        if baseline[name]["similarity"] is not None:
            assert block["similarity"] is not None
            assert block["similarity"]["full"] == pytest.approx(
                baseline[name]["similarity"]["full"], abs=0.01)
        assert block["latency_ms"]["combined_estimate"]["median_ms"] < 50.
    normal = sessions["normal_fencing"]
    assert normal["continuity"]["tracking_fraction"] >= 0.85
    assert normal["similarity"]["full"] >= 0.97
    for name in ("fast_2x", "camera_move", "alt_clip"):
        assert sessions[name]["continuity"]["tracking_fraction"] >= 0.85
        assert sessions[name]["similarity"]["full"] >= 0.97
    occlusion = sessions["long_occlusion"]
    assert occlusion["continuity"]["recovery_count"] >= 1
    assert occlusion["continuity"]["longest_gap_s"] >= 0.8
    assert occlusion["similarity"]["full"] >= 0.90
    turn = sessions["turn_foreshortened"]
    assert turn["continuity"]["tracking_fraction"] >= 0.60
    assert turn["similarity"]["full"] >= 0.90
    assert sessions["dark"]["continuity"]["tracking_fraction"] <= 0.50


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
