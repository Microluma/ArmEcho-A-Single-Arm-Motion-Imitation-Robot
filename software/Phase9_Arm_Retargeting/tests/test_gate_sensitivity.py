"""Tests for the offline gate sensitivity scanner (scan_gate_sensitivity.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PHASE9 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE9 / "scripts"))

from analyze_validation_session import find_hints, read_session  # noqa: E402
from pose_gate import track_signals  # noqa: E402
from scan_gate_sensitivity import (DEFAULTS, archived_counts, capture_scale,  # noqa: E402
                                   gate_metrics, segment_continuity)


def test_segment_continuity_counts_angular_jumps():
    segments = np.zeros((4, 2, 3))
    segments[:, :, 0] = 1.0
    # frame 1: +15 deg on upper arm; frame 2: +25 deg on forearm; frame 3: same as 2
    angle = np.deg2rad(15.)
    segments[1, 0] = [np.cos(angle), np.sin(angle), 0.]
    segments[2] = segments[1]
    angle2 = np.deg2rad(25.)
    segments[2, 1] = [np.cos(angle2), np.sin(angle2), 0.]
    segments[3] = segments[2]
    status = np.array(["tracking"] * 4)
    t = np.array([0.0, 0.033, 0.066, 0.100])
    result = segment_continuity(segments, status, t)
    assert result["pairs"] == 3
    assert result["jumps_gt10"] == 2
    assert result["jumps_gt20"] == 1
    assert result["jumps_gt30"] == 0
    assert result["max_step_deg"] == pytest.approx(25.0, abs=1e-6)

    # non-tracking frames are not bridged
    gap = segment_continuity(segments, np.array(["tracking", "tracking", "calibrating", "tracking"]), t)
    assert gap["pairs"] == 1


def test_baseline_metrics_match_archived_session():
    pytest.importorskip("cv2")
    session = PHASE9 / "assets/local_validation_01_gate"
    if not (session / "pose_frames.jsonl").is_file():
        pytest.skip("archived local validation session not present")
    frames, t, stages = read_session(session)
    hints, _source = find_hints(session, frames)
    scale, _info = capture_scale(session)
    tracked = track_signals(frames, hints, t, scale, **DEFAULTS)
    row = gate_metrics(tracked, t, stages)
    archived = archived_counts(session)
    assert archived is not None
    for key, value in archived.items():
        assert row[key] == value, key
