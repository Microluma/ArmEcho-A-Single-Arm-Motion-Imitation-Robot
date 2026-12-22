"""Tests for the Phase 9 online capture/retargeting path (RT-03).

Run from software:
    /usr/bin/python3 -m pytest -q -rs Phase9_Arm_Retargeting/tests

No MediaPipe, camera or ROS is required: the node is exercised with archived
pose JSONL through its stdin interface and `--no-ros`.
"""

from __future__ import annotations

import io
from pathlib import Path
import subprocess
import sys

import pytest

PHASE9 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE9 / "scripts"))
sys.path.insert(0, str(PHASE9.parent))
sys.path.insert(0, str(PHASE9.parent / "Phase8_Workspace_Analysis/scripts"))

from latest_mailbox import LatestMailbox  # noqa: E402
from realtime_node import run_node  # noqa: E402

SESSION = PHASE9 / "assets/local_validation_01_gate"
ARCHIVED_IMAGE_SCALE = (1280., 720.)


def test_latest_mailbox_keeps_only_newest_and_counts_drops():
    mailbox = LatestMailbox()
    assert mailbox.put(1) and mailbox.put(2) and mailbox.put(3)
    assert mailbox.captured == 3
    assert mailbox.replaced == 2
    assert len(mailbox) == 1
    assert mailbox.take() == 3
    assert mailbox.take(timeout=0.01) is None
    assert not mailbox.drained()
    mailbox.close()
    assert mailbox.drained()
    assert mailbox.put(4) is False


def test_latest_mailbox_take_blocks_until_put():
    from threading import Thread
    from time import sleep
    mailbox = LatestMailbox()
    result = []

    def take():
        result.append(mailbox.take(timeout=1.0))

    thread = Thread(target=take)
    thread.start()
    sleep(0.05)
    mailbox.put("frame")
    thread.join(timeout=2.0)
    assert result == ["frame"]


def _archived_lines(count):
    path = SESSION / "pose_frames.jsonl"
    if not path.is_file():
        pytest.skip("archived local validation session not present")
    with path.open(encoding="utf-8") as stream:
        lines = []
        for line in stream:
            lines.append(line)
            if len(lines) == count:
                break
    return lines


def test_node_paced_stream_calibrates_and_bounds_queue():
    lines = _archived_lines(300)
    summary = run_node(io.StringIO("".join(lines)), no_ros=True, speed=5.0,
                       image_scale=ARCHIVED_IMAGE_SCALE)
    assert summary["frames_read"] == 300
    assert summary["malformed_lines"] == 0
    assert summary["processed"] >= 12
    assert summary["processed"] + summary["dropped_by_queue"] == 300
    assert summary["dropped_by_queue"] > 0  # the 1.3 s calibration stalls the loop
    assert summary["calibrated"] is True
    assert summary["status_counts"].get("tracking", 0) > 0
    assert summary["solver_failed_frames"] == []
    assert summary["roll_filter"] == {"mode": "fixed", "cutoff_hz": 3.0}
    assert summary["latency_ms"]["queue_wait"]["n"] == summary["processed"]
    assert summary["latency_ms"]["engine_total"]["n"] == summary["processed"]
    # archived pose frames carry no capture_monotonic_ns
    assert summary["latency_ms"]["end_to_end_from_capture"] == {"n": 0}
    assert summary["ros"] == {"enabled": False, "namespace": "/phase9/realtime"}
    assert summary["safety"]["enabled"] is True
    assert summary["safety"]["checks"] >= summary["status_counts"].get("tracking", 0) > 0
    assert summary["safety"]["blocked_frames"] == 0
    assert summary["safety"]["violations"] == {"joint_limits": 0, "step_window": 0, "self_collision": 0}
    assert summary["safety"]["min_clearance_mm"] > 50.0


def test_node_accepts_one_euro_roll_filter_switch():
    lines = _archived_lines(300)
    summary = run_node(io.StringIO("".join(lines)), no_ros=True, speed=5.0,
                       image_scale=ARCHIVED_IMAGE_SCALE, safety=False,
                       engine_kwargs={"roll_filter": "one_euro"})
    assert summary["calibrated"] is True
    assert summary["status_counts"].get("tracking", 0) > 0
    assert summary["roll_filter"]["mode"] == "one_euro"
    assert summary["roll_filter"]["min_cutoff_hz"] == 1.5
    assert summary["roll_filter"]["beta"] == 0.15
    assert summary["roll_filter"]["max_cutoff_hz"] == 12.0
    assert summary["solver_failed_frames"] == []


def test_node_unpaced_burst_drops_stale_frames():
    lines = _archived_lines(100)
    summary = run_node(io.StringIO("".join(lines)), no_ros=True,
                       image_scale=ARCHIVED_IMAGE_SCALE, safety=False)
    assert summary["frames_read"] == 100
    assert summary["dropped_by_queue"] > 0
    assert 1 <= summary["processed"] < 100
    assert summary["processed"] + summary["dropped_by_queue"] == 100
    assert summary["latency_ms"]["queue_wait"]["n"] == summary["processed"]
    assert summary["safety"]["enabled"] is False
    assert summary["safety"]["checks"] == 0


def test_vision_stream_rejects_missing_video_without_mediapipe():
    result = subprocess.run(
        [sys.executable, str(PHASE9 / "scripts/vision_stream.py"),
         "--video", str(PHASE9 / "does_not_exist.mp4")],
        capture_output=True, text=True, timeout=60)
    assert result.returncode == 2
    assert "Video file unavailable" in result.stderr


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
