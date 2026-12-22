"""Unit tests for RT-10 render-latency utilities (no display required)."""

from __future__ import annotations

from pathlib import Path
import sys
import time

import numpy as np
import pytest

PHASE9 = Path(__file__).resolve().parents[1]
SOFTWARE = PHASE9.parent
for _entry in (PHASE9 / "scripts", SOFTWARE, SOFTWARE / "Phase8_Workspace_Analysis/scripts"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import bench_render_latency as bench  # noqa: E402
import lightweight_preview as preview  # noqa: E402


def test_parse_window_lines_extracts_geometry_and_class():
    text = (
        '0x5800106 "/tmp/render_bench.rviz - RViz": ("rviz2" "rviz2")  640x546+28+98  +214+188\n'
        '0x5800014 "ArmEcho Lightweight Preview": ("tk" "Tk")  480x320+28+98  +164+194\n'
        '0x1 "noise": ()  1x1+0+0  +0+0\n')
    windows = bench.parse_window_lines(text)
    assert len(windows) == 3
    first = windows[0]
    assert first["title"].endswith("- RViz")
    assert first["class"] == '"rviz2" "rviz2"'
    assert (first["width"], first["height"], first["x"], first["y"]) == (640, 546, 214, 188)
    assert windows[1]["class"] == '"tk" "Tk"'
    assert windows[2]["title"] == "noise" and windows[2]["width"] == 1


def test_summarize_ms_and_capture_interval():
    assert bench.summarize_ms([]) == {"n": 0, "median": None, "p95": None, "max": None}
    summary = bench.summarize_ms([10., 20., 30., 40.])
    assert summary["n"] == 4
    assert summary["median"] == 25.
    assert summary["max"] == 40.
    frames = [(1.000, 0., None), (1.016, 0., None), (1.033, 0., None)]
    interval = bench.capture_interval_ms(frames)
    assert interval["median"] > 15. and interval["median"] < 17.5


def test_frame_capture_detection_helpers():
    capture = bench.FrameCapture((0, 0, 16, 16))
    capture.frames = [(1.00, -5.0, np.zeros((24, 32), dtype=np.uint8)),
                      (1.02, 4.0, np.zeros((24, 32), dtype=np.uint8))]
    assert capture.wait_flip(0, 1.01, True, timeout=0.05) == 1.02
    assert capture.wait_flip(0, 1.01, False, timeout=0.02) is None
    reference = np.zeros((24, 32), dtype=np.uint8)
    bright = np.full((24, 32), 120, dtype=np.uint8)
    capture.frames.append((1.05, 0.0, bright))
    assert capture.wait_change(0, 1.03, reference, 2.5, timeout=0.05) == 1.05
    assert capture.wait_change(0, 1.06, reference, 2.5, timeout=0.02) is None
    assert capture.count() == 3


def test_preview_message_parsing_and_stats():
    parsed = preview.parse_message({"q_deg": [10, 20, -200, 400, 5, 99]})
    assert parsed == [10.0, 20.0, -180.0, 180.0, 5.0]
    radians = preview.parse_message({"position": [0.0, 1.5707963267948966, -0.5235987755982988]})
    assert radians[1] == pytest.approx(90.0)
    assert radians[2] == pytest.approx(-30.0)
    assert len(radians) == 5
    assert preview.summarize([])["n"] == 0
    stats = preview.summarize([1., 2., 3., 4.])
    assert stats["median"] == 2.5 and stats["max"] == 4.0 and stats["n"] == 4


def test_benchmark_module_requires_no_display_on_import():
    # import-time helpers must stay display-free; FrameCapture only needs ffmpeg on start()
    capture = bench.FrameCapture((0, 0, 32, 24), fps=30)
    assert capture.width == 32 and capture.height == 24 and capture.frames == []
    deadline = time.monotonic() + 0.01
    assert capture.wait_flip(0, time.monotonic(), True, timeout=0.005) is None
    assert time.monotonic() < deadline + 0.5


if __name__ == "__main__":
    raise SystemExit(__import__("pytest").main([__file__, "-q"]))
