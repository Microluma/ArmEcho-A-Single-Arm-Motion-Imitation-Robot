"""Tests for the Phase 9 realtime paced replay bench (RT-02).

Run from software:
    /usr/bin/python3 -m pytest -q -rs Phase9_Arm_Retargeting/tests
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

from realtime_bench import (estimate_tracking_lag, run_bench, summarize_ms)  # noqa: E402

SESSION = PHASE9 / "assets/local_validation_01_gate"
ARCHIVED_IMAGE_SCALE = np.array([1280., 720.], dtype=np.float32)


def test_summarize_ms_empty_and_percentiles():
    assert summarize_ms([]) == {"n": 0}
    stats = summarize_ms([1., 2., 3., 4., 5.])
    assert stats["n"] == 5
    assert stats["median_ms"] == pytest.approx(3.)
    assert stats["p95_ms"] == pytest.approx(4.8)
    assert stats["max_ms"] == pytest.approx(5.)


def test_estimate_tracking_lag_recovers_known_shift():
    frames, fps = 120, 30.
    t = np.arange(frames) / fps
    phase = 0.5 * np.sin(2. * np.pi * 0.2 * t)
    unit = lambda angle: np.stack([np.cos(angle), np.sin(angle), np.zeros_like(angle)], axis=-1)
    directions = np.stack([unit(phase), unit(phase + 0.8)], axis=1)  # (N, 2, 3)
    times = t.copy()
    delayed = np.roll(directions, 3, axis=0)  # robot trails by 3 frames = 100 ms
    delayed[:3] = directions[:3]  # avoid wrap-around artefacts at the start
    result = estimate_tracking_lag(delayed, directions, times)
    assert result["best_lag_ms"] == pytest.approx(100., abs=1e-9)
    assert result["error_at_zero_deg"] > result["error_at_best_deg"]

    aligned = estimate_tracking_lag(directions, directions, times)
    assert aligned["best_lag_ms"] == pytest.approx(0., abs=1e-9)
    assert aligned["error_at_best_deg"] == pytest.approx(0., abs=1e-9)


def test_bench_paced_replay_reports_stages_and_archive_parity():
    if not (SESSION / "pose_frames.jsonl").is_file():
        pytest.skip("archived local validation session not present")
    summary = run_bench(SESSION, image_scale=ARCHIVED_IMAGE_SCALE, speed=50.,
                        max_frames=240, archive=False)
    from human_arm import read_frames
    with (SESSION / "pose_frames.jsonl").open(encoding="utf-8") as stream:
        frames = []
        for frame in read_frames(stream):
            frames.append(frame)
            if len(frames) == 240:
                break
    span = (frames[-1]["source_time_ms"] - frames[0]["source_time_ms"]) / 1000. / 50.
    assert summary["frames"] == 240
    assert summary["processed"] == 240 and summary["dropped"] == 0
    assert summary["pacing"]["scheduled_span_s"] == pytest.approx(span, rel=1e-9)
    assert summary["pacing"]["achieved_hz"] > 20.
    assert summary["stages_ms"]["total"]["n"] == 240
    assert summary["stages_ms"]["gate"]["median_ms"] > 0.
    assert summary["stages_ms"]["solve"]["n"] > 0
    assert summary["engine"]["calibrated"] is True
    assert summary["budget"]["meets_target_rate"] is True
    assert summary["archive_parity"] == {"available": False}
    assert summary["tracking_lag"]["pairs"] > 0


def test_bench_drop_injection_is_deterministic():
    if not (SESSION / "pose_frames.jsonl").is_file():
        pytest.skip("archived local validation session not present")
    first = run_bench(SESSION, image_scale=ARCHIVED_IMAGE_SCALE, speed=50.,
                      max_frames=80, drop_rate=0.4, seed=7, archive=False)
    second = run_bench(SESSION, image_scale=ARCHIVED_IMAGE_SCALE, speed=50.,
                       max_frames=80, drop_rate=0.4, seed=7, archive=False)
    assert first["dropped"] == second["dropped"] > 0
    assert first["processed"] + first["dropped"] == 80
    assert first["processed"] == second["processed"]
    assert first["stages_ms"]["total"]["n"] == first["processed"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
