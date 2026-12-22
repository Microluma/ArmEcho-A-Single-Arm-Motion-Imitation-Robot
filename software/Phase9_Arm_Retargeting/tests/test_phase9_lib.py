"""Tests for the shared Phase 9 offline helpers (phase9_lib, RT-11)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PHASE9 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE9 / "scripts"))

from phase9_lib.archive import (image_scale_with_info, load_pose_frames,  # noqa: E402
                                resolve_image_scale)
from phase9_lib.limits import (geometric_limits_deg, joint_limits_rad,  # noqa: E402
                               simulation_limits_rad)
from phase9_lib.metrics import (error_stats_deg, step_window_deg, summarize_ms,  # noqa: E402
                                time_shift_lag_ms, wrap_deg)
from phase9_lib.safety import replay_safety  # noqa: E402


@pytest.mark.parametrize("reduction", ["mean", "median"])
def test_time_shift_lag_recovers_known_delay(reduction):
    times = np.arange(120) / 30.
    reference = np.stack([np.sin(2. * np.pi * 0.3 * times), np.cos(2. * np.pi * 0.2 * times)], axis=1)
    delay_s = 0.060
    command = np.column_stack([np.interp(times - delay_s, times, reference[:, j])
                               for j in range(2)])
    lag = time_shift_lag_ms(times, reference, command, max_lag_s=0.2,
                            reduction=reduction)
    assert lag == pytest.approx(delay_s * 1000., abs=5.)
    assert time_shift_lag_ms(times, reference, reference, reduction=reduction) == 0.


def test_signed_lag_detects_lead_and_mask():
    times = np.arange(150) / 30.
    reference = np.stack([np.sin(2. * np.pi * 0.2 * times)], axis=1)
    command = np.column_stack([np.interp(times + 0.030, times, reference[:, 0])])
    mask = np.ones(len(times), dtype=bool)
    mask[:20] = False
    assert time_shift_lag_ms(times, reference, command, mask=mask, max_lag_s=0.15,
                             signed=True) == pytest.approx(-30., abs=5.)


def test_summarize_ms_and_error_stats():
    stats = summarize_ms([1., 2., 3., 4., 5.])
    assert stats == {"n": 5, "median_ms": pytest.approx(3.),
                     "p95_ms": pytest.approx(4.8), "max_ms": pytest.approx(5.)}
    full = summarize_ms([1., 2., 3., 4., 5.], mean=True, minimum=True, p99=True)
    assert list(full) == ["n", "median_ms", "p95_ms", "p99_ms", "min_ms", "max_ms", "mean_ms"]
    assert summarize_ms([]) == {"n": 0}
    errors = error_stats_deg(np.array([0., 3., 4.]))
    assert errors["max_deg"] == 4.
    assert errors["rmse_deg"] == pytest.approx(np.sqrt(25. / 3.))
    assert wrap_deg([190., -190.])[0] == pytest.approx(-170.)


def test_step_window_limits_rate_and_holds_gaps():
    times = np.array([0., 0.1, 0.2, 0.3])
    signal = np.array([0., 90., 90., 90.])
    valid = np.array([True, True, False, True])
    q = step_window_deg(signal, times, valid, rate_limit_deg_s=400.)
    assert q[0] == 0.
    assert q[1] == pytest.approx(40.)
    assert q[2] == pytest.approx(40.)  # invalid frame holds
    assert q[3] == pytest.approx(80.)
    assert np.max(np.abs(np.diff(q))) <= 40. + 1e-9


def test_limits_helpers_match_config_profiles():
    simulation = simulation_limits_rad()
    geometric = np.deg2rad(geometric_limits_deg())
    assert simulation.shape == (5, 2) and geometric.shape == (5, 2)
    assert np.all(simulation[:, 0] < simulation[:, 1])
    assert np.allclose(joint_limits_rad("simulation"), simulation)
    assert np.allclose(joint_limits_rad("geometric"), geometric)
    with pytest.raises(ValueError):
        joint_limits_rad("unknown")


def test_archive_loaders_and_image_scale(tmp_path):
    session = PHASE9 / "data/sample_video_pose.jsonl"
    if not session.is_file():
        pytest.skip("sample recording not present")
    target = tmp_path / "pose_frames.jsonl"
    target.write_text(session.read_text())
    frames, times = load_pose_frames(tmp_path)
    assert len(frames) == len(times) and times[0] >= 0.
    assert frames[0]["schema"] == "phase9.human_pose.v1"
    scale, info = image_scale_with_info(tmp_path)
    assert scale is None and info["image_scale_source"] == "unavailable"
    (tmp_path / "capture.json").write_text('{"image_size": [640, 480]}')
    assert resolve_image_scale(tmp_path).tolist() == [640., 480.]
    info = image_scale_with_info(tmp_path)[1]
    assert info["image_scale_source"] == "capture.json"


def test_safety_replay_counts_violations():
    class StubChecker:
        def __init__(self):
            self.calls = 0

        def check(self, q, q_prev=None, dt=None):
            self.calls += 1
            return {"ok": q[0] <= 0.5, "limits_ok": q[0] <= 0.5, "step_ok": True,
                    "self_collision": False, "near_singular": False,
                    "workspace_support": True, "min_clearance_mm": 10. - q[0],
                    "condition": 2.}

    q = np.array([[0.], [1.], [0.]])
    times = np.array([0., 0.1, 0.2])
    result = replay_safety(StubChecker(), q, times, timing=True)
    assert result["checks"] == 3 and result["blocked"] == 1
    assert result["limit_violations"] == 1
    assert result["min_clearance_mm"] == pytest.approx(9.)
    assert len(result["timing_ms"]) == 3
    masked = replay_safety(StubChecker(), q, times, mask=[True, False, True])
    assert masked["checks"] == 2 and masked["blocked"] == 0
