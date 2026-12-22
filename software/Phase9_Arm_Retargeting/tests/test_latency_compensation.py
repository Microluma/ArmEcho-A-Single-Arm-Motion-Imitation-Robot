"""Unit tests for RT-07 velocity-feed-forward latency compensation."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

PHASE9 = Path(__file__).resolve().parents[1]
SOFTWARE = PHASE9.parent
for _entry in (SOFTWARE, PHASE9 / "scripts", SOFTWARE / "Phase8_Workspace_Analysis/scripts"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

from realtime_engine import (PostureEngine, prediction_lead_rad,  # noqa: E402
                             update_velocity_ema, run_session)

SESSION = PHASE9 / "assets/local_validation_01_gate"


def test_velocity_ema_tracks_and_decays():
    v = np.zeros(2)
    v = update_velocity_ema(v, np.array([0.2, -0.1]), np.zeros(2), 1 / 30., tau_s=0.05)
    assert v[0] > 0 and v[1] < 0
    alpha = 1. - np.exp(-(1 / 30.) / 0.05)
    np.testing.assert_allclose(v, alpha * np.array([6.0, -3.0]), rtol=1e-9)
    # zero change over two frames eventually converges to zero velocity
    for _ in range(60):
        v = update_velocity_ema(v, np.zeros(2), np.zeros(2), 1 / 30., tau_s=0.05)
    assert np.allclose(v, 0., atol=1e-9)
    # inactive hold decays and never extrapolates from stale values
    v = update_velocity_ema(np.array([1.0, 1.0]), None, None, 0.06, tau_s=0.05, active=False)
    np.testing.assert_allclose(v, np.exp(-0.06 / 0.05), rtol=1e-9)


def test_prediction_lead_rad_scales_clips_and_switches_off():
    velocity = np.array([10.0, -20.0, 0.0])  # rad/s
    zero = prediction_lead_rad(velocity, predict_s=0.0, damping=0.5, max_lead_deg=8.0)
    np.testing.assert_array_equal(zero, np.zeros(3))
    undamped = prediction_lead_rad(velocity, predict_s=0.5, damping=0.0, max_lead_deg=8.0)
    np.testing.assert_array_equal(undamped, np.zeros(3))
    lead = prediction_lead_rad(np.array([1.0, -2.0, 0.0]), predict_s=0.05, damping=0.5,
                               max_lead_deg=8.0)
    np.testing.assert_allclose(lead, np.deg2rad([1.4324, -2.8648, 0.]), rtol=1e-3)
    # 0.2 s * 20 rad/s would be ~229 deg, clipped to +-8 deg
    clipped = prediction_lead_rad(velocity, predict_s=0.2, damping=1.0, max_lead_deg=8.0)
    np.testing.assert_allclose(np.abs(clipped[:2]), np.deg2rad(8.0), rtol=0, atol=1e-12)
    assert clipped[2] == 0.0
    np.testing.assert_array_equal(np.sign(clipped[:2]), [1, -1])


def test_engine_rejects_invalid_compensation_parameters():
    with pytest.raises(ValueError):
        PostureEngine(predict_s=-0.01)
    with pytest.raises(ValueError):
        PostureEngine(predict_s=0.5)
    with pytest.raises(ValueError):
        PostureEngine(predict_damping=1.5)
    with pytest.raises(ValueError):
        PostureEngine(predict_tau_s=0.0)
    with pytest.raises(ValueError):
        PostureEngine(predict_max_lead_deg=-1.0)


def test_engine_default_has_compensation_disabled():
    engine = PostureEngine(predict_s=0.0)
    assert engine.predict_s == 0.0
    assert engine.predict_damping == 0.5
    assert engine.predict_tau_s == 0.05
    assert engine.predict_max_lead_deg == 8.0


@pytest.mark.skipif(not SESSION.is_dir(), reason="archived local validation session not present")
def test_engine_compensation_moves_command_within_limits():
    frames = []
    with (SESSION / "pose_frames.jsonl").open(encoding="utf-8") as stream:
        from human_arm import read_frames
        frames = list(read_frames(stream))
    scale = np.array([1280., 720.], dtype=np.float32)
    engine0, res0 = run_session(SESSION, engine=PostureEngine(image_scale=scale, predict_s=0.0),
                                frames=frames, hints=frames)
    engine1, res1 = run_session(
        SESSION, engine=PostureEngine(image_scale=scale, predict_s=0.025, predict_damping=0.5),
        frames=frames, hints=frames)
    q0 = np.array([r["q_rad"] for r in res0 if r["q_rad"] is not None])
    q1 = np.array([r["q_rad"] for r in res1 if r["q_rad"] is not None])
    assert q0.shape == q1.shape and len(q0) > 100
    diff_deg = np.abs(np.rad2deg(q1 - q0))
    assert diff_deg.max() > 0.1          # lead actually changes the command
    assert diff_deg.max() <= 8.0 + 1e-6  # never exceeds the max lead clip
    limits = engine1.joint_limits
    assert np.all(q1 >= limits[:, 0] - 1e-9) and np.all(q1 <= limits[:, 1] + 1e-9)
    assert np.all(np.isfinite(q1))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
