"""Unit tests for the RT-06 motor velocity/acceleration limit model.

Run from software:
    /usr/bin/python3 -m pytest -q -rs Phase9_Arm_Retargeting/tests
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

PHASE9 = Path(__file__).resolve().parents[1]
SOFTWARE = PHASE9.parent
for _entry in (SOFTWARE, PHASE9 / "scripts"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

from arm5dof.dynamics import JOINT_ORDER, load_dynamics  # noqa: E402
from simulate_joint_limits import limit_command, score  # noqa: E402


def test_config_matches_motor_table_and_derives_speed_limits():
    model = load_dynamics()
    assert tuple(model.joints) == JOINT_ORDER
    assert [model.joints[j].motor for j in JOINT_ORDER] == [
        "DM-J4340P-2EC", "DM-J4340-2EC", "DM-J4340P-2EC", "DM-J4340-2EC", "DM-J4310-2EC"]
    assert [model.joints[j].motor_instance for j in JOINT_ORDER] == [
        "899电机-1", "799电机-1", "899电机-2", "799电机-3", "599电机-2"]
    np.testing.assert_allclose(model.velocity_limits_deg_s(), [312, 312, 312, 312, 1200])
    np.testing.assert_allclose(model.continuous_velocity_limits_deg_s(), [216, 216, 216, 216, 720])
    np.testing.assert_allclose(model.acceleration_limits_deg_s2(), [1500, 1500, 1500, 1500, 3000])
    assert model.motors["DM-J4340-2EC"].gear_ratio == 40
    assert model.motors["DM-J4310-2EC"].no_load_speed_rpm * 6 == 1200


def test_loader_rejects_wrong_schema(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("schema: nope\njoint_order: [J1, J2, J3, J4, J5]\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_dynamics(path)


def test_limiter_respects_speed_and_acceleration_bounds_with_variable_dt():
    rng = np.random.default_rng(7)
    n = 120
    dt = np.where(np.arange(n - 1) % 9 == 0, 0.05, 0.03)
    times = np.r_[0., np.cumsum(dt)]
    q_ref = np.column_stack([50 * np.sin(4 * times), 30 * np.cumsum(rng.normal(0, .2, n))])
    vmax = np.array([90., 60.])
    amax = np.array([900., 600.])
    for mode, horizon in (("direct", 0), ("predictive", 1), ("predictive", 3)):
        q, v = limit_command(times, q_ref, vmax, amax, mode=mode, lookahead_frames=horizon)
        assert q.shape == q_ref.shape and np.all(np.isfinite(q))
        np.testing.assert_allclose(q[0], q_ref[0])
        assert np.all(np.abs(v[1:]) <= vmax + 1e-9)
        accel = np.diff(v, axis=0) / np.diff(times)[:, None]
        assert np.all(np.abs(accel) <= amax + 1e-6)


def test_limiter_tracks_feasible_reference_exactly():
    times = np.arange(0., 1.0, 1 / 30.)
    q_ref = np.column_stack([5 * times, -3 * times])  # 150 and 90 deg/s ramps / 45 deg
    q_ref[:, 1] = 2 * np.sin(2 * times)  # slow enough to stay inside bounds
    vmax = np.array([400., 400.])
    amax = np.array([5000., 5000.])
    q, _ = limit_command(times, q_ref, vmax, amax, mode="direct")
    # The first post-initial frame is a velocity step, so settle from frame 2 on.
    np.testing.assert_allclose(q[2:], q_ref[2:], atol=1e-6)


def test_predictive_lookahead_reduces_error_on_saturating_motion():
    times = np.arange(0., 3.0, 1 / 30.)
    q_ref = (40 * np.sin(2 * np.pi * 0.8 * times))[:, None]
    vmax = np.array([120.])
    amax = np.array([800.])
    q_direct, v_direct = limit_command(times, q_ref, vmax, amax, mode="direct")
    q_pred, v_pred = limit_command(times, q_ref, vmax, amax, mode="predictive", lookahead_frames=1)
    direct = score(times, q_ref, q_direct, v_direct, vmax, amax)
    pred = score(times, q_ref, q_pred, v_pred, vmax, amax)
    assert direct["rmse_deg"] > 5.0  # the scenario really saturates
    assert pred["rmse_deg"] < direct["rmse_deg"]
    assert pred["error_p95_deg"] < direct["error_p95_deg"]
    assert pred["max_speed_ratio"] <= 1.0 + 1e-9
    assert pred["max_accel_ratio"] <= 1.0 + 1e-4


def test_limiter_rejects_bad_inputs():
    times = np.arange(3.) / 30.
    q_ref = np.zeros((3, 2))
    with pytest.raises(ValueError):
        limit_command(times, q_ref, np.ones(2), np.ones(2), mode="sideways")
    with pytest.raises(ValueError):
        limit_command(times, q_ref, np.ones(3), np.ones(2))
    with pytest.raises(ValueError):
        limit_command(times, np.zeros(3), np.ones(1), np.ones(1))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
