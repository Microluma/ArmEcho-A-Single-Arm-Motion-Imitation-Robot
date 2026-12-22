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
    # 4340P: 56 rpm no-load (manual V1.1 p6) -> 336 deg/s; 4340: 52 rpm -> 312 deg/s;
    # J4310: 200 rpm -> 1200 deg/s.
    np.testing.assert_allclose(model.velocity_limits_deg_s(), [336, 312, 336, 312, 1200])
    np.testing.assert_allclose(model.continuous_velocity_limits_deg_s(), [216, 216, 216, 216, 720])
    np.testing.assert_allclose(model.acceleration_limits_deg_s2(), [1500, 1500, 1500, 1500, 3000])
    assert model.motors["DM-J4340-2EC"].gear_ratio == 40
    assert model.motors["DM-J4340P-2EC"].no_load_speed_rpm == 56
    assert model.motors["DM-J4340P-2EC"].rated_torque_nm == 14
    assert model.motors["DM-J4340P-2EC"].peak_torque_nm == 40
    assert model.motors["DM-J4310-2EC"].gear_ratio == 10
    assert model.motors["DM-J4310-2EC"].no_load_speed_rpm * 6 == 1200
    assert model.motors["DM-J4310-2EC"].rated_torque_nm == 3.5


def test_every_limit_has_provenance_fields():
    model = load_dynamics()
    for name, motor in model.motors.items():
        assert motor.source in ("vendor_manual", "vendor_manual_plus_assumed_instance_mapping")
        assert motor.source_ref and "p" in motor.source_ref, name
        assert motor.source_url.startswith("http"), name
        assert motor.rated_voltage_v == 24
        assert 0 < motor.rated_phase_current_a <= motor.peak_phase_current_a
        assert 0 < motor.rated_torque_nm <= motor.peak_torque_nm
    for joint_name, joint in model.joints.items():
        assert joint.velocity_source == "datasheet", joint_name
        assert joint.acceleration_source == "assumption", joint_name
        assert joint.mapping_source == "cad_inferred", joint_name


def test_loader_rejects_wrong_schema(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("schema: nope\njoint_order: [J1, J2, J3, J4, J5]\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_dynamics(path)


def test_loader_requires_provenance_fields(tmp_path):
    import yaml
    from arm5dof.dynamics import DEFAULT_DYNAMICS_PATH

    data = yaml.safe_load(DEFAULT_DYNAMICS_PATH.read_text(encoding="utf-8"))
    broken = yaml.safe_load(yaml.safe_dump(data))
    del broken["motors"]["DM-J4340-2EC"]["source_ref"]
    path = tmp_path / "missing_source.yaml"
    path.write_text(yaml.safe_dump(broken, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ValueError, match="source_ref"):
        load_dynamics(path)

    broken = yaml.safe_load(yaml.safe_dump(data))
    broken["joints"]["J1"]["acceleration_source"] = "measured"
    path = tmp_path / "bad_source.yaml"
    path.write_text(yaml.safe_dump(broken, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ValueError, match="acceleration_source"):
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
        # Integration correctness: q[i] - q[i-1] == v[i] * dt for every frame.
        np.testing.assert_allclose(np.diff(q, axis=0), v[1:] * np.diff(times)[:, None],
                                   atol=1e-9)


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
    assert direct["saturated_speed_frames"] > 0
    assert direct["saturated_accel_frames"] > 0
    assert all(j["saturated_speed_frames"] > 0 for j in direct["per_joint"].values())


def test_feasible_reference_reports_no_saturation():
    times = np.arange(0., 2.0, 1 / 30.)
    q_ref = (10 * np.sin(2 * np.pi * 0.5 * times))[:, None]
    vmax = np.array([400.])
    amax = np.array([5000.])
    q, v = limit_command(times, q_ref, vmax, amax, mode="direct")
    result = score(times, q_ref, q, v, vmax, amax)
    assert result["saturated_speed_frames"] == 0
    assert result["saturated_accel_frames"] == 0
    assert result["error_max_deg"] < 1.0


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
