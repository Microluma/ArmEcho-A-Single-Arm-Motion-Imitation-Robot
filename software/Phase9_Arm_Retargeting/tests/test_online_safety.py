"""Tests for the online safety checker (RT-04).

Run from software:
    /usr/bin/python3 -m pytest -q -rs Phase9_Arm_Retargeting/tests

No ROS or MoveIt needed: the self-collision proxy and task-Jacobian metrics
are compared with archived MoveIt / Phase 8 results stored in the repository.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

PHASE9 = Path(__file__).resolve().parents[1]
SOFTWARE = PHASE9.parent
sys.path.insert(0, str(PHASE9 / "scripts"))
sys.path.insert(0, str(SOFTWARE))
sys.path.insert(0, str(SOFTWARE / "Phase8_Workspace_Analysis/scripts"))

from online_safety import SafetyChecker  # noqa: E402

PHASE8 = SOFTWARE / "Phase8_Workspace_Analysis"


@pytest.fixture(scope="module")
def checker():
    return SafetyChecker()


def _sobol():
    sobol = PHASE8 / "data/joint_samples/sobol.npz"
    flags = PHASE8 / "data/workspace/collision_flags.npz"
    if not (sobol.is_file() and flags.is_file()):
        pytest.skip("Phase 8 Sobol samples not present")
    with np.load(sobol) as data:
        q = data["q_rad"]
    with np.load(flags) as data:
        collision = data["self_collision"]
    return q, collision


def test_home_state_is_safe_and_limits_are_enforced(checker):
    home = np.zeros(5)
    result = checker.check(home)
    assert result["ok"] and result["limits_ok"] and not result["self_collision"]
    assert result["min_clearance_mm"] >= checker.clearance_margin_mm
    assert result["condition"] > 100.0  # home is near-singular but valid
    assert result["near_singular"] is True

    over = home.copy()
    over[0] = np.deg2rad(178.0)
    result = checker.check(over)
    assert not result["limits_ok"] and not result["ok"]
    assert "joint_limits" in result["violations"]

    under = home.copy()
    under[3] = np.deg2rad(-131.0)
    assert "joint_limits" in checker.check(under)["violations"]


def test_step_window(checker):
    previous = np.zeros(5)
    current = np.zeros(5)
    current[0] = np.deg2rad(10.0)
    fast = checker.check(current, q_prev=previous, dt=0.01)  # allowance 4 deg
    assert not fast["step_ok"] and "step_window" in fast["violations"]
    assert not fast["ok"]
    assert fast["max_step_deg"] == pytest.approx(10.0)
    slow = checker.check(current, q_prev=previous, dt=0.1)  # allowance 40 deg
    assert slow["step_ok"]


def test_collision_proxy_matches_moveit_labels(checker):
    q, collision = _sobol()
    positives = np.flatnonzero(collision)
    negatives = np.flatnonzero(~collision)
    first_bad = checker.check(q[positives[0]])
    assert first_bad["self_collision"] and "self_collision" in first_bad["violations"]
    first_good = checker.check(q[negatives[0]])
    assert not first_good["self_collision"] and first_good["ok"]

    # Full recall on the 520 MoveIt-labelled self-collisions, conservative
    # near-contact flags stay far below 1 % of random negative samples.
    predicted_pos = np.array([checker.check(q[i])["self_collision"] for i in positives])
    assert predicted_pos.all()
    rng = np.random.default_rng(20261222)
    sample = rng.choice(negatives, size=2000, replace=False)
    predicted_neg = np.array([checker.check(q[i])["self_collision"] for i in sample])
    assert int(predicted_neg.sum()) <= 20


def test_task_metrics_match_phase8_archive(checker):
    metrics = PHASE8 / "data/singularities/task_jacobian_metrics.npz"
    if not metrics.is_file():
        pytest.skip("Phase 8 task Jacobian metrics not present")
    q, _ = _sobol()
    with np.load(metrics) as data:
        spectrum = data["singular_values"]
        condition = data["condition"]
        near = data["near_singular"]
        rank = data["numerical_rank"]
    for index in (0, 1, 2, 50, 1000):
        result = checker.check(q[index])
        assert result["min_singular"] == pytest.approx(spectrum[index, -1], rel=1e-9, abs=1e-15)
        if np.isfinite(condition[index]):
            assert result["condition"] == pytest.approx(condition[index], rel=1e-9)
        else:
            assert not np.isfinite(result["condition"])
        assert result["near_singular"] == bool(near[index])
        assert result["numerical_rank"] == int(rank[index])


def test_archived_trajectory_frames_are_safe(checker):
    path = PHASE9 / "assets/local_validation_01_gate/local_tcp_preview.npz"
    if not path.is_file():
        pytest.skip("archived local validation session not present")
    with np.load(path) as data:
        times = data["source_time_s"]
        q = data["position_preview_rad"]
    results = []
    for i in range(len(q)):
        results.append(checker.check(q[i], q[i - 1] if i else None,
                                     times[i] - times[i - 1] if i else None))
    assert all(result["ok"] for result in results)
    assert min(result["min_clearance_mm"] for result in results) > 50.0
    assert any(result["near_singular"] for result in results)
    assert all(result["workspace_support"] is not False for result in results[:100])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
