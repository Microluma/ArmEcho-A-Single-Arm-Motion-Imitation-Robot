"""Checks for the left-arm mirror/front-flip/J5-zero mapping helpers.

These helpers are shared by the offline ``posture_follow_preview.solve`` solver
and the online ``realtime_engine.PostureEngine`` (realtime_node / RViz replay).
Offline-online numerical parity is covered in ``test_posture_options.py``.
"""
import sys
from pathlib import Path

import numpy as np

PHASE9 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE9 / "scripts"))
sys.path.insert(0, str(PHASE9.parent))
sys.path.insert(0, str(PHASE9.parent / "Phase8_Workspace_Analysis/scripts"))

from posture_follow_preview import (ELBOW_BRANCH_EPSILON_DEG, GEOMETRIC_LIMITS_DEG,
                                   aligned_j5_reference_deg, elbow_branch_limits,
                                   elbow_straight_q4, robot_hand_roll, roll_neutral_deg,
                                   transform_torso_segment, wrap_deg)
from realtime_engine import ShapeKinematics
from workspace_core import audited_model


def test_elbow_straight_is_collinear_and_branch_boundary():
    model, tcp = audited_model()
    shape = ShapeKinematics(model, tcp)
    q4_straight = elbow_straight_q4(shape)
    assert -0.6 < q4_straight < -0.4  # about -28.2 deg for this robot
    assert np.rad2deg(GEOMETRIC_LIMITS_DEG[3, 0]) <= np.rad2deg(q4_straight) <= np.rad2deg(GEOMETRIC_LIMITS_DEG[3, 1])
    for offset in (-0.15, 0.0, 0.15):
        q = np.zeros(5)
        q[3] = q4_straight + offset
        upper, forearm = shape.tcp_and_segments(q)[1]
        bend = np.arccos(np.clip(upper @ forearm, -1., 1.))
        if offset == 0.0:
            assert bend < 0.01
        else:
            assert bend > 0.10
    lower = np.deg2rad(GEOMETRIC_LIMITS_DEG[:, 0])
    upper = np.deg2rad(GEOMETRIC_LIMITS_DEG[:, 1])
    low_neg, high_neg = elbow_branch_limits(lower, upper, q4_straight, "negative")
    low_pos, high_pos = elbow_branch_limits(lower, upper, q4_straight, "positive")
    epsilon = np.deg2rad(ELBOW_BRANCH_EPSILON_DEG)
    assert high_neg[3] <= q4_straight - epsilon + 1e-12
    assert low_pos[3] >= q4_straight + epsilon - 1e-12
    # The collinear boundary itself is excluded from both branches.
    assert high_neg[3] < q4_straight < low_pos[3]
    assert low_neg[3] == lower[3] and high_pos[3] == upper[3]


def test_mirror_and_front_flip_preserve_up_direction():
    # A right arm raised up/forward must stay upward after mirroring to the
    # left arm and turning to the robot front: only hands change, never up.
    target = np.array([[0.65, 0.58, 0.49], [0.1, 0.9, 0.3]])
    mirrored = transform_torso_segment(target, mirror=True)
    assert np.allclose(mirrored[:, 0], [-0.65, -0.1])
    assert np.allclose(mirrored[:, 2], target[:, 2])
    front = transform_torso_segment(target, mirror=True, front_flip=True)
    assert np.allclose(front, target * np.array([1.0, -1.0, 1.0]))
    assert np.allclose(transform_torso_segment(target, mirror=False, front_flip=True),
                       target * np.array([-1.0, -1.0, 1.0]))


def test_j5_reference_aligns_directed_mirrored_human_hand_axis():
    model, tcp = audited_model()
    shape = ShapeKinematics(model, tcp)
    q0 = np.deg2rad([30.0, -20.0, 40.0, -95.0, 0.0])
    human_neutral = -84.9
    for mirror in (False, True):
        j5 = aligned_j5_reference_deg(shape, model, q0, human_neutral, mirror=mirror)
        assert -180.0 <= j5 < 180.0
        probe = q0.copy()
        probe[4] = np.deg2rad(j5)
        target = -human_neutral if mirror else human_neutral
        error = float(wrap_deg(robot_hand_roll(shape, model, probe) - target))
        # Directed (mod 360) alignment: no 180-degree wrist flip.
        assert abs(error) < 1e-6, f"mirror={mirror} directed error {error:.6f} deg"
    # The archived non-mirrored case must keep its previous reference.
    archived_q0 = np.deg2rad([-14.249199631938149, -40.43135769914336, -61.661903225431864,
                              -63.40208093249031, 0.0])
    archived_neutral = -93.07698442853635
    archived_j5 = aligned_j5_reference_deg(shape, model, archived_q0, archived_neutral, False)
    assert abs(archived_j5 - 27.110) < 0.01


def test_j5_reference_is_continuous_across_vertical_plane():
    model, tcp = audited_model()
    shape = ShapeKinematics(model, tcp)
    q0 = np.deg2rad([25.0, -15.0, 35.0, -90.0, 0.0])
    probe = q0.copy()
    current = robot_hand_roll(shape, model, probe)
    for mirror in (False, True):
        values = []
        for offset in (89.0, 91.0):
            target = current + offset
            human_neutral = -target if mirror else target
            values.append(aligned_j5_reference_deg(shape, model, q0, human_neutral, mirror))
        jump = float(wrap_deg(values[1] - values[0]))
        # The old mod-180 fold jumped by ~180 deg here; directed alignment moves ~2 deg.
        assert abs(jump - 2.0) < 1e-6, f"mirror={mirror} discontinuous jump {jump:.3f} deg"


def test_roll_neutral_flags_small_windows_and_falls_back_only_when_empty():
    sample = roll_neutral_deg([25.0, np.nan], [0.0, 0.0, 0.0, 90.0])
    assert sample["neutral_deg"] == 25.0
    assert sample["source"] == "window" and sample["samples"] == 1
    assert sample["low_sample"] is True and "1 valid sample" in sample["warning"]

    fallback = roll_neutral_deg([np.nan, np.nan], [10.0, 20.0, 30.0])
    assert fallback["neutral_deg"] == 20.0
    assert fallback["source"] == "fallback" and fallback["samples"] == 3
    assert fallback["low_sample"] is False and fallback["warning"] is None

    empty = roll_neutral_deg([np.nan], [np.nan])
    assert not np.isfinite(empty["neutral_deg"])
    assert empty["source"] == "none" and empty["samples"] == 0
    assert empty["low_sample"] is False and empty["warning"] is None
