"""Checks for the right-arm -> left-arm mapping helpers used by the RViz imitation."""
import sys
from pathlib import Path

import numpy as np

PHASE9 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE9 / "scripts"))
sys.path.insert(0, str(PHASE9.parent))
sys.path.insert(0, str(PHASE9.parent / "Phase8_Workspace_Analysis/scripts"))

from posture_follow_preview import (aligned_j5_reference_deg, elbow_straight_q4,
                                   robot_hand_roll, transform_torso_segment, wrap_deg)
from realtime_engine import ShapeKinematics
from workspace_core import audited_model


def test_elbow_straight_is_collinear_and_branch_boundary():
    model, tcp = audited_model()
    shape = ShapeKinematics(model, tcp)
    q4_straight = elbow_straight_q4(shape)
    assert -0.6 < q4_straight < -0.4  # about -28.2 deg for this robot
    for offset in (-0.15, 0.0, 0.15):
        q = np.zeros(5)
        q[3] = q4_straight + offset
        upper, forearm = shape.tcp_and_segments(q)[1]
        bend = np.arccos(np.clip(upper @ forearm, -1., 1.))
        if offset == 0.0:
            assert bend < 0.01
        else:
            assert bend > 0.10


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


def test_j5_reference_aligns_mirrored_human_hand_axis():
    model, tcp = audited_model()
    shape = ShapeKinematics(model, tcp)
    q0 = np.deg2rad([30.0, -20.0, 40.0, -95.0, 0.0])
    human_neutral = -84.9
    j5 = aligned_j5_reference_deg(shape, model, q0, human_neutral, mirror=True)
    assert -90.0 <= j5 < 90.0
    probe = q0.copy()
    probe[4] = np.deg2rad(j5)
    error = float(wrap_deg(robot_hand_roll(shape, model, probe) - 84.9))
    line_error = (error + 90.0) % 180.0 - 90.0
    assert abs(line_error) < 1e-6
