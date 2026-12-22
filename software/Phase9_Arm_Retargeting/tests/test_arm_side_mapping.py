"""Checks for the right-arm -> left-arm mapping helpers used by the RViz imitation."""
import sys
from pathlib import Path

import numpy as np

PHASE9 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE9 / "scripts"))
sys.path.insert(0, str(PHASE9.parent))
sys.path.insert(0, str(PHASE9.parent / "Phase8_Workspace_Analysis/scripts"))

from posture_follow_preview import elbow_straight_q4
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


def test_mirror_and_front_flip_are_orthogonal_transformations():
    # Mirror (x -> -x) followed by a 180 deg base-yaw turn (x, y -> -x, -y)
    # maps a right-arm target to the left-arm target facing the robot front.
    upper = np.array([0.4, 0.7, -0.5])
    upper /= np.linalg.norm(upper)
    mirrored = upper * np.array([-1.0, 1.0, 1.0])
    turned = mirrored * np.array([-1.0, -1.0, 1.0])
    assert np.allclose(turned, upper * np.array([1.0, -1.0, 1.0]))
    assert np.isclose(np.linalg.norm(turned), 1.0)
