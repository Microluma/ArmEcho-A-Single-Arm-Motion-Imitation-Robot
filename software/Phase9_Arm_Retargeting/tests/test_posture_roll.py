"""Unit tests for the forearm-roll measurement (J5) of the Phase 9 default path.

Run from software:
    /usr/bin/python3 -m pytest -q -rs Phase9_Arm_Retargeting/tests

`measure_forearm_roll` works on synthetic pose frames (torso frame right/forward/up
aligned with +x/+y/+z); `filter_roll` / `wrap_deg` cover the J5 target smoothing.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PHASE9 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE9 / "scripts"))
sys.path.insert(0, str(PHASE9.parent))

from human_arm import measure_forearm_roll  # noqa: E402
from posture_follow_preview import filter_roll, wrap_deg  # noqa: E402


def _point(xyz, visibility=.99):
    return {"xyz_m": [float(v) for v in xyz], "visibility": visibility, "presence": visibility}


def _arm_frame(roll_deg=0., *, flexion_deg=90., index_visibility=.99, with_pinky=True, with_index=True):
    """Right arm hanging down with the forearm bent forward; hand rolled by roll_deg about the forearm."""
    landmarks = {
        "left_shoulder": _point((-0.18, 0, 0)), "right_shoulder": _point((0.18, 0, 0)),
        "left_hip": _point((-0.1, 0, -0.5)), "right_hip": _point((0.1, 0, -0.5)),
        "left_elbow": _point((-0.18, 0, -0.3)), "left_wrist": _point((-0.18, .25, -0.3)),
    }
    theta = np.deg2rad(flexion_deg)
    upper = np.array([0., 0., -1.])
    forearm = np.array([0., np.sin(theta), -np.cos(theta)])
    shoulder = np.array([0.18, 0., 0.])
    elbow = shoulder + 0.30 * upper
    wrist = elbow + 0.25 * forearm
    normal = np.cross(upper, forearm)
    normal = normal / np.linalg.norm(normal)
    lateral = np.cross(forearm, normal)
    roll = np.deg2rad(roll_deg)
    hand = np.cos(roll) * normal + np.sin(roll) * lateral
    landmarks["right_elbow"] = _point(elbow)
    landmarks["right_wrist"] = _point(wrist)
    if with_index:
        landmarks["right_index"] = _point(wrist + 0.04 * hand, index_visibility)
    if with_pinky:
        landmarks["right_pinky"] = _point(wrist - 0.04 * hand)
    return {"landmarks": landmarks}


@pytest.mark.parametrize("roll", [0., 30., -60., 120.])
def test_roll_matches_constructed_angle(roll):
    observation = measure_forearm_roll(_arm_frame(roll))
    assert observation["status"] == "visible"
    assert observation["roll_deg"] == pytest.approx(roll, abs=1e-6)


def test_roll_wraps_across_the_180_boundary():
    assert measure_forearm_roll(_arm_frame(179.))["roll_deg"] == pytest.approx(179., abs=1e-6)
    assert measure_forearm_roll(_arm_frame(-179.))["roll_deg"] == pytest.approx(-179., abs=1e-6)


def test_straight_arm_has_no_bend_plane():
    assert measure_forearm_roll(_arm_frame(0., flexion_deg=5.))["status"] == "arm_straight"
    assert measure_forearm_roll(_arm_frame(0., flexion_deg=90.))["status"] == "visible"


def test_missing_or_unreliable_hand_landmarks():
    assert measure_forearm_roll(_arm_frame(with_pinky=False))["status"] == "hand_low_confidence"
    assert measure_forearm_roll(_arm_frame(index_visibility=.3))["status"] == "hand_low_confidence"


def test_wrap_deg():
    assert wrap_deg(190.) == pytest.approx(-170.)
    assert wrap_deg(-190.) == pytest.approx(170.)
    assert wrap_deg(180.) == pytest.approx(-180.)
    assert wrap_deg(-30.) == pytest.approx(-30.)


def test_filter_roll_lowpasses_and_holds_gaps():
    t = np.arange(8) / 30.
    target = np.array([0., 0., 30., np.nan, np.nan, 30., 30., 30.])
    out = filter_roll(target, t, cutoff_hz=3.)
    assert out[1] == 0.
    assert 0. < out[2] < 30.
    assert out[3] == out[4] == pytest.approx(out[2])  # gap holds the last value
    assert out[5] > out[2]
    assert np.all(np.diff(out[1:]) >= 0.)
    assert out[-1] <= 30.


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
