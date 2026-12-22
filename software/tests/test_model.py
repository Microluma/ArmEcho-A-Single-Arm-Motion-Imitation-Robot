"""Regression checks against the V1.0 kinematics archive."""

from __future__ import annotations

import numpy as np

from arm5dof.model import load_robot_model


# Values copied from section 05/07 of the V1.0 archive, rounded as published.
ARCHIVE_SLIST = np.array(
    [
        [0, 1, 0, 0.092987, 0.472387],
        [0, 0, 0.797231, 0.600914, 0.675338],
        [1, 0, 0.603675, -0.793886, 0.566364],
        [0, 0, 0.000017, -0.243942, 0.010719],
        [0, 0, -0.000302, 0.014150, 0.069579],
        [0, 0, 0.000399, -0.017862, -0.091907],
    ]
)

ARCHIVE_M = np.array(
    [
        [-0.712539, -0.518785, 0.472387, 0.07865],
        [0.670833, -0.306434, 0.675338, 0.30700],
        [-0.205600, 0.798098, 0.566364, 0.24159],
        [0.0, 0.0, 0.0, 1.0],
    ]
)


def test_basic_model_shape():
    model = load_robot_model()
    assert model.name == "arm_5dof"
    assert model.dof == 5
    assert model.joint_type == "revolute"
    assert model.joint_names == ("J1", "J2", "J3", "J4", "J5")
    assert model.base_frame == "CS_SHOULDER_J1"
    assert model.tool_frame == "CS_TOOL"
    assert model.slist.shape == (6, 5)
    assert model.M.shape == (4, 4)


def test_slist_matches_archive():
    model = load_robot_model()
    np.testing.assert_allclose(model.slist, ARCHIVE_SLIST, atol=1e-6, rtol=0.0)


def test_home_pose_matches_archive():
    model = load_robot_model()
    np.testing.assert_allclose(model.M, ARCHIVE_M, atol=1e-6, rtol=0.0)


def test_tool_frame_is_se3():
    model = load_robot_model()
    rotation = model.M[:3, :3]
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=2.3e-16)
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=2.3e-16)
    np.testing.assert_allclose(np.linalg.det(rotation), 1.0, atol=1e-12)
    np.testing.assert_allclose(model.M[3], [0.0, 0.0, 0.0, 1.0])


def test_tool_definition_is_consistent():
    model = load_robot_model()
    # Tool Z is the J5 axis.
    np.testing.assert_allclose(model.tool_z, model.joints[4].omega, atol=1e-12)
    # Tool origin is Q5_POINT, the same physical point used for J5.
    np.testing.assert_allclose(model.tool_origin, model.joints[4].q, atol=1e-12)
    # The supplied X reference is almost perpendicular to Z; after the
    # prescribed projection the frame must be exactly orthonormal.
    np.testing.assert_allclose(model.tool_x @ model.tool_z, 0.0, atol=1e-14)
    np.testing.assert_allclose(
        np.cross(model.tool_z, model.tool_x), model.tool_y, atol=1e-14
    )


def test_axis_distance_to_origin():
    model = load_robot_model()
    # J1/J2 pass through the base origin; J3 is 0.5 mm off; J4 passes through
    # the elbow at 245 mm; J5 has a shorter perpendicular foot due to the
    # 28.4 deg elbow angle in this CAD pose.
    expected = np.array([0.0, 0.0, 0.0005, 0.2450, 0.1158])
    np.testing.assert_allclose(model.axis_distance_to_origin, expected, atol=2e-4)


def test_motor_sign_mapping_is_identity_for_current_data():
    model = load_robot_model()
    np.testing.assert_allclose(model.joint_direction_sign, np.ones(5))
    angles = np.array([0.1, -0.2, 0.3, -0.4, 0.5])
    np.testing.assert_allclose(model.motor_angles_to_model(angles), angles)
    np.testing.assert_allclose(model.model_angles_to_motor(angles), angles)
