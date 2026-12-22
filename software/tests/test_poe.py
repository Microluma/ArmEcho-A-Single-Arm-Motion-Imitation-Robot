from __future__ import annotations

import numpy as np

from arm5dof.model import load_robot_model
from arm5dof.poe import forward_kinematics, space_jacobian
from arm5dof.se3 import se3_exp, se3_inv, skew


def test_zero_pose_equals_home_pose():
    model = load_robot_model()
    home = forward_kinematics(model, model.home)
    np.testing.assert_allclose(home, model.M, atol=1e-14)


def test_forward_kinematics_is_se3_for_random_angles():
    model = load_robot_model()
    rng = np.random.default_rng(42)
    for _ in range(25):
        angles = rng.uniform(-np.pi, np.pi, model.dof)
        transform = forward_kinematics(model, angles)
        rotation = transform[:3, :3]
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(rotation), 1.0, atol=1e-12)
        np.testing.assert_allclose(transform[3], [0, 0, 0, 1], atol=1e-15)


def test_space_jacobian_at_home_equals_slist():
    model = load_robot_model()
    np.testing.assert_allclose(space_jacobian(model, model.home), model.slist, atol=1e-12)


def test_space_jacobian_matches_numerical_twist():
    model = load_robot_model()
    rng = np.random.default_rng(7)
    angles = rng.uniform(-1.0, 1.0, model.dof)
    jacobian = space_jacobian(model, angles)
    transform = forward_kinematics(model, angles)

    epsilon = 1e-6
    for index in range(model.dof):
        offset = np.zeros(model.dof)
        offset[index] = epsilon
        plus = forward_kinematics(model, angles + offset)
        minus = forward_kinematics(model, angles - offset)
        derivative = (plus - minus) / (2 * epsilon)
        spatial_twist_matrix = derivative @ se3_inv(transform)
        omega = np.array(
            [
                spatial_twist_matrix[2, 1],
                spatial_twist_matrix[0, 2],
                spatial_twist_matrix[1, 0],
            ]
        )
        linear = spatial_twist_matrix[:3, 3]
        np.testing.assert_allclose(
            np.concatenate((omega, linear)), jacobian[:, index], atol=2e-6
        )


def test_se3_exp_pure_translation():
    screw = np.array([0.0, 0.0, 0.0, 1.0, 2.0, 3.0])
    transform = se3_exp(screw, 0.5)
    np.testing.assert_allclose(transform[:3, :3], np.eye(3))
    np.testing.assert_allclose(transform[:3, 3], [0.5, 1.0, 1.5])


def test_se3_exp_is_rotation_about_a_point():
    # Unit z rotation about a line through q = (1, 2, 0):
    # v = -z x q = (2, -1, 0).
    q = np.array([1.0, 2.0, 0.0])
    omega = np.array([0.0, 0.0, 1.0])
    screw = np.concatenate((omega, -np.cross(omega, q)))
    theta = np.pi / 2
    transform = se3_exp(screw, theta)
    # The point q on the axis must be fixed.
    np.testing.assert_allclose(transform[:3, :3] @ q + transform[:3, 3], q)
    # And the rotation is a +90 deg z-rotation.
    np.testing.assert_allclose(
        transform[:3, :3],
        np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        atol=1e-12,
    )
