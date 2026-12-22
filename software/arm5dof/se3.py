"""Small, dependency-light SO(3)/SE(3) helpers used by the arm5dof model.

Conventions:
  * column vectors, right-handed frames
  * a spatial twist is S = [omega; v], with omega and v stacked
  * a homogeneous transform maps points from the local frame to the parent frame
"""

from __future__ import annotations

import math

import numpy as np


def skew(vector: np.ndarray) -> np.ndarray:
    """Return the 3x3 skew-symmetric matrix [vector]_x."""
    x, y, z = np.asarray(vector, dtype=float).reshape(3)
    return np.array(
        [
            [0.0, -z, y],
            [z, 0.0, -x],
            [-y, x, 0.0],
        ]
    )


def so3_exp(omega: np.ndarray, theta: float = 1.0) -> np.ndarray:
    """Rodrigues formula for exp([omega] * theta).

    ``omega`` need not be a unit vector; the rotation angle is
    ``||omega|| * theta``.
    """
    omega = np.asarray(omega, dtype=float).reshape(3)
    norm = float(np.linalg.norm(omega))
    if norm < 1e-12:
        return np.eye(3)
    axis = omega / norm
    angle = norm * float(theta)
    k = skew(axis)
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


def se3_exp(screw: np.ndarray, theta: float = 1.0) -> np.ndarray:
    """Exponential map of a spatial twist S = [omega; v].

    For a unit-magnitude revolute axis this is the standard POE exponential.
    A pure translation (omega == 0) is also supported.
    """
    screw = np.asarray(screw, dtype=float).reshape(6)
    omega = screw[:3]
    v = screw[3:]
    norm = float(np.linalg.norm(omega))
    theta = float(theta)

    if norm < 1e-12:
        transform = np.eye(4)
        transform[:3, 3] = v * theta
        return transform

    transform = np.eye(4)
    transform[:3, :3] = so3_exp(omega, theta)

    # Integral of the exponential: I*theta + (1-cos)/norm^2*[w]
    #                                  + (angle - sin)/norm^3*[w]^2
    angle = norm * theta
    k = skew(omega)
    g = (
        np.eye(3) * theta
        + (1.0 - math.cos(angle)) / (norm**2) * k
        + (angle - math.sin(angle)) / (norm**3) * (k @ k)
    )
    transform[:3, 3] = g @ v
    return transform


def se3_inv(transform: np.ndarray) -> np.ndarray:
    """Inverse of a rigid SE(3) transform."""
    transform = np.asarray(transform, dtype=float).reshape(4, 4)
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    inverse = np.eye(4)
    inverse[:3, :3] = rotation.T
    inverse[:3, 3] = -rotation.T @ translation
    return inverse


def adjoint(transform: np.ndarray) -> np.ndarray:
    """Adjoint matrix Ad_T for spatial twists ordered as [omega; v]."""
    transform = np.asarray(transform, dtype=float).reshape(4, 4)
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    adjoint = np.zeros((6, 6))
    adjoint[:3, :3] = rotation
    adjoint[3:, :3] = skew(translation) @ rotation
    adjoint[3:, 3:] = rotation
    return adjoint


def rotation_from_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF/ROS RPY convention: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def rpy_from_rotation(rotation: np.ndarray) -> tuple[float, float, float]:
    """Return (roll, pitch, yaw) for R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    rotation = np.asarray(rotation, dtype=float).reshape(3, 3)
    sy = -float(rotation[2, 0])
    cy = math.sqrt(float(rotation[0, 0] ** 2 + rotation[1, 0] ** 2))
    pitch = math.atan2(sy, cy)
    if cy > 1e-9:
        roll = math.atan2(float(rotation[2, 1]), float(rotation[2, 2]))
        yaw = math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))
    else:
        # Gimbal lock: choose yaw = 0 and absorb the rest into roll.
        yaw = 0.0
        roll = math.atan2(-float(rotation[1, 2]), float(rotation[1, 1]))
    return roll, pitch, yaw


def transform_from_xyz_rpy(
    xyz: np.ndarray, roll: float, pitch: float, yaw: float
) -> np.ndarray:
    transform = np.eye(4)
    transform[:3, :3] = rotation_from_rpy(roll, pitch, yaw)
    transform[:3, 3] = np.asarray(xyz, dtype=float).reshape(3)
    return transform


def make_transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    transform = np.eye(4)
    transform[:3, :3] = np.asarray(rotation, dtype=float).reshape(3, 3)
    transform[:3, 3] = np.asarray(translation, dtype=float).reshape(3)
    return transform
