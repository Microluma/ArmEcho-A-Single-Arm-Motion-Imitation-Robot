"""Product-of-exponentials forward kinematics for the 5-DOF arm."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .se3 import adjoint, se3_exp

if TYPE_CHECKING:  # avoids a runtime import cycle
    from .model import RobotModel


def product_of_exponentials(
    slist: np.ndarray, joint_angles: np.ndarray, home_pose: np.ndarray
) -> np.ndarray:
    """Compute exp(S1*q1) ... exp(Sn*qn) @ M.

    ``slist`` is 6xn (one screw axis per column), ``joint_angles`` is length n.
    """
    slist = np.asarray(slist, dtype=float)
    if slist.shape[0] != 6:
        raise ValueError(f"slist must be 6xn, got {slist.shape}")
    angles = np.asarray(joint_angles, dtype=float).reshape(-1)
    if slist.shape[1] != angles.size:
        raise ValueError(
            f"slist has {slist.shape[1]} columns but {angles.size} angles were given"
        )

    transform = np.eye(4)
    for screw, angle in zip(slist.T, angles):
        transform = transform @ se3_exp(screw, float(angle))
    return transform @ np.asarray(home_pose, dtype=float)


def forward_kinematics(model: "RobotModel", joint_angles: np.ndarray) -> np.ndarray:
    """Return the base-to-tool transform for the supplied model angles (rad)."""
    angles = np.asarray(joint_angles, dtype=float).reshape(-1)
    if angles.size != model.dof:
        raise ValueError(f"expected {model.dof} joint angles, got {angles.size}")
    return product_of_exponentials(model.slist, angles, model.M)


def space_jacobian(model: "RobotModel", joint_angles: np.ndarray) -> np.ndarray:
    """6xn spatial Jacobian J_s for the tool frame, in the base frame."""
    angles = np.asarray(joint_angles, dtype=float).reshape(-1)
    if angles.size != model.dof:
        raise ValueError(f"expected {model.dof} joint angles, got {angles.size}")

    slist = model.slist
    jacobian = np.zeros((6, model.dof))
    current = np.eye(4)
    for index, (screw, angle) in enumerate(zip(slist.T, angles)):
        jacobian[:, index] = adjoint(current) @ screw
        current = current @ se3_exp(screw, float(angle))
    return jacobian
