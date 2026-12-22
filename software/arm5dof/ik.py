"""Bounded inverse kinematics for TCP position and tool +Z direction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import least_squares

from .limits import load_limits
from .poe import forward_kinematics, space_jacobian

if TYPE_CHECKING:
    from .model import RobotModel


@dataclass(frozen=True)
class TcpIkCandidate:
    joint_angles: np.ndarray
    position_error_m: float
    axis_error_rad: float


@dataclass(frozen=True)
class TcpIkResult:
    solutions: tuple[TcpIkCandidate, ...]
    best: TcpIkCandidate


def solve_tcp_ik(
    model: RobotModel,
    tool_to_tcp: np.ndarray,
    position_m: np.ndarray,
    tool_z: np.ndarray,
    lower_rad: np.ndarray | None = None,
    upper_rad: np.ndarray | None = None,
    *,
    seed_rad: np.ndarray | None = None,
    limits_profile: str = "simulation",
) -> TcpIkResult:
    """Solve for position and an oriented unit axis, without a roll target.

    Positions and directions use the POE base frame. Return distinct solutions
    within 1 mm and 1 degree, nearest the seed first. An empty solution list
    means the bounded numerical search fell short of these tolerances.
    When ``lower_rad`` and ``upper_rad`` are omitted, the bounds come from the
    ``simulation`` profile of config/limits.yaml (override with
    ``limits_profile``).
    """
    target = np.asarray(position_m, dtype=float).reshape(3)
    direction = np.asarray(tool_z, dtype=float).reshape(3)
    fixed_tcp = np.asarray(tool_to_tcp, dtype=float).reshape(4, 4)
    if (lower_rad is None) != (upper_rad is None):
        raise ValueError("lower_rad and upper_rad must be provided together")
    if lower_rad is None:
        lower_rad, upper_rad = load_limits().profile(limits_profile).bounds_rad()
    lower = np.asarray(lower_rad, dtype=float).reshape(model.dof)
    upper = np.asarray(upper_rad, dtype=float).reshape(model.dof)
    seed = np.asarray(model.home if seed_rad is None else seed_rad, dtype=float).reshape(model.dof)
    if not all(np.isfinite(values).all() for values in (target, direction, fixed_tcp, lower, upper, seed)):
        raise ValueError("TCP target, tool transform, seed and bounds must be finite")
    norm = np.linalg.norm(direction)
    if norm < 1e-12 or np.any(lower >= upper):
        raise ValueError("A nonzero tool axis and increasing joint bounds are required")
    direction = direction / norm
    seed = np.clip(seed, lower, upper)

    # Scale the axis residual in metres for the position/direction tradeoff.
    # The vector difference also penalizes an axis initially facing backwards.
    axis_scale_m = 0.10

    def residual(angles):
        tcp = forward_kinematics(model, angles) @ fixed_tcp
        return np.r_[tcp[:3, 3] - target, axis_scale_m * (tcp[:3, 2] - direction)]

    def jacobian(angles):
        tcp = forward_kinematics(model, angles) @ fixed_tcp
        spatial = space_jacobian(model, angles)
        omega, linear = spatial[:3].T, spatial[3:]
        point_jacobian = linear + np.cross(omega, tcp[:3, 3]).T
        axis_jacobian = np.cross(omega, tcp[:3, 2]).T
        return np.vstack((point_jacobian, axis_scale_m * axis_jacobian))

    rng = np.random.default_rng(12)
    seeds = [seed, np.clip(model.home, lower, upper), (lower + upper) / 2]
    seeds.extend(rng.uniform(lower, upper, (9, model.dof)))
    candidates = []
    for start in seeds:
        fit = least_squares(residual, start, jac=jacobian, bounds=(lower, upper), max_nfev=90)
        tcp = forward_kinematics(model, fit.x) @ fixed_tcp
        actual_z = tcp[:3, 2]
        candidates.append(TcpIkCandidate(
            joint_angles=fit.x,
            position_error_m=float(np.linalg.norm(tcp[:3, 3] - target)),
            axis_error_rad=float(np.arctan2(np.linalg.norm(np.cross(actual_z, direction)), actual_z @ direction)),
        ))
    best = min(candidates, key=lambda item: np.hypot(item.position_error_m, axis_scale_m * item.axis_error_rad))
    solutions = []
    for candidate in sorted(candidates, key=lambda item: np.linalg.norm(item.joint_angles - seed)):
        if candidate.position_error_m <= 0.001 and candidate.axis_error_rad <= np.deg2rad(1.0):
            if not any(np.linalg.norm(candidate.joint_angles - item.joint_angles) < 1e-3 for item in solutions):
                solutions.append(candidate)
    return TcpIkResult(tuple(solutions), best)
