"""Joint-limit profiles from ``software/config/limits.yaml`` for Phase 9 scripts."""

from __future__ import annotations

import numpy as np

from arm5dof.limits import load_limits, simulation_bounds_array


def safety_margin_rad():
    """Engineering margin (rad) subtracted from the simulation profile bounds."""
    return np.deg2rad(load_limits().safety_margin.value)


def simulation_limits_rad():
    """Simulation profile bounds shrunk by the engineering margin on both sides.

    Returns an ``(N, 2)`` array of ``[lower, upper]`` in radians.
    """
    bounds = simulation_bounds_array()
    margin = safety_margin_rad()
    return np.column_stack((bounds[:, 0] + margin, bounds[:, 1] - margin))


def geometric_limits_deg():
    """Geometric profile bounds (CAD prescan shrunk by ``safety_margin_deg``)."""
    return load_limits().profile("geometric").bounds_array("deg")


def joint_limits_rad(profile="geometric"):
    """Bounds array ``(N, 2)`` in radians for ``geometric`` or ``simulation``.

    The geometric profile already includes the engineering margin in
    limits.yaml; the simulation profile gets the same margin appended here.
    """
    if profile == "geometric":
        return np.deg2rad(geometric_limits_deg())
    if profile == "simulation":
        return simulation_limits_rad()
    raise ValueError(f"Unknown joint limits profile: {profile}")
