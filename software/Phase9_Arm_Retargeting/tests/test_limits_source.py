"""Phase 9 regression tests for the shared config/limits.yaml source."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import yaml

PHASE9 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE9 / "scripts"))
sys.path.insert(0, str(PHASE9.parent))

from arm5dof.limits import load_limits, simulation_bounds_array  # noqa: E402
from posture_follow_preview import GEOMETRIC_LIMITS_DEG  # noqa: E402


def test_posture_follow_geometric_limits_come_from_config():
    config = load_limits()
    expected = config.profile("geometric").bounds_array("deg")
    np.testing.assert_allclose(GEOMETRIC_LIMITS_DEG, expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        GEOMETRIC_LIMITS_DEG,
        [
            [-177.0, 177.0],
            [-53.31, 159.0],
            [-177.0, 177.0],
            [-130.44, 73.81],
            [-177.0, 177.0],
        ],
        rtol=0,
        atol=1e-12,
    )


def test_simulation_bounds_and_margin_read_from_limits_config():
    config = load_limits()
    bounds = simulation_bounds_array()
    np.testing.assert_allclose(
        bounds, config.profile("simulation").bounds_array("rad"), rtol=0, atol=1e-15
    )
    preview = yaml.safe_load(
        (PHASE9 / "config/position_preview.yaml").read_text(encoding="utf-8")
    )
    assert preview["joint_limit_margin_deg"] == config.safety_margin.value
