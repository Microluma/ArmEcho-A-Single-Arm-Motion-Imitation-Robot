"""Checks for the single joint-limit configuration source (config/limits.yaml)."""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
import yaml

from arm5dof.limits import (
    PROVENANCE_CLASSES,
    load_limits,
    simulation_bounds_rad,
)
from arm5dof.model import load_robot_model
from arm5dof.urdf import generate_urdf

PROJECT = Path(__file__).resolve().parents[1]


def _walk_quantities(node, path=""):
    if isinstance(node, dict):
        if "value" in node:
            yield path, node
            return
        for key, value in node.items():
            yield from _walk_quantities(value, f"{path}.{key}" if path else str(key))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _walk_quantities(value, f"{path}[{index}]")


def test_every_quantity_has_an_allowed_provenance_class():
    raw = yaml.safe_load((PROJECT / "config/limits.yaml").read_text(encoding="utf-8"))
    quantities = list(_walk_quantities(raw))
    assert quantities
    for path, entry in quantities:
        assert entry["source"] in PROVENANCE_CLASSES, path
        assert isinstance(entry["note"], str) and entry["note"].strip(), path
        assert isinstance(entry["value"], (int, float)) and not isinstance(
            entry["value"], bool
        ), path
        assert math.isfinite(entry["value"]), path

    config = load_limits()
    assert config.safety_margin.source in PROVENANCE_CLASSES
    for profile_name in ("urdf", "simulation", "geometric"):
        profile = config.profile(profile_name)
        for limit in profile.joints.values():
            for quantity in (limit.lower, limit.upper):
                assert quantity.source in PROVENANCE_CLASSES


def test_urdf_profile_keeps_placeholder_values_as_assumptions():
    profile = load_limits().profile("urdf")
    lower, upper = profile.bounds_rad()
    np.testing.assert_allclose(lower, -np.pi, rtol=0, atol=1e-12)
    np.testing.assert_allclose(upper, np.pi, rtol=0, atol=1e-12)
    for limit in profile.joints.values():
        assert limit.lower.source == "assumption"
        assert limit.upper.source == "assumption"
        assert limit.effort.value == pytest.approx(10.0)
        assert limit.velocity.value == pytest.approx(1.0)
        assert limit.effort.source == "assumption"
        assert limit.velocity.source == "assumption"


def test_geometric_profile_is_prescan_minus_margin():
    config = load_limits()
    profile = config.profile("geometric")
    expected = np.array(
        [
            [-177.0, 177.0],
            [-53.31, 159.0],
            [-177.0, 177.0],
            [-130.44, 73.81],
            [-177.0, 177.0],
        ]
    )
    np.testing.assert_allclose(profile.bounds_array("deg"), expected, rtol=0, atol=1e-12)
    assert config.safety_margin.value == pytest.approx(3.0)
    for limit in profile.joints.values():
        assert limit.lower.source == "derived"
        assert limit.upper.source == "derived"
        assert "safety margin" in limit.lower.note
        assert "safety margin" in limit.upper.note


def test_simulation_profile_matches_moveit_and_phase8_samples():
    config = load_limits()
    profile = config.profile("simulation")
    lower, upper = profile.bounds_rad()

    moveit_path = (
        PROJECT
        / "ros2_ws/src/arm5dof_moveit_config/config/joint_limits_simulation.yaml"
    )
    moveit = yaml.safe_load(moveit_path.read_text(encoding="utf-8"))["joint_limits"]
    assert list(moveit) == list(profile.joint_names)
    for index, name in enumerate(profile.joint_names):
        np.testing.assert_allclose(
            [moveit[name]["min_position"], moveit[name]["max_position"]],
            [lower[index], upper[index]],
            rtol=0,
            atol=1e-12,
        )
        limit = profile.joints[name]
        assert moveit[name]["max_velocity"] == pytest.approx(limit.velocity.value)
        assert moveit[name]["max_acceleration"] == pytest.approx(
            limit.acceleration.value
        )

    samples = PROJECT / "Phase8_Workspace_Analysis/data/joint_samples/sobol.npz"
    with np.load(samples) as data:
        np.testing.assert_allclose(
            data["limits_rad"], np.column_stack((lower, upper)), rtol=0, atol=1e-12
        )


def test_phase9_margin_config_matches_limits_source():
    preview = yaml.safe_load(
        (PROJECT / "Phase9_Arm_Retargeting/config/position_preview.yaml").read_text(
            encoding="utf-8"
        )
    )
    assert preview["joint_limit_margin_deg"] == pytest.approx(
        load_limits().safety_margin.value
    )


def test_urdf_generator_reads_config_and_checked_in_file_matches():
    model = load_robot_model()
    config = load_limits()
    profile = config.profile("urdf")
    bounds = profile.bounds_array("rad")
    expected = {}
    for index, name in enumerate(model.joint_names):
        limit = profile.joints[name]
        expected[name] = {
            "lower": str(float(bounds[index, 0])),
            "upper": str(float(bounds[index, 1])),
            "effort": str(limit.effort.value),
            "velocity": str(limit.velocity.value),
        }

    generated = ET.fromstring(generate_urdf(model))
    checked_in = ET.fromstring(
        (
            PROJECT
            / "ros2_ws/src/arm5dof_description/urdf/arm_5dof.urdf"
        ).read_bytes()
    )
    for root in (generated, checked_in):
        for joint in root.findall("joint"):
            if joint.attrib.get("type") != "revolute":
                continue
            limit = joint.find("limit")
            assert limit is not None
            for key, text in expected[joint.attrib["name"]].items():
                assert float(limit.attrib[key]) == pytest.approx(float(text))

    assert "config/limits.yaml profile 'urdf'" in generate_urdf(model)
    assert "source: assumption" in generate_urdf(model)


def test_ik_and_config_share_the_simulation_bounds():
    lower, upper = simulation_bounds_rad()
    np.testing.assert_allclose(lower, np.deg2rad([-90, -50, -90, -75, -90]))
    np.testing.assert_allclose(upper, np.deg2rad([90, 90, 90, 60, 90]))


def test_audit_records_reference_current_urdf_hash():
    urdf = PROJECT / "ros2_ws/src/arm5dof_description/urdf/arm_5dof.urdf"
    digest = sha256(urdf.read_bytes()).hexdigest()
    model_verification = (
        PROJECT / "Phase8_Workspace_Analysis/data/model_verification.json"
    )
    collision_summary = (
        PROJECT / "Phase8_Workspace_Analysis/data/workspace/collision_summary.json"
    )

    for path, key in (
        (model_verification, "sha256"),
        (collision_summary, None),
    ):
        record = json.loads(path.read_text(encoding="utf-8"))
        if key:
            recorded = record[key][str(urdf.relative_to(PROJECT))]
        else:
            recorded = record["urdf_sha256"]
        assert recorded == digest, path
