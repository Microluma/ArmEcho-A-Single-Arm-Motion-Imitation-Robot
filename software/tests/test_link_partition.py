"""Regression checks for the CAD component -> link partition."""

from __future__ import annotations

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PARTITION = PROJECT_ROOT / "config" / "link_partition.yaml"


def _load() -> dict:
    with PARTITION.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def test_all_top_level_components_are_assigned_once():
    data = _load()
    assert data["top_level_component_instances"] == 30
    assignments: list[str] = []
    for link in data["links"].values():
        assignments.extend(link.get("components") or [])
    assert len(assignments) == 30
    assert len(set(assignments)) == 30
    assert all(assignments)
    assert data["links"]["tool0"]["components"] == []


def test_expected_link_sizes():
    data = _load()
    sizes = {name: len(link.get("components") or []) for name, link in data["links"].items()}
    assert sizes == {
        "base_link": 9,
        "link1": 4,
        "link2": 5,
        "link3": 4,
        "link4": 5,
        "link5": 3,
        "tool0": 0,
    }


def test_joint_parent_child_chain():
    data = _load()
    joints = data["joints"]
    assert (joints["J1"]["parent"], joints["J1"]["child"]) == ("base_link", "link1")
    assert (joints["J2"]["parent"], joints["J2"]["child"]) == ("link1", "link2")
    assert (joints["J3"]["parent"], joints["J3"]["child"]) == ("link2", "link3")
    assert (joints["J4"]["parent"], joints["J4"]["child"]) == ("link3", "link4")
    assert (joints["J5"]["parent"], joints["J5"]["child"]) == ("link4", "link5")
    assert (joints["tool_joint"]["parent"], joints["tool_joint"]["child"]) == (
        "link5",
        "tool0",
    )
    # The motor that drives each joint is always in its parent link.
    for index in range(1, 6):
        joint = joints[f"J{index}"]
        parent_components = data["links"][joint["parent"]]["components"]
        assert joint["motor_instance"] in parent_components
