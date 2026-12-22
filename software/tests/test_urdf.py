"""Check that the generated URDF reproduces the POE forward kinematics."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from arm5dof.model import load_robot_model
from arm5dof.poe import forward_kinematics
from arm5dof.se3 import se3_exp, transform_from_xyz_rpy
from arm5dof.urdf import generate_urdf, urdf_frames

pytest.importorskip("urdf_parser_py")
from urdf_parser_py.urdf import URDF  # noqa: E402


def _axis_rotation(axis: np.ndarray | None, angle: float) -> np.ndarray:
    if axis is None:
        return np.eye(4)
    twist = np.concatenate((np.asarray(axis, dtype=float), np.zeros(3)))
    return se3_exp(twist, angle)


def _urdf_fk(urdf: URDF, model, angles: np.ndarray, *, tip: str = "tool0") -> np.ndarray:
    transform = np.eye(4)
    joint_order = urdf.get_chain(urdf.get_root(), tip, links=False)
    angle_by_name = dict(zip(model.joint_names, angles))
    for name in joint_order:
        joint = urdf.joint_map[name]
        origin = transform_from_xyz_rpy(
            joint.origin.xyz or np.zeros(3),
            *(joint.origin.rpy or np.zeros(3)),
        )
        transform = transform @ origin @ _axis_rotation(
            joint.axis, float(angle_by_name.get(name, 0.0))
        )
    return transform


def test_urdf_structure(tmp_path):
    model = load_robot_model()
    urdf_path = tmp_path / "arm_5dof.urdf"
    urdf_path.write_text(generate_urdf(model), encoding="utf-8")
    urdf = URDF.from_xml_string(urdf_path.read_bytes())

    assert urdf.name == model.name
    assert len(urdf.joints) == 6
    revolute = [joint for joint in urdf.joints if joint.type == "revolute"]
    fixed = [joint for joint in urdf.joints if joint.type == "fixed"]
    assert len(revolute) == 5
    assert len(fixed) == 1
    assert {joint.name for joint in revolute} == set(model.joint_names)
    assert fixed[0].name == "tool_joint"
    assert fixed[0].parent == "link5"
    assert fixed[0].child == "tool0"
    assert urdf.get_root() == "base_link"
    link_names = {link.name for link in urdf.links}
    assert link_names == {
        "base_link",
        "link1",
        "link2",
        "link3",
        "link4",
        "link5",
        "tool0",
    }


def test_urdf_zero_pose_equals_home_pose(tmp_path):
    model = load_robot_model()
    urdf_path = tmp_path / "arm_5dof.urdf"
    urdf_path.write_text(generate_urdf(model), encoding="utf-8")
    urdf = URDF.from_xml_string(urdf_path.read_bytes())
    np.testing.assert_allclose(
        _urdf_fk(urdf, model, model.home), model.M, atol=1e-9
    )


def test_urdf_fk_matches_poe_fk(tmp_path):
    model = load_robot_model()
    urdf_path = tmp_path / "arm_5dof.urdf"
    urdf_path.write_text(generate_urdf(model), encoding="utf-8")
    urdf = URDF.from_xml_string(urdf_path.read_bytes())

    rng = np.random.default_rng(20261218)
    for _ in range(20):
        angles = rng.uniform(-np.pi, np.pi, model.dof)
        np.testing.assert_allclose(
            _urdf_fk(urdf, model, angles),
            forward_kinematics(model, angles),
            atol=1e-9,
        )


def test_placing_frames_at_centres_matches_axes():
    model = load_robot_model()
    frames = urdf_frames(model)
    # P0..P5 origins: shoulder, shoulder, elbow, elbow, wrist/tool.
    p1 = frames["P1"].origin
    p3 = frames["P3"].origin
    np.testing.assert_allclose(p1, [0, 0, 0], atol=1e-15)
    np.testing.assert_allclose(np.linalg.norm(p3 - p1), 0.245, atol=2e-4)
    np.testing.assert_allclose(frames["P5"].origin, model.tool_origin, atol=1e-15)
    np.testing.assert_allclose(frames["P5"].transform, model.M, atol=1e-15)
    # The upper-arm and forearm lines are aligned with J3 and J5.  J3 is
    # measured 0.5 mm off the base origin in the raw CAD data, so allow that
    # sub-millimetre deviation instead of demanding exact parallelism here.
    upper_arm_direction = (p3 - p1) / np.linalg.norm(p3 - p1)
    assert abs(float(np.dot(upper_arm_direction, model.joints[2].omega))) > 1 - 1e-5
    j3_point = model.joints[2].q
    j3_offset = np.linalg.norm(
        np.cross(p3 - j3_point, model.joints[2].omega)
    )
    assert j3_offset < 1e-9
    # Every URDF joint origin must sit exactly on its own POE axis.  J3 and J4
    # are selected as the closest pair of points between the small ~2 um gap.
    for frame_key, joint in zip(("P3", "P4"), model.joints[2:4]):
        frame = frames[frame_key]
        distance = np.linalg.norm(
            np.cross(frame.origin - joint.q, joint.omega)
        )
        assert distance < 1e-9
    j5_point = frames["P5"].origin
    j5_offset = np.linalg.norm(
        np.cross(j5_point - model.joints[4].q, model.joints[4].omega)
    )
    assert j5_offset < 1e-12


def test_every_link_frame_origin_is_on_its_joint_axis():
    """All five Joint/Child-Link frames pass through their POE axes.

    In particular, J2 has q=(26.55, 0, 0) mm and direction +X; the chosen
    link2 frame origin is (0, 0, 0) mm, which is still on that same X-axis.
    The local +Z of every frame is the corresponding omega.
    """
    model = load_robot_model()
    frames = urdf_frames(model)
    for frame_key, joint in zip(("P1", "P2", "P3", "P4", "P5"), model.joints):
        frame = frames[frame_key]
        distance_to_axis = np.linalg.norm(
            np.cross(frame.origin - joint.q, joint.omega)
        )
        assert distance_to_axis < 1e-9
        np.testing.assert_allclose(
            frame.rotation[:, 2], joint.omega, atol=1e-9
        )
    # Explicitly pin the J2 line: q2 is on the +X axis through the origin.
    assert np.linalg.norm(model.joints[1].q[1:]) == 0.0
    np.testing.assert_allclose(model.joints[1].omega, [1.0, 0.0, 0.0], atol=1e-12)


_NUMBER = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


def _assert_same_urdf_text(generated: str, checked_in: str) -> None:
    """Compare generated URDF text, allowing only tiny numeric differences.

    Different NumPy/BLAS builds can leave residuals such as 2.8e-17 where
    another build writes exactly 0.  Structure must match line for line and
    every numeric token must agree to within 1e-9 relative / 1e-12 absolute.
    """
    generated_lines = generated.splitlines()
    checked_lines = checked_in.splitlines()
    assert len(generated_lines) == len(checked_lines)
    for number, (new, old) in enumerate(zip(generated_lines, checked_lines), 1):
        if new == old:
            continue
        assert _NUMBER.sub("#", new) == _NUMBER.sub("#", old), (
            f"structural difference on line {number}:\n{old}\n{new}"
        )
        for a, b in zip(_NUMBER.findall(new), _NUMBER.findall(old)):
            assert np.isclose(float(a), float(b), rtol=1e-9, atol=1e-12), (
                f"numeric difference on line {number}: {b} vs {a}"
            )


def test_default_cli_places_cad_meshes_and_adds_tcp(tmp_path):
    project = Path(__file__).resolve().parents[1]
    destination = tmp_path / "arm_5dof.urdf"
    subprocess.run(
        [sys.executable, str(project / "tools/generate_urdf.py"), "--output", str(destination)],
        check=True,
    )
    checked_in = project / "ros2_ws/src/arm5dof_description/urdf/arm_5dof.urdf"
    _assert_same_urdf_text(
        destination.read_text(encoding="utf-8"), checked_in.read_text(encoding="utf-8")
    )
    urdf = URDF.from_xml_string(destination.read_bytes())
    model = load_robot_model()

    mesh_stems = ["base_link", "link_1", "link_2", "link_3", "link_4", "link_5_poe_zero"]
    for index, stem in enumerate(mesh_stems):
        link_name = "base_link" if index == 0 else f"link{index}"
        (visual,) = urdf.link_map[link_name].visuals
        assert visual.geometry.filename == f"package://arm5dof_description/meshes/{stem}.STL"
        np.testing.assert_array_equal(visual.geometry.scale, [1, 1, 1])
        mesh_in_link = transform_from_xyz_rpy(visual.origin.xyz, *visual.origin.rpy)
        link_in_base = _urdf_fk(urdf, model, model.home, tip=link_name)
        np.testing.assert_allclose(link_in_base @ mesh_in_link, np.eye(4), atol=1e-9)

        (collision,) = urdf.link_map[link_name].collisions
        collision_stem = "base_link" if index == 0 else f"link_{index}"
        assert collision.geometry.filename == (
            f"package://arm5dof_description/meshes/collision/{collision_stem}_collision.STL"
        )
        np.testing.assert_array_equal(collision.geometry.scale, [1, 1, 1])
        np.testing.assert_allclose(collision.origin.xyz, visual.origin.xyz)
        np.testing.assert_allclose(collision.origin.rpy, visual.origin.rpy)

    assert not urdf.link_map["tool0"].collisions
    assert not urdf.link_map["tcp"].collisions
    tcp_joint = urdf.joint_map["tcp_joint"]
    assert (tcp_joint.type, tcp_joint.parent, tcp_joint.child) == ("fixed", "tool0", "tcp")
    np.testing.assert_allclose(tcp_joint.origin.rpy, [0, 0, 0])
    documented_cases = [
        ([0, 0, 0, 0, 0], [152.06, 358.47, 272.59]),
        ([30, 0, 0, 0, 0], [-47.55, 386.47, 272.59]),
        ([0, 0, 0, 0, 30], [143.62, 372.91, 262.41]),
        ([10, 20, 30, 40, 50], [149.93, 319.06, 202.37]),
    ]
    for degrees, expected_mm in documented_cases:
        angles = np.deg2rad(degrees)
        np.testing.assert_allclose(
            _urdf_fk(urdf, model, angles, tip="tcp")[:3, 3] * 1000,
            expected_mm,
            atol=0.01,
            rtol=0,
        )
        np.testing.assert_allclose(
            _urdf_fk(urdf, model, angles), forward_kinematics(model, angles), atol=1e-9
        )
