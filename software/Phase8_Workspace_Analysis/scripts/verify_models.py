#!/usr/bin/env python3
"""Phase 8.1 model audit. Run against the simulation profile in an isolated ROS domain."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import time
from xml.etree import ElementTree as ET

import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_prefix, get_package_share_directory
from rclpy.parameter_client import AsyncParameterClient
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState
from tf2_ros import Buffer, TransformException, TransformListener

from arm5dof.model import load_robot_model
from arm5dof.poe import forward_kinematics

PHASE = Path(__file__).resolve().parents[1]
SOFTWARE = PHASE.parent
ROS_SOURCE = SOFTWARE / "ros2_ws/src"
GEOMETRY = SOFTWARE / "robot_geometry.yaml"
URDF = ROS_SOURCE / "arm5dof_description/urdf/arm_5dof.urdf"
LIMITS = ROS_SOURCE / "arm5dof_moveit_config/config/joint_limits_simulation.yaml"
JOINTS = [f"J{i}" for i in range(1, 6)]
LINKS = ["base_link", "link1", "link2", "link3", "link4", "link5", "tool0", "tcp"]
V15_LIMITS_DEG = [[-90, 90], [-50, 90], [-90, 90], [-75, 60], [-90, 90]]
HOME_TCP_M = np.array([0.15206, 0.35847, 0.27259])
POSES_DEG = [
    [0, 0, 0, 0, 0],
    [20, 15, 10, 25, -20],
    [-25, -25, 20, -35, 30],
    [15, -18, -20, 10, 40],
    [-55, 64, -38, -48, -60],
]
POSITION_TOL_M = 1e-8
ANGLE_TOL_RAD = 1e-8


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def separation(a, b):
    # Stable for very small angles, where arccos(dot) loses precision.
    return float(np.arctan2(np.linalg.norm(np.cross(a, b)), np.dot(a, b)))


def origin_matrix(joint):
    origin = joint.find("origin")
    require(origin is not None, f"Missing origin on {joint.attrib['name']}")
    matrix = np.eye(4)
    matrix[:3, 3] = np.fromstring(origin.attrib["xyz"], sep=" ")
    matrix[:3, :3] = Rotation.from_euler("xyz", np.fromstring(origin.attrib["rpy"], sep=" ")).as_matrix()
    return matrix


def check_geometry(model):
    root = ET.parse(URDF).getroot()
    joints = root.findall("joint")
    expected = JOINTS + ["tool_joint", "tcp_joint"]
    require([j.attrib["name"] for j in joints] == expected, "URDF joint inventory or order differs")
    require(tuple(model.joint_names) == tuple(JOINTS), "POE joint order differs")
    require(model.base_frame == "CS_SHOULDER_J1", "Unexpected POE base frame")
    require(np.allclose(model.home, 0, atol=0), "Model zero pose differs")
    chain = np.eye(4)
    audit = []
    for i, joint in enumerate(joints):
        parent, child = LINKS[i:i + 2]
        require(joint.find("parent").attrib["link"] == parent, f"Expected parent {parent}")
        require(joint.find("child").attrib["link"] == child, f"Expected child {child}")
        transform = origin_matrix(joint)
        chain = chain @ transform
        require(joint.attrib["type"] == ("revolute" if i < 5 else "fixed"), "Unexpected joint type")
        if i >= 5:
            continue
        axis = np.fromstring(joint.find("axis").attrib["xyz"], sep=" ")
        np.testing.assert_allclose(axis, [0, 0, 1], rtol=0, atol=ANGLE_TOL_RAD)
        axis_base = chain[:3, :3] @ axis
        reference = model.joints[i]
        error_m = float(np.linalg.norm(np.cross(chain[:3, 3] - reference.q, reference.omega)))
        error_rad = separation(axis_base, reference.omega)
        require(error_m <= POSITION_TOL_M and error_rad <= ANGLE_TOL_RAD, f"{JOINTS[i]} axis mismatch")
        limits = joint.find("limit").attrib
        audit.append({
            "joint": JOINTS[i], "parent": parent, "child": child,
            "origin_xyz_m": transform[:3, 3].tolist(),
            "origin_rpy_rad": np.fromstring(joint.find("origin").attrib["rpy"], sep=" ").tolist(),
            "axis_local": axis.tolist(), "axis_base": axis_base.tolist(),
            "axis_line_error_m": error_m, "axis_angle_error_rad": error_rad,
            "urdf_limits": {key: float(limits[key]) for key in ("lower", "upper", "velocity", "effort")},
        })
    home = model.M.copy()
    home[:3, 3] = HOME_TCP_M
    np.testing.assert_allclose(chain, home, rtol=0, atol=POSITION_TOL_M)
    fixed_tcp = np.eye(4)
    fixed_tcp[:3, 3] = model.M[:3, :3].T @ (HOME_TCP_M - model.M[:3, 3])
    return audit, fixed_tcp


def check_moveit(node, joint_audit):
    installed = Path(get_package_share_directory("arm5dof_description")) / "urdf/arm_5dof.urdf"
    require(installed.read_bytes() == URDF.read_bytes(), "Installed URDF differs from source")
    source = yaml.safe_load(LIMITS.read_text())["joint_limits"]
    require(list(source) == JOINTS, "MoveIt limit inventory differs")
    for row, expected in zip(joint_audit, V15_LIMITS_DEG, strict=True):
        limits = source[row["joint"]]
        angles = np.array([limits["min_position"], limits["max_position"]])
        np.testing.assert_allclose(angles, np.deg2rad(expected), atol=1e-10, rtol=0)
        require(row["urdf_limits"]["lower"] <= angles[0] < angles[1] <= row["urdf_limits"]["upper"],
                "MoveIt bounds must be inside the URDF placeholder range")
        row["simulation_limits_deg"] = expected
        row["simulation_limits_rad"] = angles.tolist()
    client = AsyncParameterClient(node, "/move_group")
    require(client.wait_for_services(timeout_sec=8), "Launch MoveIt with profile:=simulation in this ROS domain")
    pairs = [(f"robot_description_planning.joint_limits.{joint}.{field}", value)
             for joint, fields in source.items() for field, value in fields.items()]
    pairs += [("allow_trajectory_execution", False), ("robot_description", URDF.read_text())]
    future = client.get_parameters([key for key, _ in pairs])
    rclpy.spin_until_future_complete(node, future, timeout_sec=8)
    require(future.done(), "Timed out reading live MoveIt parameters")
    returned = future.result().values
    require(len(returned) == len(pairs), "Incomplete MoveIt parameter response")
    for (key, value), result in zip(pairs, returned, strict=True):
        if isinstance(value, bool):
            require(result.type == 1 and result.bool_value == value, f"MoveIt setting differs: {key}")
        elif isinstance(value, str):
            require(result.type == 4 and result.string_value == value, f"MoveIt setting differs: {key}")
        else:
            require(result.type == 3 and abs(result.double_value - value) < 1e-12,
                    f"MoveIt setting differs: {key}")


def compare_tf(node, model, fixed_tcp):
    prefix = Path(get_package_prefix("robot_state_publisher"))
    executable = prefix / "lib/robot_state_publisher/robot_state_publisher"
    process = subprocess.Popen([
        str(executable), str(URDF), "--ros-args",
        "-r", "__node:=phase8_tf_robot_state_publisher",
        "-r", "joint_states:=/phase8_verify/joint_states",
        "-r", "/tf:=/phase8_verify/tf", "-r", "/tf_static:=/phase8_verify/tf_static",
        "-p", "publish_frequency:=50.0",
    ])
    try:
        publisher = node.create_publisher(JointState, "/phase8_verify/joint_states", 10)
        buffer = Buffer()
        listener = TransformListener(buffer, node)
        results = []
        for angles_deg in POSES_DEG:
            angles = np.deg2rad(angles_deg)
            fk = forward_kinematics(model, angles) @ fixed_tcp
            message = JointState(name=JOINTS, position=angles.tolist())
            threshold = node.get_clock().now().nanoseconds
            deadline = time.monotonic() + 6
            transform = None
            while time.monotonic() < deadline:
                require(process.poll() is None, "The TF probe publisher exited")
                message.header.stamp = node.get_clock().now().to_msg()
                publisher.publish(message)
                rclpy.spin_once(node, timeout_sec=0.06)
                try:
                    sample = buffer.lookup_transform("base_link", "tcp", Time())
                except TransformException:
                    continue
                if Time.from_msg(sample.header.stamp).nanoseconds >= threshold:
                    transform = sample.transform
                    break
            require(transform is not None, f"Did not receive fresh TCP TF for {angles_deg}")
            t, q = transform.translation, transform.rotation
            tf_position = np.array([t.x, t.y, t.z])
            tf_rotation = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
            axis_error = separation(fk[:3, 2], tf_rotation[:, 2])
            position_error = float(np.linalg.norm(fk[:3, 3] - tf_position))
            rotation_error = float(Rotation.from_matrix(fk[:3, :3].T @ tf_rotation).magnitude())
            require(position_error <= POSITION_TOL_M and max(axis_error, rotation_error) <= ANGLE_TOL_RAD,
                    f"POE and TF disagree at {angles_deg}: {position_error} m, {axis_error} rad")
            results.append({
                "joint_deg": angles_deg,
                "poe_tcp_m": fk[:3, 3].tolist(),
                "tf_tcp_m": tf_position.tolist(),
                "poe_tcp_z": fk[:3, 2].tolist(),
                "tf_tcp_z": tf_rotation[:, 2].tolist(),
                "position_error_m": position_error,
                "axis_error_rad": axis_error,
                "rotation_error_rad": rotation_error,
            })
        return results
    finally:
        process.terminate()
        process.wait(timeout=5)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--output", type=Path, default=PHASE / "data/model_verification.json")
    options = args.parse_args()
    model = load_robot_model(GEOMETRY)
    joint_audit, fixed_tcp = check_geometry(model)
    rclpy.init(args=["--ros-args", "-r", "/tf:=/phase8_verify/tf", "-r", "/tf_static:=/phase8_verify/tf_static"])
    node = rclpy.create_node("phase8_verify_models")
    try:
        check_moveit(node, joint_audit)
        samples = compare_tf(node, model, fixed_tcp)
        packages = {p: get_package_share_directory(p) for p in ("arm5dof_description", "arm5dof_moveit_config")}
        nodes = sorted({f"{ns.rstrip('/')}/{name}" for name, ns in node.get_node_names_and_namespaces()})
    finally:
        node.destroy_node()
        rclpy.shutdown()
    output = {
        "phase": "8.1", "status": "passed", "scope": "digital model with provisional limits",
        "ros_distro": os.environ.get("ROS_DISTRO"), "ros_domain_id": os.environ.get("ROS_DOMAIN_ID"),
        "packages": packages, "nodes": nodes, "base_frame": model.base_frame, "tf_root": "base_link",
        "tcp_frame": "tcp", "urdf_chain": LINKS, "tool_to_tcp_xyz_m": fixed_tcp[:3, 3].tolist(),
        "sha256": {str(p.relative_to(SOFTWARE)): sha256(p.read_bytes()).hexdigest() for p in (GEOMETRY, URDF, LIMITS)},
        "tolerances": {"position_m": POSITION_TOL_M, "angle_rad": ANGLE_TOL_RAD},
        "joints": joint_audit, "fk_samples": samples,
    }
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"PASS: {len(samples)} TCP poses, max error "
          f"{max(r['position_error_m'] for r in samples):.3e} m / "
          f"{max(r['axis_error_rad'] for r in samples):.3e} rad")
    print(options.output)


if __name__ == "__main__":
    main()
