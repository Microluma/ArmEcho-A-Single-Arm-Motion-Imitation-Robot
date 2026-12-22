"""Batch POE evaluation using the existing arm model's screw-axis data."""

from hashlib import sha256
from pathlib import Path
import json

import numpy as np

from arm5dof.model import load_robot_model
from arm5dof.se3 import skew

PHASE = Path(__file__).resolve().parents[1]
SOFTWARE = PHASE.parent


def audited_model():
    record = json.loads((PHASE / "data/model_verification.json").read_text())
    for filename, expected in record["sha256"].items():
        if sha256((SOFTWARE / filename).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"{filename} changed since the Phase 8.1 audit")
    robot = load_robot_model(SOFTWARE / "robot_geometry.yaml")
    fixed_tcp = np.eye(4)
    fixed_tcp[:3, 3] = record["tool_to_tcp_xyz_m"]
    return robot, fixed_tcp


def evaluate_batch(robot, tool_to_tcp, q, *, jacobian=False):
    """Evaluate TCP pose and optionally its spatial joint screw axes."""
    count = len(q)
    rotations = np.broadcast_to(np.eye(3), (count, 3, 3)).copy()
    translations = np.zeros((count, 3))
    omega, velocity = [], []
    for i, joint in enumerate(robot.joints):
        if jacobian:
            w = rotations @ joint.omega
            omega.append(w)
            velocity.append(rotations @ joint.v + np.cross(translations, w))
        theta = q[:, i, None, None]
        hat = skew(joint.omega)
        exp_r = np.eye(3) + np.sin(theta) * hat + (1 - np.cos(theta)) * (hat @ hat)
        translations += (rotations @ (joint.q - exp_r @ joint.q)[..., None])[..., 0]
        rotations = rotations @ exp_r

    home = robot.M @ tool_to_tcp
    position = translations + rotations @ home[:3, 3]
    rotation = rotations @ home[:3, :3]
    if jacobian:
        return position, rotation, np.stack(omega, axis=1), np.stack(velocity, axis=1)
    return position, rotation


def voxel_ids(points, size):
    return np.floor(points / size).astype(np.int32)


def plot_indices(count, limit):
    """Thin plots without aliasing the regular index structure of Sobol samples."""
    if count <= limit:
        return np.arange(count)
    return np.sort(np.random.default_rng(858).choice(count, size=limit, replace=False))
