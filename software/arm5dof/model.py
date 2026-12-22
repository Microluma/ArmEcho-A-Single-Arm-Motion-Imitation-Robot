"""Load the raw POE geometry and build the derived screw axes and home pose."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# software/arm5dof/model.py -> software/robot_geometry.yaml
DEFAULT_GEOMETRY_PATH = Path(__file__).resolve().parents[1] / "robot_geometry.yaml"


def default_geometry_path() -> Path:
    """Return the geometry file, allowing ARM5DOF_GEOMETRY to override it."""
    override = os.environ.get("ARM5DOF_GEOMETRY")
    return Path(override).expanduser() if override else DEFAULT_GEOMETRY_PATH


def load_yaml(path: str | Path | None = None) -> dict[str, Any]:
    geometry_path = Path(path).expanduser() if path is not None else default_geometry_path()
    with geometry_path.open("r", encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict) or "robot" not in data:
        raise ValueError(f"{geometry_path} does not contain a 'robot' section")
    return data


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm < 1e-12:
        raise ValueError("degenerate vector while building a joint frame")
    return vector / norm


@dataclass(frozen=True)
class Joint:
    """One revolute joint with its spatial screw axis in the base frame."""

    name: str
    axis_name: str
    q: np.ndarray          # point on the axis, metres, in the base frame
    direction_point: np.ndarray  # second point on the axis, metres
    omega: np.ndarray      # unit axis direction, base frame
    v: np.ndarray          # linear screw component -omega x q, metres

    @property
    def screw(self) -> np.ndarray:
        return np.concatenate((self.omega, self.v))


@dataclass
class RobotModel:
    """POE robot model derived from robot_geometry.yaml."""

    name: str
    dof: int
    joint_type: str
    base_frame: str
    tool_frame: str
    joints: tuple[Joint, ...]
    joint_direction_sign: np.ndarray
    home: np.ndarray
    tool_origin: np.ndarray
    tool_x: np.ndarray
    tool_y: np.ndarray
    tool_z: np.ndarray
    tool_T: np.ndarray
    raw: dict[str, Any]

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "RobotModel":
        return cls.from_dict(load_yaml(path))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RobotModel":
        robot = data["robot"]
        dof = int(robot["dof"])
        joint_entries = robot.get("joints", {})
        if len(joint_entries) != dof:
            raise ValueError(
                f"expected {dof} joints, found {len(joint_entries)} in the YAML"
            )

        joints: list[Joint] = []
        for name, entry in joint_entries.items():
            q = np.asarray(entry["q_mm"], dtype=float) / 1000.0
            direction_point = (
                np.asarray(entry["direction_point_mm"], dtype=float) / 1000.0
            )
            omega = _unit(direction_point - q)
            v = -np.cross(omega, q)
            joints.append(
                Joint(
                    name=str(name),
                    axis_name=str(entry.get("axis", "")),
                    q=q,
                    direction_point=direction_point,
                    omega=omega,
                    v=v,
                )
            )

        tool = robot["tool"]
        origin = np.asarray(tool["origin_mm"], dtype=float) / 1000.0
        x_reference = np.asarray(tool["x_reference_mm"], dtype=float) / 1000.0
        z_reference = np.asarray(tool["z_reference_mm"], dtype=float) / 1000.0
        orthogonalization = tool.get("orthogonalization", "preserve_z_project_x")
        if orthogonalization != "preserve_z_project_x":
            raise ValueError(
                f"unsupported tool.orthogonalization: {orthogonalization!r}"
            )

        z = _unit(z_reference - origin)
        x_raw = _unit(x_reference - origin)
        x = x_raw - np.dot(x_raw, z) * z
        x = _unit(x)
        y = np.cross(z, x)
        rotation = np.column_stack((x, y, z))
        transform = np.eye(4)
        transform[:3, :3] = rotation
        transform[:3, 3] = origin

        sign = np.asarray(robot.get("joint_direction_sign", np.ones(dof)), dtype=float)
        if sign.shape != (dof,):
            raise ValueError(
                f"joint_direction_sign must have shape ({dof},), got {sign.shape}"
            )

        home = np.asarray(
            robot.get("home_configuration", {}).get("joint_angles", np.zeros(dof)),
            dtype=float,
        )
        if home.shape != (dof,):
            raise ValueError(f"home joint_angles must have shape ({dof},), got {home.shape}")

        return cls(
            name=str(robot.get("name", "robot")),
            dof=dof,
            joint_type=str(robot.get("joint_type", "revolute")),
            base_frame=str(robot["frames"]["base"]),
            tool_frame=str(robot["frames"]["tool"]),
            joints=tuple(joints),
            joint_direction_sign=sign,
            home=home,
            tool_origin=origin,
            tool_x=x,
            tool_y=y,
            tool_z=z,
            tool_T=transform,
            raw=robot,
        )

    @property
    def joint_names(self) -> tuple[str, ...]:
        return tuple(joint.name for joint in self.joints)

    @property
    def axis_names(self) -> tuple[str, ...]:
        return tuple(joint.axis_name for joint in self.joints)

    @property
    def slist(self) -> np.ndarray:
        """6xn space screw-axis matrix; each column is one joint."""
        return np.column_stack([joint.screw for joint in self.joints])

    @property
    def M(self) -> np.ndarray:
        """4x4 zero-configuration transform from base to tool frame."""
        return self.tool_T.copy()

    @property
    def axis_distance_to_origin(self) -> np.ndarray:
        """Perpendicular distance from the base origin to each joint axis."""
        return np.linalg.norm(self.slist[3:, :], axis=0)

    def motor_angles_to_model(self, motor_angles: np.ndarray) -> np.ndarray:
        """Map raw motor/encoder angles to model joint angles."""
        angles = np.asarray(motor_angles, dtype=float)
        if angles.shape != (self.dof,):
            raise ValueError(f"expected shape ({self.dof},), got {angles.shape}")
        return self.joint_direction_sign * angles

    def model_angles_to_motor(self, model_angles: np.ndarray) -> np.ndarray:
        """Map model joint angles to raw motor/encoder angles."""
        angles = np.asarray(model_angles, dtype=float)
        if angles.shape != (self.dof,):
            raise ValueError(f"expected shape ({self.dof},), got {angles.shape}")
        return angles / self.joint_direction_sign


def load_robot_model(path: str | Path | None = None) -> RobotModel:
    return RobotModel.from_yaml(path)
