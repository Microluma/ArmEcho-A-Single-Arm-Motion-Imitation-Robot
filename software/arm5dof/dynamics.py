"""Joint velocity/acceleration limits derived from the Damiao motor data (RT-06).

The YAML in ``config/joint_dynamics.yaml`` is the single source: motor ratings,
gear ratio and the per-joint acceleration assumption.  Output-side hard speed
limits are derived as ``no_load_speed_rpm * 6`` deg/s (1 rpm = 6 deg/s) and
continuous speeds as ``rated_speed_rpm * 6`` deg/s, so the numbers cannot
drift from the motor table.

All values here are model/vendor-derived, NOT measured on the physical robot.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

DEFAULT_DYNAMICS_PATH = Path(__file__).resolve().parents[1] / "config" / "joint_dynamics.yaml"
SCHEMA = "arm5dof.dynamics/1"
JOINT_ORDER = ("J1", "J2", "J3", "J4", "J5")
RPM_TO_DEG_S = 6.0


def default_dynamics_path() -> Path:
    override = os.environ.get("ARM5DOF_DYNAMICS")
    return Path(override).expanduser() if override else DEFAULT_DYNAMICS_PATH


@dataclass(frozen=True)
class MotorSpec:
    name: str
    gear_ratio: float
    pole_pairs: int
    rated_speed_rpm: float
    no_load_speed_rpm: float
    source: str

    @property
    def continuous_velocity_deg_s(self) -> float:
        return self.rated_speed_rpm * RPM_TO_DEG_S

    @property
    def no_load_velocity_deg_s(self) -> float:
        return self.no_load_speed_rpm * RPM_TO_DEG_S


@dataclass(frozen=True)
class JointDynamics:
    joint: str
    motor: str
    motor_instance: str
    output_link: str
    velocity_limit_deg_s: float
    continuous_velocity_deg_s: float
    acceleration_limit_deg_s2: float
    acceleration_source: str


@dataclass(frozen=True)
class DynamicsModel:
    schema: str
    joints: dict[str, JointDynamics]
    motors: dict[str, MotorSpec]

    def velocity_limits_deg_s(self) -> np.ndarray:
        return np.array([self.joints[j].velocity_limit_deg_s for j in JOINT_ORDER])

    def continuous_velocity_limits_deg_s(self) -> np.ndarray:
        return np.array([self.joints[j].continuous_velocity_deg_s for j in JOINT_ORDER])

    def acceleration_limits_deg_s2(self) -> np.ndarray:
        return np.array([self.joints[j].acceleration_limit_deg_s2 for j in JOINT_ORDER])


def _positive(value, label) -> float:
    number = float(value)
    if not np.isfinite(number) or number <= 0.0:
        raise ValueError(f"{label} must be a positive finite number, got {value!r}")
    return number


def load_dynamics(path=None) -> DynamicsModel:
    path = Path(default_dynamics_path() if path is None else path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data.get("schema") != SCHEMA:
        raise ValueError(f"unexpected dynamics schema {data.get('schema')!r} (want {SCHEMA})")
    if tuple(data.get("joint_order", ())) != JOINT_ORDER:
        raise ValueError(f"joint_order must be {list(JOINT_ORDER)}")
    motors = {}
    for name, entry in data.get("motors", {}).items():
        motors[name] = MotorSpec(
            name=name,
            gear_ratio=_positive(entry["gear_ratio"], f"{name}.gear_ratio"),
            pole_pairs=int(_positive(entry["pole_pairs"], f"{name}.pole_pairs")),
            rated_speed_rpm=_positive(entry["rated_speed_rpm"], f"{name}.rated_speed_rpm"),
            no_load_speed_rpm=_positive(entry["no_load_speed_rpm"], f"{name}.no_load_speed_rpm"),
            source=str(entry.get("source", "")),
        )
    if tuple(data.get("joints", {})) != JOINT_ORDER:
        raise ValueError(f"joints must list {list(JOINT_ORDER)} in order")
    joints = {}
    for joint_name in JOINT_ORDER:
        entry = data["joints"][joint_name]
        motor_name = entry["motor"]
        if motor_name not in motors:
            raise ValueError(f"{joint_name} references unknown motor {motor_name!r}")
        motor = motors[motor_name]
        joints[joint_name] = JointDynamics(
            joint=joint_name,
            motor=motor_name,
            motor_instance=str(entry.get("motor_instance", "")),
            output_link=str(entry.get("output_link", "")),
            velocity_limit_deg_s=motor.no_load_velocity_deg_s,
            continuous_velocity_deg_s=motor.continuous_velocity_deg_s,
            acceleration_limit_deg_s2=_positive(entry["acceleration_limit_deg_s2"],
                                                f"{joint_name}.acceleration_limit_deg_s2"),
            acceleration_source=str(entry.get("acceleration_source", "")),
        )
    return DynamicsModel(schema=SCHEMA, joints=joints, motors=motors)
