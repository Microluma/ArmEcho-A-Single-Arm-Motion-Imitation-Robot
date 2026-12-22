"""Joint velocity/acceleration limits derived from the Damiao motor data (RT-06).

The YAML in ``config/joint_dynamics.yaml`` is the single source: motor ratings,
gear ratio, provenance fields and the per-joint acceleration assumption.
Output-side hard speed limits are derived as ``no_load_speed_rpm * 6`` deg/s
(1 rpm = 6 deg/s) and continuous speeds as ``rated_speed_rpm * 6`` deg/s, so
the numbers cannot drift from the motor table.

All values here are vendor-manual / CAD-inferred / assumed model values, NOT
measured on the physical robot.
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
VALID_SOURCES = ("datasheet", "assumption")
VALID_MOTOR_SOURCES = (
    "vendor_manual",
    "vendor_manual_plus_assumed_instance_mapping",
)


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
    rated_torque_nm: float
    peak_torque_nm: float
    rated_voltage_v: float
    rated_phase_current_a: float
    peak_phase_current_a: float
    source: str
    source_ref: str
    source_url: str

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
    mapping_source: str
    velocity_source: str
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


def _required_text(entry, key, label) -> str:
    text = str(entry.get(key, "") or "").strip()
    if not text:
        raise ValueError(f"{label} is missing required provenance field {key!r}")
    return text


def _provenance_source(entry, key, label, allowed) -> str:
    value = _required_text(entry, key, label)
    if value not in allowed:
        raise ValueError(f"{label}.{key} must be one of {list(allowed)}, got {value!r}")
    return value


def load_dynamics(path=None) -> DynamicsModel:
    path = Path(default_dynamics_path() if path is None else path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data.get("schema") != SCHEMA:
        raise ValueError(f"unexpected dynamics schema {data.get('schema')!r} (want {SCHEMA})")
    if tuple(data.get("joint_order", ())) != JOINT_ORDER:
        raise ValueError(f"joint_order must be {list(JOINT_ORDER)}")
    motors = {}
    for name, entry in data.get("motors", {}).items():
        label = f"motors.{name}"
        motors[name] = MotorSpec(
            name=name,
            gear_ratio=_positive(entry["gear_ratio"], f"{label}.gear_ratio"),
            pole_pairs=int(_positive(entry["pole_pairs"], f"{label}.pole_pairs")),
            rated_speed_rpm=_positive(entry["rated_speed_rpm"], f"{label}.rated_speed_rpm"),
            no_load_speed_rpm=_positive(entry["no_load_speed_rpm"], f"{label}.no_load_speed_rpm"),
            rated_torque_nm=_positive(entry["rated_torque_nm"], f"{label}.rated_torque_nm"),
            peak_torque_nm=_positive(entry["peak_torque_nm"], f"{label}.peak_torque_nm"),
            rated_voltage_v=_positive(entry["rated_voltage_v"], f"{label}.rated_voltage_v"),
            rated_phase_current_a=_positive(entry["rated_phase_current_a"],
                                            f"{label}.rated_phase_current_a"),
            peak_phase_current_a=_positive(entry["peak_phase_current_a"],
                                           f"{label}.peak_phase_current_a"),
            source=_provenance_source(entry, "source", label, VALID_MOTOR_SOURCES),
            source_ref=_required_text(entry, "source_ref", label),
            source_url=_required_text(entry, "source_url", label),
        )
    if tuple(data.get("joints", {})) != JOINT_ORDER:
        raise ValueError(f"joints must list {list(JOINT_ORDER)} in order")
    joints = {}
    for joint_name in JOINT_ORDER:
        entry = data["joints"][joint_name]
        label = f"joints.{joint_name}"
        motor_name = entry["motor"]
        if motor_name not in motors:
            raise ValueError(f"{joint_name} references unknown motor {motor_name!r}")
        motor = motors[motor_name]
        joints[joint_name] = JointDynamics(
            joint=joint_name,
            motor=motor_name,
            motor_instance=_required_text(entry, "motor_instance", label),
            output_link=_required_text(entry, "output_link", label),
            mapping_source=_required_text(entry, "mapping_source", label),
            velocity_source=_provenance_source(entry, "velocity_source", label, VALID_SOURCES),
            velocity_limit_deg_s=motor.no_load_velocity_deg_s,
            continuous_velocity_deg_s=motor.continuous_velocity_deg_s,
            acceleration_limit_deg_s2=_positive(entry["acceleration_limit_deg_s2"],
                                                f"{label}.acceleration_limit_deg_s2"),
            acceleration_source=_provenance_source(entry, "acceleration_source", label,
                                                   VALID_SOURCES),
        )
    return DynamicsModel(schema=SCHEMA, joints=joints, motors=motors)
