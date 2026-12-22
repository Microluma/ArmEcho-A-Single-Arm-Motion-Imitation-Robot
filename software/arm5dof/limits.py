"""Load joint limits and motion constraints from config/limits.yaml.

This module is the single reader for the Phase B2 constraint configuration.
The YAML keeps every quantity with an explicit provenance class
(``cad_measured`` / ``derived`` / ``assumption``) so placeholder values cannot
silently pass as measured data.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

DEFAULT_LIMITS_PATH = Path(__file__).resolve().parents[1] / "config" / "limits.yaml"
PROVENANCE_CLASSES = ("cad_measured", "derived", "assumption")
SCHEMA = "arm5dof.limits/1"
DEFAULT_PROFILES = ("urdf", "simulation", "geometric")


def default_limits_path() -> Path:
    """Return the limits file, allowing ARM5DOF_LIMITS to override it."""
    override = os.environ.get("ARM5DOF_LIMITS")
    return Path(override).expanduser() if override else DEFAULT_LIMITS_PATH


@dataclass(frozen=True)
class Quantity:
    """A scalar constraint value with its provenance."""

    value: float
    source: str
    note: str


@dataclass(frozen=True)
class JointLimit:
    joint: str
    lower: Quantity
    upper: Quantity
    velocity: Quantity | None = None
    effort: Quantity | None = None
    acceleration: Quantity | None = None

    def bounds_rad(self, angle_unit: str) -> tuple[float, float]:
        return (
            _to_rad(self.lower.value, angle_unit),
            _to_rad(self.upper.value, angle_unit),
        )


def _to_rad(value: float, angle_unit: str) -> float:
    if angle_unit == "rad":
        return value
    if angle_unit == "deg":
        return math.radians(value)
    raise ValueError(f"unsupported angle unit: {angle_unit!r}")


def _from_rad(value: float, angle_unit: str) -> float:
    if angle_unit == "rad":
        return value
    if angle_unit == "deg":
        return math.degrees(value)
    raise ValueError(f"unsupported angle unit: {angle_unit!r}")


def _parse_quantity(raw: Any, where: str) -> Quantity:
    if not isinstance(raw, dict) or "value" not in raw:
        raise ValueError(f"{where} must be a mapping with value/source/note")
    value = raw["value"]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where}.value must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{where}.value must be finite, got {value!r}")
    source = raw.get("source")
    if source not in PROVENANCE_CLASSES:
        raise ValueError(
            f"{where}.source must be one of {PROVENANCE_CLASSES}, got {source!r}"
        )
    note = raw.get("note")
    if not isinstance(note, str) or not note.strip():
        raise ValueError(f"{where}.note must be a non-empty string")
    return Quantity(value=number, source=str(source), note=note.strip())


def _parse_joint(name: str, raw: Any, where: str) -> JointLimit:
    if not isinstance(raw, dict):
        raise ValueError(f"{where} must be a mapping")
    required = ("lower", "upper")
    for key in required:
        if key not in raw:
            raise ValueError(f"{where} is missing {key}")
    fields: dict[str, Quantity | None] = {
        "lower": _parse_quantity(raw["lower"], f"{where}.lower"),
        "upper": _parse_quantity(raw["upper"], f"{where}.upper"),
    }
    for key in ("velocity", "effort", "acceleration"):
        fields[key] = (
            _parse_quantity(raw[key], f"{where}.{key}") if key in raw else None
        )
    limit = JointLimit(joint=name, **fields)
    if limit.lower.value >= limit.upper.value:
        raise ValueError(f"{where}: lower must be below upper")
    return limit


class Profile:
    """One named constraint profile (urdf / simulation / geometric)."""

    def __init__(
        self,
        name: str,
        description: str,
        units: dict[str, str],
        joints: dict[str, JointLimit],
        *,
        extra: dict[str, Any] | None = None,
    ) -> None:
        self.name = name
        self.description = description
        self.units = units
        self.joints = joints
        self.extra = extra or {}

    @property
    def angle_unit(self) -> str:
        return str(self.units.get("angle", "rad"))

    @property
    def joint_names(self) -> tuple[str, ...]:
        return tuple(self.joints)

    def bounds_array(self, unit: str = "rad") -> np.ndarray:
        """Return an (n, 2) array of [lower, upper] in rad or deg."""
        if unit not in ("rad", "deg"):
            raise ValueError(f"unit must be 'rad' or 'deg', got {unit!r}")
        rows = []
        for name, limit in self.joints.items():
            lower, upper = limit.bounds_rad(self.angle_unit)
            rows.append(
                [
                    _from_rad(lower, unit),
                    _from_rad(upper, unit),
                ]
            )
        return np.asarray(rows, dtype=float)

    def bounds_rad(self) -> tuple[np.ndarray, np.ndarray]:
        bounds = self.bounds_array("rad")
        return bounds[:, 0], bounds[:, 1]

    def bounds_deg(self) -> tuple[np.ndarray, np.ndarray]:
        bounds = self.bounds_array("deg")
        return bounds[:, 0], bounds[:, 1]


class LimitsConfig:
    """Parsed config/limits.yaml with provenance validation."""

    def __init__(self, path: Path, raw: dict[str, Any]) -> None:
        self.path = path
        self.raw = raw
        self.schema = raw.get("schema")
        if self.schema != SCHEMA:
            raise ValueError(
                f"{path}: expected schema {SCHEMA!r}, got {self.schema!r}"
            )
        joint_order = raw.get("joint_order")
        if not isinstance(joint_order, list) or not joint_order:
            raise ValueError(f"{path}: joint_order must be a non-empty list")
        if len(set(joint_order)) != len(joint_order):
            raise ValueError(f"{path}: joint_order contains duplicates")
        self.joint_order = tuple(str(name) for name in joint_order)
        self.safety_margin = _parse_quantity(
            raw.get("safety_margin_deg"), "safety_margin_deg"
        )
        self._profiles: dict[str, Profile] = {}
        profiles = raw.get("profiles")
        if not isinstance(profiles, dict):
            raise ValueError(f"{path}: profiles must be a mapping")
        for name in DEFAULT_PROFILES:
            if name not in profiles:
                raise ValueError(f"{path}: missing required profile {name!r}")
        for name, entry in profiles.items():
            self._profiles[str(name)] = self._parse_profile(str(name), entry)

    def _parse_profile(self, name: str, entry: Any) -> Profile:
        where = f"profiles.{name}"
        if not isinstance(entry, dict):
            raise ValueError(f"{self.path}: {where} must be a mapping")
        units = entry.get("units") or {}
        if not isinstance(units, dict):
            raise ValueError(f"{self.path}: {where}.units must be a mapping")
        if name == "geometric":
            return self._parse_geometric_profile(name, entry, units)
        joints_raw = entry.get("joints")
        if not isinstance(joints_raw, dict):
            raise ValueError(f"{self.path}: {where}.joints must be a mapping")
        joints: dict[str, JointLimit] = {}
        for joint in self.joint_order:
            if joint not in joints_raw:
                raise ValueError(f"{self.path}: {where} is missing joint {joint}")
            joints[joint] = _parse_joint(
                joint, joints_raw[joint], f"{where}.joints.{joint}"
            )
        expected = REQUIRED_FIELDS.get(name, ())
        for joint, limit in joints.items():
            for field in expected:
                if getattr(limit, field) is None:
                    raise ValueError(
                        f"{self.path}: {where}.joints.{joint} is missing {field}"
                    )
        return Profile(
            name,
            str(entry.get("description", "")),
            {str(k): str(v) for k, v in units.items()},
            joints,
        )

    def _parse_geometric_profile(
        self, name: str, entry: dict[str, Any], units: dict[str, Any]
    ) -> Profile:
        where = f"profiles.{name}"
        prescan = entry.get("prescan_boundaries")
        if not isinstance(prescan, dict) or not isinstance(prescan.get("joints"), dict):
            raise ValueError(
                f"{self.path}: {where}.prescan_boundaries.joints must be a mapping"
            )
        if units.get("angle") != "deg":
            raise ValueError(
                f"{self.path}: {where}.units.angle must be 'deg' for the "
                "prescan-minus-margin derivation"
            )
        joints_raw = prescan["joints"]
        margin = self.safety_margin
        joints: dict[str, JointLimit] = {}
        for joint in self.joint_order:
            if joint not in joints_raw:
                raise ValueError(
                    f"{self.path}: {where}.prescan_boundaries is missing joint {joint}"
                )
            raw = joints_raw[joint]
            if not isinstance(raw, dict):
                raise ValueError(
                    f"{self.path}: {where}.prescan_boundaries.{joint} must be a mapping"
                )
            lower_raw = _parse_quantity(
                raw.get("lower"), f"{where}.prescan_boundaries.{joint}.lower"
            )
            upper_raw = _parse_quantity(
                raw.get("upper"), f"{where}.prescan_boundaries.{joint}.upper"
            )
            lower = Quantity(
                value=round(lower_raw.value + margin.value, 9),
                source="derived",
                note=(
                    f"{lower_raw.note} Derived as prescan lower + "
                    f"{margin.value:g} deg safety margin (margin source: "
                    f"{margin.source})."
                ),
            )
            upper = Quantity(
                value=round(upper_raw.value - margin.value, 9),
                source="derived",
                note=(
                    f"{upper_raw.note} Derived as prescan upper - "
                    f"{margin.value:g} deg safety margin (margin source: "
                    f"{margin.source})."
                ),
            )
            limit = JointLimit(joint=joint, lower=lower, upper=upper)
            if limit.lower.value >= limit.upper.value:
                raise ValueError(
                    f"{self.path}: {where}.{joint}: derived lower >= upper"
                )
            joints[joint] = limit
        return Profile(
            name,
            str(entry.get("description", "")),
            {str(k): str(v) for k, v in units.items()},
            joints,
            extra={"prescan_reference": entry.get("prescan_reference")},
        )

    def profile(self, name: str) -> Profile:
        try:
            return self._profiles[name]
        except KeyError:
            raise ValueError(
                f"unknown limits profile {name!r}; available: "
                f"{', '.join(sorted(self._profiles))}"
            ) from None

    @property
    def profiles(self) -> tuple[str, ...]:
        return tuple(self._profiles)


REQUIRED_FIELDS: dict[str, tuple[str, ...]] = {
    "urdf": ("lower", "upper", "effort", "velocity"),
    "simulation": ("lower", "upper", "velocity", "acceleration"),
    "geometric": ("lower", "upper"),
}


def load_limits(path: str | Path | None = None) -> LimitsConfig:
    limits_path = Path(path).expanduser() if path is not None else default_limits_path()
    with limits_path.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict):
        raise ValueError(f"{limits_path} does not contain a mapping")
    return LimitsConfig(limits_path, raw)


def simulation_bounds_rad(path: str | Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    return load_limits(path).profile("simulation").bounds_rad()


def simulation_bounds_array(path: str | Path | None = None) -> np.ndarray:
    """Return the simulation profile as an (n, 2) [lower, upper] rad array."""
    return load_limits(path).profile("simulation").bounds_array("rad")


def geometric_limits_deg(path: str | Path | None = None) -> np.ndarray:
    return load_limits(path).profile("geometric").bounds_array("deg")
