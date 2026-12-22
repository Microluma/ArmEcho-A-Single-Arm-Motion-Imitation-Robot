"""Generate the kinematic URDF from the POE geometry.

The URDF uses a clean serial chain:

    base_link --J1--> link1 --J2--> link2 --J3--> link3
        --J4--> link4 --J5--> link5 --fixed--> tool0

``base_link`` is located at the ``CS_SHOULDER_J1`` frame and ``tool0`` is the
fixed ``CS_TOOL`` frame.

Joint frames are placed at the kinematic centres implied by the axes
(shoulder centre P1, elbow centre P3, wrist/tool origin Q5_POINT), not at the
raw q_i measurement points.  Any point on a joint axis defines the same screw
axis, so this frame choice preserves the POE kinematics exactly.

CAD meshes and a fixed TCP can be added without changing the POE link frames.
Collision geometry, inertials, real joint limits and hardware signs are
left for later stages.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING
from xml.sax.saxutils import quoteattr

import numpy as np

from .limits import LimitsConfig, load_limits
from .se3 import rpy_from_rotation, se3_inv

if TYPE_CHECKING:
    from .model import RobotModel

_UPPER_ARM_RADIUS = 0.020
_FOREARM_RADIUS = 0.018
_JOINT_MARKER_RADIUS = 0.024
_MESH_COLORS = (
    "0.47 0.56 0.64 1",
    "0.24 0.48 0.80 1",
    "0.12 0.62 0.56 1",
    "0.85 0.52 0.22 1",
    "0.51 0.38 0.73 1",
    "0.73 0.30 0.41 1",
)


@dataclass(frozen=True)
class _Frame:
    origin: np.ndarray      # p, shape (3,)
    rotation: np.ndarray    # R, shape (3, 3)

    @property
    def transform(self) -> np.ndarray:
        transform = np.eye(4)
        transform[:3, :3] = self.rotation
        transform[:3, 3] = self.origin
        return transform


def _unit(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=float).reshape(3)
    norm = float(np.linalg.norm(vector))
    if norm < 1e-12:
        raise ValueError("degenerate vector while building the URDF")
    return vector / norm


def _closest_points_on_lines(
    q1: np.ndarray,
    omega1: np.ndarray,
    q2: np.ndarray,
    omega2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Closest pair of points between two non-parallel axis lines."""
    q1 = np.asarray(q1, dtype=float).reshape(3)
    q2 = np.asarray(q2, dtype=float).reshape(3)
    w1 = _unit(omega1)
    w2 = _unit(omega2)
    a = float(np.dot(w1, w2))
    denominator = 1.0 - a * a
    if abs(denominator) < 1e-12:
        # Parallel axes: project the base origin onto each line instead.
        p1 = q1 - float(np.dot(q1, w1)) * w1
        p2 = q2 - float(np.dot(q2, w2)) * w2
        return p1, p2
    delta = q1 - q2
    b1 = float(np.dot(w1, delta))
    b2 = float(np.dot(w2, delta))
    s = (a * b2 - b1) / denominator
    t = (b2 - a * b1) / denominator
    return q1 + s * w1, q2 + t * w2


def _frame_rotation(axis: np.ndarray, reference_x: np.ndarray) -> np.ndarray:
    """Build a right-handed frame whose local z is ``axis``.

    The local x is the projection of ``reference_x`` onto the plane normal to
    the axis.  If that projection is degenerate, base +Y is used instead.
    """
    z = _unit(axis)
    reference_x = np.asarray(reference_x, dtype=float).reshape(3)
    x = reference_x - float(np.dot(reference_x, z)) * z
    if float(np.linalg.norm(x)) < 1e-9:
        fallback = np.array([0.0, 1.0, 0.0])
        x = fallback - float(np.dot(fallback, z)) * z
    x = _unit(x)
    y = np.cross(z, x)
    return np.column_stack((x, y, z))


def _fmt(values: np.ndarray) -> str:
    return " ".join(f"{float(value):.12g}" for value in np.asarray(values).reshape(-1))


def _origin_xyz_rpy(transform: np.ndarray) -> str:
    xyz = transform[:3, 3]
    roll, pitch, yaw = rpy_from_rotation(transform[:3, :3])
    return (
        f'<origin xyz="{_fmt(xyz)}" rpy="{_fmt(np.array([roll, pitch, yaw]))}"/>'
    )


def _visual_origin(link_frame: _Frame, start_base: np.ndarray, end_base: np.ndarray) -> np.ndarray:
    """Centre/orientation of a cylinder between two base-frame points."""
    start_local = link_frame.rotation.T @ (np.asarray(start_base) - link_frame.origin)
    end_local = link_frame.rotation.T @ (np.asarray(end_base) - link_frame.origin)
    delta = end_local - start_local
    length = float(np.linalg.norm(delta))
    if length < 1e-9:
        raise ValueError("cannot create a zero-length link visual")
    z = delta / length
    reference_x = np.array([1.0, 0.0, 0.0])
    if abs(float(np.dot(reference_x, z))) > 0.99:
        reference_x = np.array([0.0, 1.0, 0.0])
    x = reference_x - float(np.dot(reference_x, z)) * z
    x = _unit(x)
    y = np.cross(z, x)
    visual = np.eye(4)
    visual[:3, :3] = np.column_stack((x, y, z))
    visual[:3, 3] = start_local + 0.5 * delta
    return visual


def _visual_element(
    geometry: str,
    visual_transform: np.ndarray,
    *,
    material: str,
) -> str:
    return (
        "    <visual>\n"
        f"      {_origin_xyz_rpy(visual_transform)}\n"
        f"      <geometry>{geometry}</geometry>\n"
        f"      <material name={quoteattr(material)}/>\n"
        f"    </visual>"
    )


def _sphere_marker(link_frame: _Frame) -> str:
    del link_frame
    return _visual_element(
        f'<sphere radius="{_JOINT_MARKER_RADIUS:.6g}"/>',
        np.eye(4),
        material="joint_marker",
    )


def _cylinder_visual(
    link_frame: _Frame,
    start_base: np.ndarray,
    end_base: np.ndarray,
    radius: float,
    material: str,
) -> str:
    visual_transform = _visual_origin(link_frame, start_base, end_base)
    length = float(np.linalg.norm(np.asarray(end_base) - np.asarray(start_base)))
    return _visual_element(
        f'<cylinder radius="{radius:.6g}" length="{length:.12g}"/>',
        visual_transform,
        material=material,
    )


def urdf_frames(model: "RobotModel") -> dict[str, _Frame]:
    """Return the zero-configuration link frames used by the URDF."""
    base_origin = np.zeros(3)
    base_x = np.array([1.0, 0.0, 0.0])

    # The elbow is where J3 and J4 nearly meet.  The raw CAD numbers leave a
    # ~2 micrometre gap, so use one exact point on each axis rather than a
    # single shared point.  This keeps the URDF axes identical to the POE axes.
    p3_j3, p3_j4 = _closest_points_on_lines(
        model.joints[2].q,
        model.joints[2].omega,
        model.joints[3].q,
        model.joints[3].omega,
    )

    rotations = {
        model.joint_names[0]: _frame_rotation(model.joints[0].omega, base_x),
        model.joint_names[1]: _frame_rotation(model.joints[1].omega, base_x),
        model.joint_names[2]: _frame_rotation(model.joints[2].omega, base_x),
        model.joint_names[3]: _frame_rotation(model.joints[3].omega, base_x),
        # The last frame is exactly the supplied tool frame, so z = J5 and
        # P5 = M.  This makes the URDF zero pose equal to M.
        model.joint_names[4]: model.tool_T[:3, :3].copy(),
    }

    return {
        "P0": _Frame(base_origin, np.eye(3)),
        "P1": _Frame(base_origin, rotations[model.joint_names[0]]),
        "P2": _Frame(base_origin, rotations[model.joint_names[1]]),
        "P3": _Frame(p3_j3, rotations[model.joint_names[2]]),
        "P4": _Frame(p3_j4, rotations[model.joint_names[3]]),
        "P5": _Frame(model.tool_T[:3, 3].copy(), rotations[model.joint_names[4]]),
    }


def _joint_origin(parent: _Frame, child: _Frame) -> np.ndarray:
    return se3_inv(parent.transform) @ child.transform


def generate_urdf(
    model: "RobotModel",
    *,
    placeholders: bool = True,
    meshes: Mapping[str, str] | None = None,
    collision_meshes: Mapping[str, str] | None = None,
    tcp_base_m: Sequence[float] | None = None,
    lower_limit: float | None = None,
    upper_limit: float | None = None,
    effort: float | None = None,
    velocity: float | None = None,
    limits_profile: str = "urdf",
    limits_config: LimitsConfig | None = None,
) -> str:
    """Render the URDF XML for ``model``.

    Visual/collision mesh vertices and the optional TCP are in the shoulder frame
    at zero pose, in metres. The TCP inherits the orientation of tool0.
    Per-joint lower/upper limits, effort and velocity default to the ``urdf``
    profile of config/limits.yaml, whose values are explicitly marked as
    uncalibrated assumptions. Passing a scalar override applies it to every
    joint.
    """
    frames = urdf_frames(model)
    if limits_config is None:
        limits_config = load_limits()
    profile = limits_config.profile(limits_profile)
    profile_bounds = profile.bounds_array("rad")
    joint_limits: list[tuple[float, float, float, float]] = []
    for index, joint_name in enumerate(model.joint_names):
        if joint_name not in profile.joints:
            raise ValueError(
                f"limits profile {limits_profile!r} has no entry for {joint_name}"
            )
        entry = profile.joints[joint_name]
        lower = float(profile_bounds[index, 0]) if lower_limit is None else lower_limit
        upper = float(profile_bounds[index, 1]) if upper_limit is None else upper_limit
        if effort is None:
            if entry.effort is None:
                raise ValueError(
                    f"limits profile {limits_profile!r} has no effort for {joint_name}"
                )
            effort_value = entry.effort.value
        else:
            effort_value = effort
        if velocity is None:
            if entry.velocity is None:
                raise ValueError(
                    f"limits profile {limits_profile!r} has no velocity for {joint_name}"
                )
            velocity_value = entry.velocity.value
        else:
            velocity_value = velocity
        joint_limits.append((lower, upper, effort_value, velocity_value))
    link_after_joint = ["link1", "link2", "link3", "link4", "link5"]
    parent_link = ["base_link", "link1", "link2", "link3", "link4"]
    joint_names = list(model.joint_names)

    # Fixed kinematic origins. P_i is the zero pose of the frame after joint i.
    frame_keys = ["P1", "P2", "P3", "P4", "P5"]
    origins = [
        _joint_origin(frames["P0"], frames[frame_keys[0]]),
        _joint_origin(frames["P1"], frames[frame_keys[1]]),
        _joint_origin(frames["P2"], frames[frame_keys[2]]),
        _joint_origin(frames["P3"], frames[frame_keys[3]]),
        _joint_origin(frames["P4"], frames[frame_keys[4]]),
    ]

    lines: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            "<!-- Generated from robot_geometry.yaml by "
            "tools/generate_urdf.py. DO NOT EDIT BY HAND. -->"
        ),
        (
            "<!-- Root link base_link = CS_SHOULDER_J1 (shoulder centre); "
            "tip link tool0 = CS_TOOL. -->"
        ),
        (
            "<!-- Joint limits, effort and velocity: config/limits.yaml profile "
            "'urdf' (source: assumption; PLACEHOLDERS until measured values are "
            "available). -->"
        ),
        f'<robot name={quoteattr(model.name)}>',
        "",
        "  <material name=\"joint_marker\"><color rgba=\"1.0 0.55 0.05 1.0\"/></material>",
        "  <material name=\"upper_arm\"><color rgba=\"0.20 0.40 0.90 1.0\"/></material>",
        "  <material name=\"forearm\"><color rgba=\"0.20 0.70 0.30 1.0\"/></material>",
        "",
    ]

    # All CAD meshes use the same zero-pose shoulder coordinates. Each
    # visual origin expresses that coordinate system in its moving link.
    rigid_links = ["base_link", *link_after_joint]
    link_names = [*rigid_links, "tool0"]
    if tcp_base_m is not None:
        link_names.append("tcp")
    visual_by_link: dict[str, list[str]] = {name: [] for name in link_names}
    if meshes is not None:
        if set(meshes) != set(rigid_links):
            raise ValueError("CAD visual meshes must cover the six rigid links")
        for index, name in enumerate(rigid_links):
            material = f"cad_{name}"
            lines.append(
                f'  <material name="{material}"><color rgba="{_MESH_COLORS[index]}"/></material>'
            )
            visual_by_link[name].append(
                _visual_element(
                    f'<mesh filename={quoteattr(meshes[name])} scale="1 1 1"/>',
                    se3_inv(frames[f"P{index}"].transform),
                    material=material,
                )
            )
        lines.append("")
    elif placeholders:
        visual_by_link["link1"].append(_sphere_marker(frames["P1"]))
        visual_by_link["link2"].append(
            _cylinder_visual(
                frames["P2"],
                frames["P2"].origin,
                frames["P3"].origin,
                _UPPER_ARM_RADIUS,
                "upper_arm",
            )
        )
        visual_by_link["link3"].append(_sphere_marker(frames["P3"]))
        visual_by_link["link4"].append(
            _cylinder_visual(
                frames["P4"],
                frames["P4"].origin,
                frames["P5"].origin,
                _FOREARM_RADIUS,
                "forearm",
            )
        )
        visual_by_link["link5"].append(_sphere_marker(frames["P5"]))

    if tcp_base_m is not None and (meshes is not None or placeholders):
        lines.extend([
            '  <material name="tcp_marker"><color rgba="1 0.76 0.12 1"/></material>',
            "",
        ])
        visual_by_link["tcp"].append(
            _visual_element('<sphere radius="0.004"/>', np.eye(4), material="tcp_marker")
        )

    collision_by_link = {}
    if collision_meshes is not None:
        if set(collision_meshes) != set(rigid_links):
            raise ValueError("CAD collision meshes must cover the six rigid links")
        for index, name in enumerate(rigid_links):
            transform = se3_inv(frames[f"P{index}"].transform)
            collision_by_link[name] = [
                "    <collision>",
                f"      {_origin_xyz_rpy(transform)}",
                f"      <geometry><mesh filename={quoteattr(collision_meshes[name])} scale=\"1 1 1\"/></geometry>",
                "    </collision>",
            ]

    for name in link_names:
        lines.append(f"  <link name={quoteattr(name)}>")
        lines.extend(visual_by_link[name])
        lines.extend(collision_by_link.get(name, ()))
        lines.append("  </link>")
        lines.append("")

    # Revolute joints.
    for index, joint in enumerate(model.joints):
        lower, upper, joint_effort, joint_velocity = joint_limits[index]
        lines.extend(
            [
                f"  <joint name={quoteattr(joint_names[index])} type=\"revolute\">",
                f"    <parent link={quoteattr(parent_link[index])}/>",
                f"    <child link={quoteattr(link_after_joint[index])}/>",
                f"    {_origin_xyz_rpy(origins[index])}",
                '    <axis xyz="0 0 1"/>',
                (
                    f'    <limit lower="{lower:.12g}" '
                    f'upper="{upper:.12g}" effort="{joint_effort:.12g}" '
                    f'velocity="{joint_velocity:.12g}"/>'
                ),
                "  </joint>",
                "",
            ]
        )

    # Frame-only tool frame.  link5 already has the POE tool frame M at zero,
    # so this fixed transform is the identity.
    lines.extend(
        [
            '  <joint name="tool_joint" type="fixed">',
            '    <parent link="link5"/>',
            '    <child link="tool0"/>',
            '    <origin xyz="0 0 0" rpy="0 0 0"/>',
            "  </joint>",
            "",
        ]
    )

    if tcp_base_m is not None:
        tcp_transform = np.eye(4)
        tcp_transform[:3, 3] = model.M[:3, :3].T @ (
            np.asarray(tcp_base_m, dtype=float).reshape(3) - model.M[:3, 3]
        )
        lines.extend([
            '  <joint name="tcp_joint" type="fixed">',
            '    <parent link="tool0"/>',
            '    <child link="tcp"/>',
            f"    {_origin_xyz_rpy(tcp_transform)}",
            "  </joint>",
            "",
        ])

    lines.append("</robot>")
    lines.append("")
    return "\n".join(lines)
