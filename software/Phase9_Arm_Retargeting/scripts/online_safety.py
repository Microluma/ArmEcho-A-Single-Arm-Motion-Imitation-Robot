"""Pure-Python online safety checks for the Phase 9 retargeting pipeline (RT-04).

Replaces the per-state MoveIt `/check_state_validity` calls on the realtime
path with checks that do not need ROS:

* joint limits (geometric profile by default, same as the engine);
* step window: |q - q_prev| <= rate_limit_deg_s * dt;
* self-collision: wrist links 4/5 against base_link via the precomputed
  distance grid from `build_safety_assets.py` (all MoveIt-labelled
  self-collisions involve only these pairs);
* task-Jacobian conditioning: same 5-D task Jacobian as Phase 8
  (`singularity_analysis.py`), near-singular when sigma_min/sigma_max <= 0.01;
* Phase 8 workspace voxel support for the TCP (diagnostic only).

`check(q)` returns a dictionary; `ok` is limits_ok and step_ok and not
self_collision.  `near_singular` and `workspace_support` are reported as
warnings and never block.  MoveIt audit stays offline (`validate_online_safety.py`)
and remains the reference for the proxy.
"""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

PROJECT = Path(__file__).resolve().parents[1]
SOFTWARE = PROJECT.parent
for _entry in (SOFTWARE, SOFTWARE / "Phase8_Workspace_Analysis/scripts"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

from workspace_core import audited_model  # noqa: E402

URDF = SOFTWARE / "ros2_ws/src/arm5dof_description/urdf/arm_5dof.urdf"
DEFAULT_PROXY = PROJECT / "data/safety/collision_proxy.npz"
DEFAULT_LIMITS_DEG = np.array([[-177.0, 177.0], [-53.31, 159.00], [-177.0, 177.0],
                               [-130.44, 73.81], [-177.0, 177.0]])
DEFAULT_RATE_LIMIT_DEG_S = 400.0
DEFAULT_MARGIN_MM = 4.0
CHARACTERISTIC_LENGTH_M = 0.10
NEAR_SINGULAR_RATIO = 0.01
NUMERICAL_RANK_RATIO = 1e-8
WORKSPACE_VOXEL_M = 0.025


def _origin_matrix(element):
    origin = element.find("origin")
    matrix = np.eye(4)
    if origin is not None:
        matrix[:3, 3] = np.fromstring(origin.attrib.get("xyz", "0 0 0"), sep=" ")
        matrix[:3, :3] = Rotation.from_euler(
            "xyz", np.fromstring(origin.attrib.get("rpy", "0 0 0"), sep=" ")).as_matrix()
    return matrix


def _rotation_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0., 0.], [s, c, 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]])


def _load_workspace_voxels():
    workspace = SOFTWARE / "Phase8_Workspace_Analysis"
    path = workspace / "data/workspace/collision_free_workspace.npz"
    if not path.is_file():
        return None, WORKSPACE_VOXEL_M
    config_path = workspace / "config/analysis_config.yaml"
    voxel_m = WORKSPACE_VOXEL_M
    if config_path.is_file():
        voxel_m = float(yaml.safe_load(config_path.read_text()).get("voxel_m", voxel_m))
    with np.load(path) as data:
        voxels = {tuple(int(v) for v in row) for row in np.unique(data["voxel_id"], axis=0)}
    return voxels, voxel_m


class SafetyChecker:
    def __init__(self, *, proxy_path=None, urdf_path=None, limits_deg=None,
                 rate_limit_deg_s=DEFAULT_RATE_LIMIT_DEG_S, clearance_margin_mm=None,
                 characteristic_length_m=CHARACTERISTIC_LENGTH_M,
                 near_singular_ratio=NEAR_SINGULAR_RATIO,
                 numerical_rank_ratio=NUMERICAL_RANK_RATIO, model=None, tcp=None,
                 check_workspace=True):
        proxy_path = Path(DEFAULT_PROXY if proxy_path is None else proxy_path)
        summary_path = proxy_path.with_name("summary.json")
        urdf_path = Path(URDF if urdf_path is None else urdf_path)
        urdf_bytes = urdf_path.read_bytes()
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text())
            if summary.get("urdf_sha256") != sha256(urdf_bytes).hexdigest():
                raise RuntimeError(
                    f"Safety proxy {proxy_path} was built for a different URDF; "
                    "rerun scripts/build_safety_assets.py")
            if summary.get("proxy_sha256") != sha256(proxy_path.read_bytes()).hexdigest():
                raise RuntimeError(f"Safety proxy {proxy_path} does not match summary.json")
            default_margin = float(summary.get("default_clearance_margin_mm", DEFAULT_MARGIN_MM))
        else:
            default_margin = DEFAULT_MARGIN_MM
        with np.load(proxy_path) as data:
            self.distance_mm = data["distance_mm"]
            self.origin = data["origin_m"].astype(float)
            self.voxel_m = float(data["voxel_m"])
            self.far_mm = float(data["far_mm"])
            self.link4_points = data["link4_points_m"].astype(float)
            self.link5_points = data["link5_points_m"].astype(float)
        self.proxy_path = proxy_path
        self.shape = self.distance_mm.shape
        self.clearance_margin_mm = float(default_margin if clearance_margin_mm is None
                                         else clearance_margin_mm)
        limits_deg = DEFAULT_LIMITS_DEG if limits_deg is None else np.asarray(limits_deg, float)
        self.limits_rad = np.deg2rad(limits_deg)
        self.lower, self.upper = self.limits_rad[:, 0], self.limits_rad[:, 1]
        self.rate_limit_deg_s = float(rate_limit_deg_s)
        self.characteristic_length_m = float(characteristic_length_m)
        self.near_singular_ratio = float(near_singular_ratio)
        self.numerical_rank_ratio = float(numerical_rank_ratio)

        root = ET.parse(urdf_path).getroot()
        joints = {joint.attrib["name"]: joint for joint in root.findall("joint")}
        self._origins = [_origin_matrix(joints[f"J{i}"]) for i in range(1, 6)]
        if model is None or tcp is None:
            model, tcp = audited_model()
        self.model = model
        self.tcp = tcp
        home = model.M @ tcp
        self._home_position = home[:3, 3].copy()
        self._home_axis = home[:3, 2].copy()
        self._joint_omega = [np.asarray(joint.omega, dtype=float) for joint in model.joints]
        self._joint_v = [np.asarray(joint.v, dtype=float) for joint in model.joints]
        self._joint_q = [np.asarray(joint.q, dtype=float) for joint in model.joints]
        self._hat = []
        self._hat_square = []
        for omega in self._joint_omega:
            matrix = np.array([[0., -omega[2], omega[1]], [omega[2], 0., -omega[0]],
                               [-omega[1], omega[0], 0.]])
            self._hat.append(matrix)
            self._hat_square.append(matrix @ matrix)
        self.workspace_voxels, self.workspace_voxel_m = (
            _load_workspace_voxels() if check_workspace else (None, WORKSPACE_VOXEL_M))

    # -- geometry ---------------------------------------------------------
    def _wrist_transforms(self, q):
        transform = np.eye(4)
        for i in range(3):
            transform = transform @ self._origins[i] @ _rotation_z(q[i])
        link4 = transform @ self._origins[3] @ _rotation_z(q[3])
        link5 = link4 @ self._origins[4] @ _rotation_z(q[4])
        return link4, link5

    def _link_clearance(self, points, transform):
        world = points @ transform[:3, :3].T + transform[:3, 3]
        ijk = np.floor((world - self.origin) / self.voxel_m).astype(np.int64)
        inside = np.all((ijk >= 0) & (ijk < self.shape), axis=1)
        if not inside.any():
            return float(self.far_mm)
        idx = ijk[inside]
        return float(self.distance_mm[idx[:, 0], idx[:, 1], idx[:, 2]].min())

    def clearance_mm(self, q):
        link4, link5 = self._wrist_transforms(np.asarray(q, dtype=float).reshape(5))
        return min(self._link_clearance(self.link4_points, link4),
                   self._link_clearance(self.link5_points, link5))

    # -- task conditioning ------------------------------------------------
    def task_metrics(self, q):
        """Same 5-D task Jacobian as Phase 8, evaluated without batch overhead."""
        q = np.asarray(q, dtype=float).reshape(5)
        rotation = np.eye(3)
        translation = np.zeros(3)
        omega = np.empty((5, 3))
        velocity = np.empty((5, 3))
        for i in range(5):
            w = rotation @ self._joint_omega[i]
            omega[i] = w
            velocity[i] = rotation @ self._joint_v[i] + np.cross(translation, w)
            theta = q[i]
            exp_r = (np.eye(3) + np.sin(theta) * self._hat[i]
                     + (1. - np.cos(theta)) * self._hat_square[i])
            translation = translation + rotation @ (self._joint_q[i] - exp_r @ self._joint_q[i])
            rotation = rotation @ exp_r
        position = translation + rotation @ self._home_position
        axis = rotation @ self._home_axis
        point = velocity + np.cross(omega, position[None, :])
        axis_rate = np.cross(omega, axis[None, :])
        reference = np.eye(3)[np.argmin(np.abs(axis))]
        tangent1 = np.cross(axis, reference)
        tangent1 /= np.linalg.norm(tangent1)
        tangent2 = np.cross(axis, tangent1)
        task = np.empty((5, 5))
        task[:3] = point.T
        task[3] = self.characteristic_length_m * (tangent1 @ axis_rate.T)
        task[4] = self.characteristic_length_m * (tangent2 @ axis_rate.T)
        spectrum = np.linalg.svd(task, compute_uv=False)
        relative = float(spectrum[-1] / spectrum[0]) if spectrum[0] > 0 else 0.
        condition = float(1. / relative) if relative > 0 else float("inf")
        rank = int(np.sum(spectrum > self.numerical_rank_ratio * spectrum[0]))
        return {"position": position, "singular_values": spectrum, "condition": condition,
                "min_singular": float(spectrum[-1]), "numerical_rank": rank,
                "near_singular": bool(relative <= self.near_singular_ratio)}

    # -- one state --------------------------------------------------------
    def check(self, q, q_prev=None, dt=None):
        q = np.asarray(q, dtype=float).reshape(5)
        limits_ok = bool(np.all(q >= self.lower - 1e-9) and np.all(q <= self.upper + 1e-9))
        step_ok = True
        max_step_deg = None
        if q_prev is not None:
            previous = np.asarray(q_prev, dtype=float).reshape(5)
            max_step_deg = float(np.rad2deg(np.max(np.abs(q - previous))))
            if dt is not None and dt > 0:
                step_ok = max_step_deg <= self.rate_limit_deg_s * float(dt) + 1e-6
            else:
                step_ok = max_step_deg <= 1e-6
        clearance = self.clearance_mm(q)
        self_collision = bool(clearance < self.clearance_margin_mm)
        metrics = self.task_metrics(q)
        workspace_support = None
        if self.workspace_voxels is not None:
            voxel = tuple(int(v) for v in np.floor(metrics["position"] / self.workspace_voxel_m))
            workspace_support = voxel in self.workspace_voxels
        violations = []
        if not limits_ok:
            violations.append("joint_limits")
        if not step_ok:
            violations.append("step_window")
        if self_collision:
            violations.append("self_collision")
        return {
            "ok": not violations,
            "limits_ok": limits_ok, "step_ok": step_ok, "self_collision": self_collision,
            "min_clearance_mm": clearance, "max_step_deg": max_step_deg,
            "condition": metrics["condition"], "min_singular": metrics["min_singular"],
            "numerical_rank": metrics["numerical_rank"],
            "near_singular": metrics["near_singular"],
            "workspace_support": workspace_support, "violations": violations,
        }
