"""Run the native MoveIt PlanningScene over the Sobol poses and verify live parity."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import rclpy
from moveit_msgs.srv import GetStateValidity
from rclpy.parameter_client import AsyncParameterClient

from workspace_core import PHASE, SOFTWARE


def await_result(node, future):
    rclpy.spin_until_future_complete(node, future, timeout_sec=8)
    if not future.done():
        raise RuntimeError("Timed out waiting for MoveIt")
    return future.result()


def live_description(node):
    remote = AsyncParameterClient(node, "/move_group")
    if not remote.wait_for_services(timeout_sec=8):
        raise RuntimeError("Launch the MoveIt simulation profile first")
    keys = ["robot_description", "robot_description_semantic", "allow_trajectory_execution"]
    values = await_result(node, remote.get_parameters(keys)).values
    if len(values) != 3 or values[2].type != 1 or values[2].bool_value:
        raise RuntimeError("The offline MoveIt profile must have trajectory execution disabled")
    urdf, srdf = [value.string_value for value in values[:2]]
    if "<disable_collisions" not in srdf:
        raise RuntimeError("Load the simulation collision matrix, not the audit configuration")
    return urdf, srdf


def batch(executable, urdf, srdf, q):
    with TemporaryDirectory(prefix="phase8_moveit_") as tmp:
        folder = Path(tmp)
        paths = [folder / name for name in ("arm.urdf", "arm.srdf", "joint_samples.bin", "collisions.bin")]
        paths[0].write_text(urdf)
        paths[1].write_text(srdf)
        np.asarray(q, dtype="<f8").tofile(paths[2])
        subprocess.run([str(executable), *map(str, paths)], check=True)
        values = np.fromfile(paths[3], dtype=np.uint8)
        if len(values) != len(q) or np.any(values > 1):
            raise RuntimeError("Invalid batch collision result")
        return values.astype(bool)


def live_collisions(node, q):
    client = node.create_client(GetStateValidity, "/check_state_validity")
    if not client.wait_for_service(timeout_sec=8):
        raise RuntimeError("MoveIt state validation service unavailable")
    result = []
    for pose in q:
        request = GetStateValidity.Request()
        request.group_name = "arm"
        request.robot_state.joint_state.name = [f"J{i}" for i in range(1, 6)]
        request.robot_state.joint_state.position = pose.tolist()
        result.append(not await_result(node, client.call_async(request)).valid)
    return np.array(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-executable", type=Path, required=True)
    args = parser.parse_args()
    rclpy.init()
    node = rclpy.create_node("phase8_collision_validation")
    try:
        urdf, srdf = live_description(node)
        with np.load(PHASE / "data/joint_samples/sobol.npz") as data:
            ids, angles = data["sample_id"], data["q_rad"]
        theoretical = PHASE / "data/workspace/theoretical_workspace.npz"
        with np.load(theoretical) as data:
            np.testing.assert_array_equal(ids, data["sample_id"])
            positions, direction, voxels = data["position_m"], data["tool_z"], data["voxel_id"]
        references = np.deg2rad([[0,0,0,0,0],[0,-49,0,-30,0],[0,-30,87,30,0]])
        choose = np.linspace(0, len(angles)-1, 12, dtype=int)
        verification = np.vstack((references, angles[choose]))
        expected = live_collisions(node, verification)
        np.testing.assert_array_equal(expected[:3], [False, True, True])
        checked = batch(args.batch_executable, urdf, srdf, np.vstack((verification, angles)))
        np.testing.assert_array_equal(checked[:len(verification)], expected)
        collisions = checked[len(verification):]
    finally:
        node.destroy_node()
        rclpy.shutdown()

    out = PHASE / "data/workspace"
    np.savez_compressed(out / "collision_free_workspace.npz", sample_id=ids[~collisions],
                        position_m=positions[~collisions], tool_z=direction[~collisions],
                        voxel_id=voxels[~collisions])
    np.savez_compressed(out / "collision_flags.npz", sample_id=ids, self_collision=collisions)
    all_voxels = np.unique(voxels, axis=0)
    free_voxels = np.unique(voxels[~collisions], axis=0)
    summary = {
        "model": "live MoveIt 2 simulation URDF and SRDF; in-process PlanningScene self-collision",
        "urdf_sha256": sha256(urdf.encode()).hexdigest(),
        "srdf_sha256": sha256(srdf.encode()).hexdigest(),
        "samples": len(ids), "collisions": int(collisions.sum()),
        "collision_free": int((~collisions).sum()),
        "theoretical_occupied_voxels": len(all_voxels),
        "collision_free_occupied_voxels": len(free_voxels),
        "sampled_only_colliding_voxels": len(all_voxels)-len(free_voxels),
        "live_checks": len(verification),
        "reference_states_collide": expected[:3].tolist(),
    }
    (out / "collision_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
