"""Compute the sampled point cloud, span, projections and occupied voxels."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from arm5dof.poe import forward_kinematics
from workspace_core import PHASE, audited_model, evaluate_batch, plot_indices, voxel_ids


def main():
    robot, fixed_tcp = audited_model()
    config = yaml.safe_load((PHASE / "config/analysis_config.yaml").read_text())
    with np.load(PHASE / "data/joint_samples/sobol.npz") as samples:
        ids, q = samples["sample_id"], samples["q_rad"]

    position, rotation = evaluate_batch(robot, fixed_tcp, q)
    indices = np.linspace(0, len(q) - 1, min(24, len(q)), dtype=int)
    expected = np.stack([forward_kinematics(robot, q[i]) @ fixed_tcp for i in indices])
    np.testing.assert_allclose(position[indices], expected[:, :3, 3], atol=1e-12, rtol=0)
    np.testing.assert_allclose(rotation[indices], expected[:, :3, :3], atol=1e-12, rtol=0)
    axis = rotation[:, :, 2]
    voxels = voxel_ids(position, config["voxel_m"])
    info = {
        "frame": "CS_SHOULDER_J1",
        "count": len(q),
        "min_xyz_m": position.min(axis=0).tolist(),
        "max_xyz_m": position.max(axis=0).tolist(),
        "max_shoulder_radius_m": float(np.linalg.norm(position, axis=1).max()),
        "max_shoulder_xy_radius_m": float(np.linalg.norm(position[:, :2], axis=1).max()),
        "voxel_size_m": config["voxel_m"],
        "occupied_voxels": len(np.unique(voxels, axis=0)),
        "occupied_voxels_first_half": len(np.unique(voxels[:len(q)//2], axis=0)),
    }
    data = PHASE / "data/workspace"
    data.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(data / "theoretical_workspace.npz",
                        sample_id=ids, position_m=position, tool_z=axis, voxel_id=voxels)
    (data / "theoretical_summary.json").write_text(json.dumps(info, indent=2) + "\n")

    fig = plt.figure(figsize=(11, 8), layout="constrained")
    xyz = position * 1000
    xyz_plot = xyz[plot_indices(len(xyz), 18000)]
    space = fig.add_subplot(221, projection="3d")
    space.scatter(*xyz_plot.T, s=1, alpha=0.25, c=xyz_plot[:, 2], cmap="viridis", rasterized=True)
    space.set(xlabel="X (mm)", ylabel="Y (mm)", zlabel="Z (mm)")
    for i, setter in enumerate((space.set_xlim, space.set_ylim, space.set_zlim)):
        setter(xyz[:, i].min(), xyz[:, i].max())
    space.set_box_aspect(np.ptp(xyz, axis=0))
    for i, (a, b) in enumerate(((0, 1), (0, 2), (1, 2)), 2):
        ax = fig.add_subplot(220+i)
        ax.hist2d(xyz[:, a], xyz[:, b], bins=125, cmap="viridis", cmin=1)
        ax.set(xlabel=f'{"XYZ"[a]} (mm)', ylabel=f'{"XYZ"[b]} (mm)', aspect="equal")
    fig.suptitle(f"Theoretical TCP workspace · {len(q):,} poses", size=16)
    destination = PHASE / "visualization/workspace_3d/theoretical_workspace.png"
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=160)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
