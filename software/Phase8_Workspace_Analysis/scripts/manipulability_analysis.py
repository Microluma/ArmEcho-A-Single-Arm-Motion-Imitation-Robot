"""Map the five-dimensional manipulability and screen generic grasp regions."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import yaml

from workspace_core import PHASE


def map_figure(cells, values, size, position_gain, axis_gain):
    centers = (cells + .5) * size * 1000
    fig = plt.figure(figsize=(12, 8), layout="constrained")
    limits = np.percentile(values[values > 0], [1, 99])
    colors = np.clip(values, *limits)
    norm = LogNorm(*limits)
    ax = fig.add_subplot(221, projection="3d")
    image = ax.scatter(*centers.T, c=colors, s=7, cmap="plasma", norm=norm, alpha=.6)
    ax.set(xlabel="X (mm)", ylabel="Y (mm)", zlabel="Z (mm)", title=f"Median over poses in each {size * 1000:g} mm voxel")
    ax.set_box_aspect(np.ptp(centers, axis=0))
    fig.colorbar(image, ax=ax, shrink=.75, label="Scaled manipulability")
    ax = fig.add_subplot(222)
    image = ax.scatter(centers[:, 0], centers[:, 1], c=colors, s=6, cmap="plasma", norm=norm, alpha=.5)
    ax.set(xlabel="X (mm)", ylabel="Y (mm)", aspect="equal", title="Shoulder XY projection")
    fig.colorbar(image, ax=ax, shrink=.75, label="Scaled manipulability")
    for panel, gain, label in ((223, position_gain * 1000, "TCP position gain (mm/rad)"),
                               (224, axis_gain, "Tool axis gain (rad/rad)")):
        ax = fig.add_subplot(panel)
        p05, p50, p95 = np.percentile(gain, [5, 50, 95], axis=0)
        x = np.arange(5)
        ax.errorbar(x, p50, yerr=[p50-p05, p95-p50], fmt="o", capsize=5, color="#087d78")
        ax.set(xticks=x, xticklabels=[f"J{i}" for i in range(1, 6)], ylabel=label)
        ax.grid(axis="y", alpha=.25)
    fig.suptitle("Task manipulability and joint influence · self-collision-free poses")
    folder = PHASE / "visualization/manipulability_map"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / "manipulability_and_joint_influence.png", dpi=155)
    plt.close(fig)


def draw_grasp_regions(cells, selections, size):
    xyz = (cells + .5) * size * 1000
    fig = plt.figure(figsize=(11, 5.5), layout="constrained")
    for panel, (name, (selected, support)) in enumerate(selections.items(), 1):
        points = (selected + .5) * size * 1000
        ax = fig.add_subplot(1, len(selections), panel, projection="3d")
        ax.scatter(*xyz[::4].T, c="#a6adb7", alpha=.17, s=4)
        if len(points):
            signal = ax.scatter(*points.T, c=support, cmap="viridis", s=22, depthshade=False)
            fig.colorbar(signal, ax=ax, shrink=.65, label="Qualifying poses per voxel")
        ax.set(title=f"{name.capitalize()} · {len(points)} voxels",
               xlabel="X (mm)", ylabel="Y (mm)", zlabel="Z (mm)")
        ax.set_box_aspect(np.ptp(xyz, axis=0))
    fig.suptitle("Candidate grasp regions · shoulder frame")
    fig.savefig(PHASE / "visualization/manipulability_map/grasp_regions.png", dpi=155)
    plt.close(fig)


def main():
    conf = yaml.safe_load((PHASE / "config/analysis_config.yaml").read_text())
    size = conf["voxel_m"]
    screen = conf["grasp_screen"]
    folder = PHASE / "data/workspace"
    with np.load(folder / "theoretical_workspace.npz") as data:
        ids, position, voxels = (data[key] for key in ("sample_id", "position_m", "voxel_id"))
    with np.load(folder / "collision_flags.npz") as data:
        np.testing.assert_array_equal(ids, data["sample_id"])
        free = ~data["self_collision"]
    with np.load(folder / "orientation_workspace.npz") as data:
        np.testing.assert_array_equal(ids, data["sample_id"])
        masks = {name: data[name] for name in conf["orientation"]["directions_display_world"]}
    with np.load(PHASE / "data/joint_samples/sobol.npz") as data:
        np.testing.assert_array_equal(ids, data["sample_id"])
        q = data["q_rad"]
        lower, upper = data["limits_rad"].T
    with np.load(PHASE / "data/singularities/task_jacobian_metrics.npz") as data:
        np.testing.assert_array_equal(ids, data["sample_id"])
        s, near, point, axis = (data[key] for key in ("singular_values", "near_singular",
                                                    "position_gain_m_per_rad", "axis_gain_per_rad"))

    measure = np.prod(s, axis=1)
    minimum_margin = np.min(np.rad2deg(np.minimum(q - lower, upper - q)), axis=1)
    cells, membership, counts = np.unique(voxels[free], axis=0, return_inverse=True, return_counts=True)
    ordered = np.argsort(membership)
    segments = np.split(measure[free][ordered], np.cumsum(counts)[:-1])
    medians = np.array([np.median(segment) for segment in segments])
    grasp = {}
    grasp_files = {}
    grasp_plots = {}
    for name, orientation in masks.items():
        candidates = np.flatnonzero(orientation & free & ~near & (minimum_margin >= screen["min_joint_limit_margin_deg"]))
        grasp_cells, membership, counts = np.unique(voxels[candidates], axis=0, return_inverse=True, return_counts=True)
        selected = np.flatnonzero(counts >= screen["min_supporting_poses_per_voxel"])
        order = np.argsort(membership)
        groups = np.split(candidates[order], np.cumsum(counts)[:-1])
        witnesses = np.array([
            groups[i][np.argmax(s[groups[i], -1])] for i in selected
        ], dtype=np.int64)
        best = np.argsort(s[witnesses, -1])[::-1][:5]
        grasp[name] = {
            "qualifying_pose_count": len(candidates), "qualified_voxel_count": len(selected),
            "top_sampled_witnesses": [
                {"sample_id": int(ids[i]), "position_m": position[i].tolist(),
                 "q_deg": np.rad2deg(q[i]).tolist(), "sigma_min": float(s[i, -1]),
                 "minimum_joint_limit_margin_deg": float(minimum_margin[i])}
                for i in witnesses[best]
            ],
        }
        grasp_files[f"{name}_voxel_id"] = grasp_cells[selected]
        grasp_files[f"{name}_support_count"] = counts[selected]
        grasp_files[f"{name}_witness_sample_id"] = ids[witnesses]
        grasp_plots[name] = grasp_cells[selected], counts[selected]

    summary = {
        "manipulability_free_p05_p50_p95": np.percentile(measure[free], [5, 50, 95]).tolist(),
        "percentiles": [5, 50, 95],
        "position_gain_free_mm_per_rad": np.percentile(point[free] * 1000, [5, 50, 95], axis=0).T.tolist(),
        "axis_gain_free_rad_per_rad": np.percentile(axis[free], [5, 50, 95], axis=0).T.tolist(),
        "grasp_screen": {**screen, "directions": grasp},
    }
    np.savez_compressed(folder / "manipulability_workspace.npz", sample_id=ids, manipulability=measure,
                        free_voxel_id=cells, voxel_median=medians, **grasp_files)
    (folder / "manipulability_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    map_figure(cells, medians, size, point[free], axis[free])
    draw_grasp_regions(cells, grasp_plots, size)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
