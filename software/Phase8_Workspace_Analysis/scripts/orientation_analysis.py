"""Apply tool +Z direction cones and verify distinct voxel-centre targets with IK."""

from hashlib import sha256
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rclpy
from scipy.spatial.transform import Rotation
import yaml

from arm5dof.ik import solve_tcp_ik
from collision_filter import live_collisions, live_description
from workspace_core import PHASE, audited_model, plot_indices


def spread_targets(indices, voxels, count):
    cells, membership, populations = np.unique(
        voxels[indices], axis=0, return_inverse=True, return_counts=True
    )
    # Use the denser half of occupied cells, then spread the probes spatially.
    eligible = np.flatnonzero(populations >= np.median(populations))
    current = eligible[np.argmax(populations[eligible])]
    remaining = np.full(len(cells), np.inf)
    chosen = []
    for _ in range(min(count, len(eligible))):
        chosen.append(current)
        remaining = np.minimum(remaining, np.linalg.norm(cells - cells[current], axis=1))
        current = eligible[np.argmax(remaining[eligible])]
    return [(cells[i], indices[membership == i]) for i in chosen]


def draw(position_world, free, masks):
    xyz = position_world * 1000
    panels = [("Self-collision filter", free, ~free), *[
        (f"{name.capitalize()} cone", mask, free & ~mask) for name, mask in masks.items()
    ]]
    fig = plt.figure(figsize=(14, 8), layout="constrained")
    for column, (title, selected, background) in enumerate(panels):
        front, back = xyz[selected], xyz[background]
        ax = fig.add_subplot(2, 3, column + 1, projection="3d")
        ax.scatter(*back[plot_indices(len(back), 5500)].T, c="#98a6b1", alpha=.16, s=2)
        ax.scatter(*front[plot_indices(len(front), 8500)].T, c="#087d78", alpha=.45, s=2)
        if column == 0:
            ax.scatter(*back.T, c="#b44331", alpha=.55, s=3, label="Self-collision")
            ax.legend(loc="upper right", fontsize=8)
        for axis, setter in enumerate((ax.set_xlim, ax.set_ylim, ax.set_zlim)):
            setter(xyz[:, axis].min(), xyz[:, axis].max())
        ax.set(title=f"{title} · {len(front):,} poses", xlabel="X (mm)", ylabel="Y (mm)", zlabel="Z (mm)")
        ax.set_box_aspect(np.ptp(xyz, axis=0))
        ax = fig.add_subplot(2, 3, column + 4)
        ax.scatter(back[:, 0], back[:, 1], c="#98a6b1", alpha=.13, s=2, rasterized=True)
        ax.scatter(front[:, 0], front[:, 1], c="#087d78", alpha=.45, s=2, rasterized=True)
        if column == 0:
            ax.scatter(back[:, 0], back[:, 1], c="#b44331", alpha=.55, s=3)
        ax.set(xlabel="X (mm)", ylabel="Y (mm)", aspect="equal")
    fig.suptitle("TCP workspace in display_world · upright installation")
    folder = PHASE / "visualization/collision_free"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / "collision_and_orientation.png", dpi=155)
    plt.close(fig)


def main():
    settings = yaml.safe_load((PHASE / "config/analysis_config.yaml").read_text())
    config = settings["orientation"]
    transform = settings["upright_display"]
    display = Rotation.from_euler("xyz", transform["rpy_rad"])
    folder = PHASE / "data/workspace"
    collision_record = json.loads((folder / "collision_summary.json").read_text())
    with np.load(folder / "theoretical_workspace.npz") as data:
        ids, position, axis, voxels = (data[k] for k in ("sample_id", "position_m", "tool_z", "voxel_id"))
    with np.load(folder / "collision_flags.npz") as data:
        np.testing.assert_array_equal(ids, data["sample_id"])
        free = ~data["self_collision"]
    with np.load(PHASE / "data/joint_samples/sobol.npz") as data:
        np.testing.assert_array_equal(ids, data["sample_id"])
        q = data["q_rad"]
        lower, upper = data["limits_rad"].T
    model, tcp = audited_model()
    cone = config["cone_half_angle_deg"]
    masks, summary, pending = {}, {}, []
    world_position = display.apply(position) + transform["xyz_m"]
    rclpy.init()
    node = rclpy.create_node("phase8_orientation_validation")
    try:
        urdf, srdf = live_description(node)
        for kind, source in (("urdf", urdf), ("srdf", srdf)):
            if sha256(source.encode()).hexdigest() != collision_record[f"{kind}_sha256"]:
                raise RuntimeError(f"MoveIt {kind} differs from the sampled collision model")
        for name, world_direction in config["directions_display_world"].items():
            direction = display.inv().apply(world_direction)
            direction /= np.linalg.norm(direction)
            mask = free & (axis @ direction >= np.cos(np.deg2rad(cone)))
            masks[name] = mask
            indices = np.flatnonzero(mask)
            targets = []
            for cell, neighbors in spread_targets(indices, voxels, config["ik_targets_per_direction"]):
                target = (cell + 0.5) * settings["voxel_m"]
                seed = neighbors[np.argmin(np.linalg.norm(position[neighbors] - target, axis=1))]
                result = solve_tcp_ik(model, tcp, target, direction, lower, upper, seed_rad=q[seed])
                record = {
                    "voxel_id": cell.tolist(), "position_m": target.tolist(),
                    "seed_sample_id": int(ids[seed]), "ik_within_tolerance": len(result.solutions),
                    "best_position_error_m": result.best.position_error_m,
                    "best_axis_error_deg": float(np.rad2deg(result.best.axis_error_rad)),
                    "collision_free_ik": [], "collision_free_cone_ik": [],
                }
                targets.append(record)
                pending.extend((record, "collision_free_ik", solution) for solution in result.solutions)
                cone_directions = [axis[seed], *axis[neighbors[:2]]]
                for alternative in cone_directions:
                    # Leave a 1° margin so the solver's axis tolerance stays inside the cone.
                    if alternative @ direction < np.cos(np.deg2rad(cone - 1)):
                        continue
                    flexible = solve_tcp_ik(model, tcp, target, alternative, lower, upper, seed_rad=q[seed])
                    pending.extend((record, "collision_free_cone_ik", item) for item in flexible.solutions)
                    if flexible.solutions:
                        break
            summary[name] = {
                "direction_display_world": world_direction, "direction_shoulder": direction.tolist(),
                "poses": len(indices), "occupied_voxels": len(np.unique(voxels[mask], axis=0)),
                "targets": targets,
            }
        if pending:
            collisions = live_collisions(node, np.stack([solution.joint_angles for _, _, solution in pending]))
            for (record, key, solution), collision in zip(pending, collisions, strict=True):
                if not collision:
                    record[key].append({
                        "q_deg": np.rad2deg(solution.joint_angles).tolist(),
                        "position_error_m": solution.position_error_m,
                        "axis_error_deg": float(np.rad2deg(solution.axis_error_rad)),
                    })
    finally:
        node.destroy_node()
        rclpy.shutdown()

    for details in summary.values():
        details["verified_targets"] = sum(bool(item["collision_free_ik"]) for item in details["targets"])
        details["verified_cone_targets"] = sum(
            bool(item["collision_free_ik"] or item["collision_free_cone_ik"]) for item in details["targets"]
        )
    info = {
        "cone_half_angle_deg": cone,
        "upright_sampled_height_min_m": float(world_position[:, 2].min()),
        "upright_sampled_height_max_m": float(world_position[:, 2].max()),
        "directions": summary,
    }
    np.savez_compressed(folder / "orientation_workspace.npz", sample_id=ids, **masks)
    (folder / "orientation_summary.json").write_text(json.dumps(info, indent=2) + "\n")
    draw(world_position, free, masks)
    for name, details in summary.items():
        print(name, details["poses"], details["occupied_voxels"],
              f'{details["verified_targets"]}/{len(details["targets"])} exact-axis, {details["verified_cone_targets"]}/{len(details["targets"])} within cone')


if __name__ == "__main__":
    main()
