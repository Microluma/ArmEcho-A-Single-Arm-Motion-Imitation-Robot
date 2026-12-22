"""Evaluate and validate the five-dimensional TCP position/tool-axis Jacobian."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import yaml

from arm5dof.poe import forward_kinematics
from workspace_core import PHASE, audited_model, evaluate_batch, plot_indices


def tangent_basis(axis):
    reference = np.eye(3)[np.argmin(np.abs(axis), axis=1)]
    tangent = np.cross(axis, reference)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    return np.stack((tangent, np.cross(axis, tangent)), axis=1)


def task_jacobians(position, axis, omega, velocity, length):
    point = velocity + np.cross(omega, position[:, None, :])
    axis_rate = np.cross(omega, axis[:, None, :])
    tangent = tangent_basis(axis)
    task = np.concatenate((point.transpose(0, 2, 1), length * tangent @ axis_rate.transpose(0, 2, 1)), axis=1)
    return task, np.linalg.norm(point, axis=2), np.linalg.norm(axis_rate, axis=2)


def verify_derivatives(model, tcp, q, length):
    position, rotation, omega, velocity = evaluate_batch(model, tcp, q, jacobian=True)
    task, _, _ = task_jacobians(position, rotation[:, :, 2], omega, velocity, length)
    e = 1e-6
    tangent = tangent_basis(rotation[:, :, 2])
    observed = []
    for pose, basis in zip(q, tangent, strict=True):
        targets = []
        for step in e * np.eye(5):
            a = forward_kinematics(model, pose + step) @ tcp
            b = forward_kinematics(model, pose - step) @ tcp
            delta = (a - b) / (2 * e)
            targets.append(np.r_[delta[:3, 3], length * basis @ delta[:3, 2]])
        observed.append(np.stack(targets, axis=1))
    error = np.max(np.abs(task - observed))
    np.testing.assert_allclose(task, observed, rtol=0, atol=1e-8)
    return float(error)


def draw(position, free, near, spectrum, condition, rank_count):
    xyz = position * 1000
    chosen = np.flatnonzero(free)
    subset = chosen[plot_indices(len(chosen), 20000)]
    fig = plt.figure(figsize=(12, 9), layout="constrained")
    for panel, (signal, label) in enumerate((
        (spectrum[:, -1], "Minimum singular value (m/rad)"), (condition, "Condition number")
    ), start=1):
        ax = fig.add_subplot(220 + panel)
        values = signal[chosen]
        low, high = np.percentile(values[np.isfinite(values) & (values > 0)], [1, 99])
        scatter = ax.scatter(xyz[subset, 0], xyz[subset, 1], c=np.clip(signal[subset], low, high),
                             s=4, cmap="viridis", norm=LogNorm(low, high), rasterized=True)
        ax.set(xlabel="Shoulder X (mm)", ylabel="Shoulder Y (mm)", aspect="equal")
        fig.colorbar(scatter, ax=ax, label=label)
    ax = fig.add_subplot(223, projection="3d")
    hits = np.flatnonzero(near & free)
    ax.scatter(*xyz[chosen[plot_indices(len(chosen), 5000)]].T, c="#97a6ad", alpha=.13, s=2)
    ax.scatter(*xyz[hits].T, c="#a9432a", alpha=.45, s=4)
    for i, setter in enumerate((ax.set_xlim, ax.set_ylim, ax.set_zlim)):
        setter(xyz[:, i].min(), xyz[:, i].max())
    ax.set(xlabel="X (mm)", ylabel="Y (mm)", zlabel="Z (mm)", title=f"Near-singular TCPs · {len(hits):,} poses")
    ax.set_box_aspect(np.ptp(xyz, axis=0))
    ax = fig.add_subplot(224)
    finite = condition[free & np.isfinite(condition)]
    ax.hist(np.log10(finite), bins=85, color="#087d78")
    ax.set(xlabel="log₁₀(condition number)", ylabel="Poses", title=f"Numerical rank < 5 in free set · {rank_count}")
    fig.suptitle("Five-dimensional task conditioning · self-collision-free poses")
    folder = PHASE / "visualization/singularity_map"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / "singularity_distribution.png", dpi=155)
    plt.close(fig)


def main():
    conf = yaml.safe_load((PHASE / "config/analysis_config.yaml").read_text())["task_jacobian"]
    length = conf["characteristic_length_m"]
    numerical_threshold = conf["numerical_rank_ratio"]
    near_threshold = conf["near_singular_ratio"]
    with np.load(PHASE / "data/joint_samples/sobol.npz") as data:
        ids, q = data["sample_id"], data["q_rad"]
    with np.load(PHASE / "data/workspace/collision_flags.npz") as data:
        np.testing.assert_array_equal(ids, data["sample_id"])
        free = ~data["self_collision"]
    model, tcp = audited_model()
    q_test = np.vstack((model.home, q[np.linspace(0, len(q)-1, 8, dtype=int)]))
    derivative_error = verify_derivatives(model, tcp, q_test, length)
    position, rotation, omega, velocity = evaluate_batch(model, tcp, q, jacobian=True)
    task, point_gain, axis_gain = task_jacobians(position, rotation[:, :, 2], omega, velocity, length)
    spectrum = np.linalg.svd(task, compute_uv=False)
    relative = spectrum[:, -1] / spectrum[:, 0]
    condition = np.divide(1., relative, out=np.full_like(relative, np.inf), where=relative > 0)
    rank = np.sum(spectrum > numerical_threshold * spectrum[:, :1], axis=1)
    near = relative <= near_threshold

    # Include the independently defined zero pose as an explicit rank benchmark.
    home_p, home_r, home_w, home_v = evaluate_batch(model, tcp, model.home[None, :], jacobian=True)
    home_task, _, _ = task_jacobians(home_p, home_r[:, :, 2], home_w, home_v, length)
    home_s = np.linalg.svd(home_task[0], compute_uv=False)
    examples = np.flatnonzero(free)
    examples = examples[np.argsort(relative[examples])[:3]]
    summary = {
        **conf, "finite_difference_max_error_m_per_rad": derivative_error,
        "finite_difference_poses": len(q_test), "near_all": int(near.sum()),
        "near_free": int((near & free).sum()), "rank_deficient_all": int((rank < 5).sum()),
        "rank_deficient_free": int(((rank < 5) & free).sum()),
        "sigma_min_free_p05_p50_p95": np.percentile(spectrum[free, -1], [5, 50, 95]).tolist(),
        "condition_free_p05_p50_p95": np.percentile(condition[free], [5, 50, 95]).tolist(),
        "home": {"position_m": home_p[0].tolist(), "singular_values": home_s.tolist(),
                 "numerical_rank": int((home_s > numerical_threshold * home_s[0]).sum())},
        "near_examples": [
            {"sample_id": int(ids[i]), "q_deg": np.rad2deg(q[i]).tolist(),
             "position_m": position[i].tolist(), "sigma_min": float(spectrum[i, -1]),
             "condition": float(condition[i]) if np.isfinite(condition[i]) else None}
            for i in examples
        ],
    }
    out = PHASE / "data/singularities"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "task_jacobian_metrics.npz", sample_id=ids, singular_values=spectrum,
                        condition=condition, numerical_rank=rank, near_singular=near,
                        position_gain_m_per_rad=point_gain, axis_gain_per_rad=axis_gain)
    (out / "singularity_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    draw(position, free, near, spectrum, condition, summary["rank_deficient_free"])
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
