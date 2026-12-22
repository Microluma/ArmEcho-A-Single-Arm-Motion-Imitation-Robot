"""Shared metric helpers for Phase 9 offline evaluation scripts."""

from __future__ import annotations

import numpy as np


def wrap_deg(angle):
    """Wrap an angle (or array) in degrees to [-180, 180)."""
    return (np.asarray(angle, dtype=float) + 180.) % 360. - 180.


def component_similarity(error_deg):
    """Per-frame ``clip(1 - |error| / 90 deg, 0, 1)`` averaged over frames."""
    error = np.asarray(error_deg, dtype=float)
    return float(np.mean(np.clip(1. - error / 90., 0., 1.)))


def similarity_summary(upper_error, forearm_error, elbow_error, roll_error):
    """S_arm (three direction components) and S_full (+ forearm roll)."""
    block = {
        "definition": "per frame clip(1 - |error| / 90 deg, 0, 1) averaged; full = mean(upper, forearm, elbow, roll)",
        "upper": component_similarity(upper_error),
        "forearm": component_similarity(forearm_error),
        "elbow": component_similarity(elbow_error),
    }
    block["arm_shape"] = float(np.mean([block["upper"], block["forearm"], block["elbow"]]))
    if roll_error is not None and len(roll_error):
        block["roll"] = component_similarity(roll_error)
        block["full"] = float(np.mean([block["upper"], block["forearm"], block["elbow"], block["roll"]]))
    else:
        block["roll"] = None
        block["full"] = block["arm_shape"]
    return block


def summarize_ms(values, *, mean=False, minimum=False, p99=False):
    """Millisecond summary of raw values (``n / median / p95 / max``)."""
    values = np.asarray(list(values), dtype=float)
    if not len(values):
        return {"n": 0}
    block = {"n": int(len(values)), "median_ms": float(np.median(values)),
             "p95_ms": float(np.percentile(values, 95))}
    if p99:
        block["p99_ms"] = float(np.percentile(values, 99))
    if minimum:
        block["min_ms"] = float(values.min())
    block["max_ms"] = float(values.max())
    if mean:
        block["mean_ms"] = float(values.mean())
    return block


def error_stats_deg(error_deg):
    """RMSE / median / P95 / max of angular errors in degrees."""
    error = np.asarray(error_deg, dtype=float)
    return {"rmse_deg": float(np.sqrt(np.mean(error ** 2))),
            "median_deg": float(np.median(error)),
            "p95_deg": float(np.percentile(error, 95)),
            "max_deg": float(error.max())}


def time_shift_lag_ms(times, reference, command, *, mask=None, max_lag_s=0.2,
                      step_s=0.005, signed=False, reduction="mean", grid_range=None):
    """Time shift (ms) at which ``command`` best matches ``reference``.

    Positive latencies mean the command trails the reference.  ``reduction``
    is ``"mean"`` or ``"median"`` absolute error over the 5 ms-shifted grid.
    Unsigned searches use non-negative shifts; signed searches both directions
    and prefer the smaller absolute shift on ties.  ``grid_range`` overrides
    the interpolation span (defaults to the first/last valid sample).
    """
    times = np.asarray(times, dtype=float)
    ref = np.asarray(reference, dtype=float)
    cmd = np.asarray(command, dtype=float)
    if ref.ndim == 1:
        ref = ref[:, None]
        cmd = cmd[:, None]
    if mask is not None:
        selected = np.asarray(mask, dtype=bool)
        t_valid, ref_valid, cmd_valid = times[selected], ref[selected], cmd[selected]
    else:
        t_valid, ref_valid, cmd_valid = times, ref, cmd
    if grid_range is None:
        start, end = t_valid[0], t_valid[-1]
    else:
        start, end = grid_range
    grid = np.arange(start, end, step_s)
    ref_grid = np.column_stack([np.interp(grid, t_valid, ref_valid[:, j])
                                for j in range(ref_valid.shape[1])])
    cmd_grid = np.column_stack([np.interp(grid, t_valid, cmd_valid[:, j])
                                for j in range(cmd_valid.shape[1])])
    if reduction not in ("mean", "median"):
        raise ValueError(f"Unknown lag reduction: {reduction}")
    reduce_fn = np.median if reduction == "median" else np.mean
    if signed:
        max_shift = int(round(max_lag_s / step_s))
        lags = range(-max_shift, max_shift + 1)
    else:
        max_shift = int(max_lag_s / step_s)
        lags = range(0, max_shift + 1)
    best = None
    for lag in lags:
        if lag >= 0:
            a = cmd_grid[lag:]
            b = ref_grid[:len(ref_grid) - lag] if lag else ref_grid
        else:
            k = -lag
            a = cmd_grid[:len(cmd_grid) - k]
            b = ref_grid[k:]
        cost = float(reduce_fn(np.abs(a - b)))
        if signed:
            if (best is None or cost < best[0] - 1e-12
                    or (abs(cost - best[0]) <= 1e-12 and abs(lag) < abs(best[1]))):
                best = (cost, lag)
        elif best is None or cost < best[0] - 1e-12:
            best = (cost, lag)
    return float(best[1] * step_s * 1000.)


def step_window_deg(signal_deg, times, valid, rate_limit_deg_s=400.0):
    """Causal angle target limited by ``rate_limit_deg_s`` and joint-space steps."""
    q = np.zeros(len(times))
    for i in range(len(times)):
        dt = times[i] - times[i - 1] if i else 0.
        step = np.deg2rad(rate_limit_deg_s * dt)
        if i > 0 and valid[i]:
            q[i] = np.clip(np.deg2rad(signal_deg[i]), q[i - 1] - step, q[i - 1] + step)
        else:
            q[i] = q[i - 1] if i else 0.
    return np.rad2deg(q)
