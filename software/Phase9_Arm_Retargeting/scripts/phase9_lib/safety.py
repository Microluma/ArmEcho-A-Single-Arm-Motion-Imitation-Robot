"""Replay a joint trajectory through ``online_safety.SafetyChecker`` (RT-04/RT-11)."""

from __future__ import annotations

from time import perf_counter

import numpy as np


def replay_safety(checker, q_rad, times, *, mask=None, timing=False):
    """Run ``checker.check`` sequentially over ``q_rad`` frames.

    ``q_rad`` is ``(N, 5)`` in radians and ``times`` are seconds.  When
    ``mask`` is given only masked frames are checked, with the previous checked
    state used for the step-window check (same as the full-sequence loop when
    the mask is all True).  Returns per-check counters, the minimum clearance
    and conditioning, and optionally per-state check times in milliseconds.
    """
    q_rad = np.asarray(q_rad, dtype=float)
    times = np.asarray(times, dtype=float)
    selected = np.ones(len(times), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    checks = blocked = collisions = limits = steps = near = workspace_unsupported = 0
    min_clearance = float("inf")
    min_condition = float("inf")
    previous = None
    previous_t = None
    check_times_ms = [] if timing else None
    for i in range(len(times)):
        if not selected[i]:
            continue
        started = perf_counter() if timing else 0.
        result = checker.check(q_rad[i], previous, None if previous_t is None else times[i] - previous_t)
        if timing:
            check_times_ms.append((perf_counter() - started) * 1000.)
        checks += 1
        blocked += int(not result["ok"])
        collisions += int(result["self_collision"])
        limits += int(not result["limits_ok"])
        steps += int(not result["step_ok"])
        near += int(result["near_singular"])
        workspace_unsupported += int(result["workspace_support"] is False)
        min_clearance = min(min_clearance, result["min_clearance_mm"])
        min_condition = min(min_condition, result["condition"])
        previous, previous_t = q_rad[i], times[i]
    return {
        "checks": int(checks),
        "blocked": int(blocked),
        "self_collision_states": int(collisions),
        "limit_violations": int(limits),
        "step_violations": int(steps),
        "near_singular_frames": int(near),
        "workspace_unsupported_frames": int(workspace_unsupported),
        "min_clearance_mm": float(min_clearance) if np.isfinite(min_clearance) else None,
        "min_condition": float(min_condition) if np.isfinite(min_condition) else None,
        "timing_ms": check_times_ms,
    }
