"""Offline audit: compare the online safety checker with MoveIt references (RT-04).

Checks three things without ROS:
1. The archived local_validation_01_gate trajectory, densified exactly like the
   MoveIt audit (<=10 ms, <=0.1 deg; 33,892 states) -> `ok` must hold for every
   state and self-collision count must equal the archived MoveIt result (0).
   Also reports per-check timing (must stay below 1 ms per state).
2. The Phase 8 100k Sobol samples with their MoveIt self_collision labels:
   recall / conservative false flags at the default 4 mm clearance margin.
3. Optional additional labelled dataset (npz with q_rad and self_collision) via
   `--labels`, used for the 262k geometric-range validation set.

    /usr/bin/python3 Phase9_Arm_Retargeting/scripts/validate_online_safety.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from online_safety import SafetyChecker  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
SOFTWARE = PROJECT.parent
DEFAULT_SESSION = PROJECT / "assets/local_validation_01_gate"
DEFAULT_OUT = PROJECT / "data/safety/validation.json"
CHECK_TIME_S = 0.010
CHECK_ANGLE_DEG = 0.10


def densify(t, q):
    checks = []
    for left, right in zip(range(len(t) - 1), range(1, len(t)), strict=True):
        count = int(np.ceil(max((t[right] - t[left]) / CHECK_TIME_S,
                                np.max(np.abs(np.rad2deg(q[right] - q[left]))) / CHECK_ANGLE_DEG)))
        checks.append(np.linspace(t[left], t[right], count, endpoint=False))
    dense_t = np.concatenate([*checks, t[-1:]])
    dense_q = np.column_stack([np.interp(dense_t, t, row) for row in q.T])
    return dense_t, dense_q


def summarize_ms(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {"n": 0}
    return {"n": int(len(values)), "median_ms": float(np.median(values)),
            "p95_ms": float(np.percentile(values, 95)), "max_ms": float(values.max())}


def label_stats(checker, q, collision, negative_limit, seed=20261222):
    q = np.asarray(q, dtype=float)
    collision = np.asarray(collision, dtype=bool)
    positives = np.flatnonzero(collision)
    negatives = np.flatnonzero(~collision)
    rng = np.random.default_rng(seed)
    if negative_limit is not None and len(negatives) > negative_limit:
        negatives = rng.choice(negatives, size=negative_limit, replace=False)
    index = np.concatenate([positives, negatives])
    labels = np.r_[np.ones(len(positives), dtype=bool), np.zeros(len(negatives), dtype=bool)]
    predicted = np.array([checker.check(q[i])["self_collision"] for i in index], dtype=bool)
    tp = int(np.sum(predicted & labels))
    fp = int(np.sum(predicted & ~labels))
    fn = int(np.sum(~predicted & labels))
    tn = int(np.sum(~predicted & ~labels))
    clearance = np.array([checker.check(q[positives[i]])["min_clearance_mm"]
                          for i in range(len(positives))]) if len(positives) <= 5000 else None
    return {
        "positives_total": int(collision.sum()), "negatives_total": int((~collision).sum()),
        "positives_checked": int(len(positives)), "negatives_checked": int(len(negatives)),
        "negative_seed": seed, "true_positive": tp, "false_positive": fp,
        "false_negative": fn, "true_negative": tn,
        "recall": tp / max(1, tp + fn), "precision": tp / max(1, tp + fp),
        "false_positive_rate": fp / max(1, fp + tn),
        "min_clearance_of_positives_mm": None if clearance is None else float(clearance.min()),
    }


def audit(session=DEFAULT_SESSION, *, labels=None, negative_limit=20000):
    session = Path(session)
    checker = SafetyChecker()
    summary = {"checker": {"proxy_path": str(checker.proxy_path),
                           "clearance_margin_mm": checker.clearance_margin_mm,
                           "limits_deg": np.rad2deg(checker.limits_rad).tolist(),
                           "rate_limit_deg_s": checker.rate_limit_deg_s,
                           "characteristic_length_m": checker.characteristic_length_m,
                           "near_singular_ratio": checker.near_singular_ratio}}

    with np.load(session / "local_tcp_preview.npz") as data:
        t = data["source_time_s"]
        q = data["position_preview_rad"]
    dense_t, dense_q = densify(t, q)
    times_ms = []
    collisions = limits = steps = near = workspace_unsupported = 0
    min_clearance = float("inf")
    min_condition = float("inf")
    previous = None
    previous_t = None
    for i in range(len(dense_q)):
        started = perf_counter()
        result = checker.check(dense_q[i], previous, None if previous_t is None else dense_t[i] - previous_t)
        times_ms.append((perf_counter() - started) * 1000.)
        collisions += int(result["self_collision"])
        limits += int(not result["limits_ok"])
        steps += int(not result["step_ok"])
        near += int(result["near_singular"])
        workspace_unsupported += int(result["workspace_support"] is False)
        min_clearance = min(min_clearance, result["min_clearance_mm"])
        min_condition = min(min_condition, result["condition"])
        previous, previous_t = dense_q[i], dense_t[i]
    archived = json.loads((session / "preview_summary.json").read_text())
    timing = summarize_ms(times_ms)
    summary["dense_trajectory"] = {
        "source": str(session), "states": int(len(dense_q)),
        "archived_moveit_dense_collision_states": archived.get("dense_collision_states"),
        "archived_moveit_checked_states": archived.get("full_candidate_checked_states"),
        "self_collision_states": collisions, "limit_violations": limits,
        "step_violations": steps, "all_ok": bool(collisions == limits == steps == 0),
        "matches_archived_moveit": bool(collisions == archived.get("dense_collision_states", -1)),
        "near_singular_frames": near, "workspace_unsupported_frames": workspace_unsupported,
        "min_clearance_mm": float(min_clearance), "min_condition": float(min_condition),
        "check_timing_ms": timing,
        "below_1ms": bool(timing.get("p95_ms", float("inf")) < 1.0),
    }

    sobol = SOFTWARE / "Phase8_Workspace_Analysis/data/joint_samples/sobol.npz"
    flags = SOFTWARE / "Phase8_Workspace_Analysis/data/workspace/collision_flags.npz"
    if sobol.is_file() and flags.is_file():
        with np.load(sobol) as data:
            q_sobol = data["q_rad"]
        with np.load(flags) as data:
            c_sobol = data["self_collision"]
        summary["sobol_100k"] = label_stats(checker, q_sobol, c_sobol, negative_limit)
    if labels is not None:
        with np.load(labels) as data:
            q_lab, c_lab = data["q_rad"], data["self_collision"]
        summary["extra_labels"] = {"path": str(labels),
                                   **label_stats(checker, q_lab, c_lab, negative_limit)}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session", nargs="?", type=Path, default=DEFAULT_SESSION)
    parser.add_argument("--labels", type=Path, default=None)
    parser.add_argument("--negative-limit", type=int, default=20000)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    summary = audit(args.session, labels=args.labels, negative_limit=args.negative_limit)
    text = json.dumps(summary, indent=2, allow_nan=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
