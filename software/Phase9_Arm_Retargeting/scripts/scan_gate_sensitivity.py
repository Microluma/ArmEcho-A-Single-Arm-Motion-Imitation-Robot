"""Offline sensitivity scan of the Phase 9 default tracking gate (pose_gate.py).

Runs one-parameter-at-a-time sweeps of the archived validation session and
reports, for every setting, the tracking frame count, state counts, first
tracking frame, segment-direction jumps, and the recomputed posture-follow
S_arm / S_full similarity.

Only reads the archived session (pose_frames.jsonl, capture.json, optional
original.avi for the 2D palm-overlap test) and never modifies it.  The posture
solve is run with ``audit=False`` (no MoveIt state-validity check), so the
similarity comes from the same solver as the default report while collision
checking is intentionally out of scope for this scan.

Example (with ROS sourced only for the posture solve):

    source /opt/ros/jazzy/setup.bash
    cd software/Phase9_Arm_Retargeting
    PYTHONPATH="$PWD/scripts:$PWD/../Phase8_Workspace_Analysis/scripts:$PWD/..:$PYTHONPATH" \
      /usr/bin/python3 scripts/scan_gate_sensitivity.py \
      assets/local_validation_01_gate --out data/gate_sensitivity

Use ``--no-posture`` to skip S_arm / S_full and the solver dependency.
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import csv
from datetime import datetime, timezone
import functools
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from analyze_validation_session import find_hints, read_session  # noqa: E402
import pose_gate  # noqa: E402
from pose_gate import (CLEAN_FRAMES, CONFIDENCE, MAX_CACHE_S, MAX_PALM_DISTANCE,  # noqa: E402
                       MAX_SHOULDER_DRIFT_DEG, NEUTRAL_FRAMES, track_signals)

DEFAULTS = {
    "confidence": CONFIDENCE,
    "neutral_frames": NEUTRAL_FRAMES,
    "max_cache_s": MAX_CACHE_S,
    "max_shoulder_rotation_deg": MAX_SHOULDER_DRIFT_DEG,
    "palm_margin": MAX_PALM_DISTANCE,
    "clean_frames": CLEAN_FRAMES,
}

SCANS = {
    "confidence": [0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80],
    "neutral_frames": [3, 6, 9, 12, 18, 24, 30],
    "palm_margin": [0.06, 0.09, 0.12, 0.15, 0.20],
    "max_cache_s": [0.10, 0.20, 0.30, 0.45, 0.60],
    "max_shoulder_rotation_deg": [5.0, 10.0, 15.0, 25.0, 45.0],
    "clean_frames": [1, 2, 3, 5],
}

JUMP_THRESHOLDS_DEG = (10.0, 20.0, 30.0)


def capture_scale(session):
    """(width, height) for the 2D palm test plus where it came from.

    Prefers original.avi, then the archived ``image_size`` field in
    capture.json / preview_summary.json (available after the ROG-8
    image-scale fix).  Returns None when neither source exists.
    """
    info = {"original_avi_present": False, "image_scale_px": None,
            "image_scale_source": "unavailable"}
    video_path = session / "original.avi"
    try:
        import cv2
    except ImportError:
        cv2 = None
    if video_path.exists():
        info["original_avi_present"] = True
        if cv2 is not None:
            capture = cv2.VideoCapture(str(video_path))
            if capture.isOpened():
                scale = np.array([capture.get(cv2.CAP_PROP_FRAME_WIDTH),
                                  capture.get(cv2.CAP_PROP_FRAME_HEIGHT)], dtype=np.float32)
                capture.release()
                if np.all(scale > 0):
                    info.update(image_scale_px=[float(v) for v in scale],
                                image_scale_source="original.avi")
                    return scale, info
            else:
                capture.release()
    for name in ("capture.json", "preview_summary.json"):
        path = session / name
        if not path.is_file():
            continue
        try:
            value = json.loads(path.read_text()).get("image_size")
            scale = np.asarray(value, dtype=np.float32)
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            continue
        if scale.shape == (2,) and np.isfinite(scale).all() and np.all(scale > 0):
            info.update(image_scale_px=[float(v) for v in scale],
                        image_scale_source=name)
            return scale, info
    return None, info


def segment_continuity(segments, status, t):
    """Direction jumps between consecutive tracking frames (both segments).

    An event is counted only when frames i-1 and i are both ``tracking`` with
    finite segment directions and their timestamp gap is at most 0.1 s (no
    bridging across a dropout).  Each of the two segments contributes its own
    angle per frame pair.
    """
    tracking = status == "tracking"
    angles = []
    dt = np.diff(t)
    for i in range(1, len(t)):
        if not (tracking[i - 1] and tracking[i]) or dt[i - 1] > 0.1:
            continue
        if not (np.isfinite(segments[i - 1]).all() and np.isfinite(segments[i]).all()):
            continue
        dot = np.clip((segments[i - 1] * segments[i]).sum(axis=1), -1.0, 1.0)
        angles.extend(np.rad2deg(np.arccos(dot)).tolist())
    if not angles:
        return {"pairs": 0, "jumps_gt10": 0, "jumps_gt20": 0, "jumps_gt30": 0,
                "median_step_deg": None, "p95_step_deg": None, "max_step_deg": None}
    values = np.asarray(angles)
    return {
        "pairs": int(len(values) // 2),
        "jumps_gt10": int((values > JUMP_THRESHOLDS_DEG[0]).sum()),
        "jumps_gt20": int((values > JUMP_THRESHOLDS_DEG[1]).sum()),
        "jumps_gt30": int((values > JUMP_THRESHOLDS_DEG[2]).sum()),
        "median_step_deg": float(np.median(values)),
        "p95_step_deg": float(np.percentile(values, 95)),
        "max_step_deg": float(values.max()),
    }


def gate_metrics(tracked, t, stages):
    status = tracked["status"]
    counts = Counter(status.tolist())
    tracking = status == "tracking"
    first = int(np.flatnonzero(tracking)[0]) if np.any(tracking) else None
    continuity = segment_continuity(tracked["segments"], status, t)
    row = {
        "tracking_frames": int(tracking.sum()),
        "calibrating": int(counts.get("calibrating", 0)),
        "torso_low_confidence": int(counts.get("torso_low_confidence", 0)),
        "wrist_overlap": int(counts.get("wrist_overlap", 0)),
        "wrist_reacquiring": int(counts.get("wrist_reacquiring", 0)),
        "torso_cached": int((tracked["torso"] == "torso_cached").sum()),
        "first_tracking_frame": first,
        "first_tracking_time_s": float(t[first]) if first is not None else None,
        **continuity,
    }
    for name, value in counts.items():
        row[f"status_{name}"] = int(value)
    for stage in dict.fromkeys(stages):
        row[f"tracking_{stage}"] = int((tracking & (stages == stage)).sum())
    return row


def archived_counts(session):
    path = session / "diagnostic_summary.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    counts = Counter()
    for block in data.get("counts_by_stage", {}).values():
        counts.update(block)
    return {
        "tracking_frames": counts.get("tracking", 0),
        "calibrating": counts.get("calibrating", 0),
        "torso_low_confidence": counts.get("torso_low_confidence", 0),
        "wrist_overlap": counts.get("wrist_overlap", 0),
        "wrist_reacquiring": counts.get("wrist_reacquiring", 0),
        "torso_cached": data.get("gate", {}).get("torso_cache_frames"),
    }


def run_track(frames, hints, t, scale, params):
    started = time.perf_counter()
    tracked = track_signals(frames, hints, t, scale, **params)
    return tracked, time.perf_counter() - started


def posture_similarity(session, frames, hints, t, scale, params, neutral_frames):
    """Run the default posture solve under ``params``; returns similarity + timing.

    posture_follow_preview.solve() takes the gate parameters from module
    constants, so the scan patches only the three module attributes it uses:
    track_signals (gate params), image_scale (explicit scale / None) and
    settings (neutral window).  No production file is modified.
    """
    import posture_follow_preview

    original_track = posture_follow_preview.track_signals
    original_scale = posture_follow_preview.image_scale
    original_settings = posture_follow_preview.settings

    try:
        posture_follow_preview.track_signals = functools.partial(track_signals, **params)
        posture_follow_preview.image_scale = lambda _session: scale

        def settings_with_neutral():
            preview_cfg, upright = original_settings()
            preview_cfg = copy.deepcopy(preview_cfg)
            preview_cfg["neutral_frames"] = neutral_frames
            return preview_cfg, upright

        posture_follow_preview.settings = settings_with_neutral
        started = time.perf_counter()
        arrays, report = posture_follow_preview.solve(session, audit=False)
        elapsed = time.perf_counter() - started
    finally:
        posture_follow_preview.track_signals = original_track
        posture_follow_preview.image_scale = original_scale
        posture_follow_preview.settings = original_settings
    similarity = report["similarity"]
    return {
        "s_arm": similarity["arm_shape"],
        "s_full": similarity["full"],
        "s_upper": similarity["upper"],
        "s_forearm": similarity["forearm"],
        "s_elbow": similarity["elbow"],
        "s_roll": similarity["roll"],
        "posture_trusted_frames": report["trusted_frames"],
        "posture_frames": report["frames"],
        "roll_tracked_frames": (report.get("forearm_roll") or {}).get("tracked_frames"),
        "roll_error_median_deg": ((report.get("forearm_roll") or {}).get("error_deg") or {}).get("median"),
        "roll_error_p95_deg": ((report.get("forearm_roll") or {}).get("error_deg") or {}).get("p95"),
        "j5_updated_frames": report["j5"]["updated_frames"],
        "posture_elapsed_s": elapsed,
    }, arrays, report


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-posture", action="store_true",
                        help="skip S_arm / S_full (no ROS or solver dependency)")
    parser.add_argument("--scans", default=",".join(SCANS),
                        help="comma-separated scan names (default: all)")
    args = parser.parse_args()

    session = args.session.resolve()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    selected = [name.strip() for name in args.scans.split(",") if name.strip()]
    unknown = [name for name in selected if name not in SCANS]
    if unknown:
        raise SystemExit(f"Unknown scan(s): {unknown}")

    frames, t, stages = read_session(session)
    hints, hint_source = find_hints(session, frames)
    scale, material_info = capture_scale(session)
    material_info.update({
        "session": str(args.session),
        "frames": len(frames),
        "hints_source": hint_source,
        "hand_hints_present": pose_gate.has_hand_hints(hints, "right"),
        "image_scale_available": scale is not None,
        "palm_gate_effective": bool(scale is not None and pose_gate.has_hand_hints(hints, "right")),
    })
    if material_info["image_scale_available"]:
        material_info["image_scale_px"] = [float(v) for v in scale]
    if scale is not None:
        print(f"materials: {len(frames)} frames, scale={scale.tolist()}, "
              f"hand_hints={material_info['hand_hints_present']}", flush=True)
    else:
        print("WARNING: original.avi missing/unreadable; image_scale is None and the "
              "2D palm-overlap gate falls back to the confidence-only path.", flush=True)

    rows = []
    total_started = time.perf_counter()

    baseline_tracked, baseline_track_s = run_track(frames, hints, t, scale, DEFAULTS)
    baseline_row = {
        "scan": "baseline", "value": None, **DEFAULTS,
        **gate_metrics(baseline_tracked, t, stages),
        "track_elapsed_s": baseline_track_s,
    }
    archived = archived_counts(session)
    archive_check = {"archived": archived, "actual": {
        key: baseline_row[key] for key in (archived or {})}}
    archive_check["match"] = bool(archived and all(
        archived[key] == archive_check["actual"][key] for key in archived))

    if not args.no_posture:
        posture_row, _arrays, posture_report = posture_similarity(
            session, frames, hints, t, scale, DEFAULTS, DEFAULTS["neutral_frames"])
        baseline_row.update(posture_row)
        archived_preview_path = session / "preview_summary.json"
        if archived_preview_path.is_file():
            archived_preview = json.loads(archived_preview_path.read_text())
            expected_sim = archived_preview.get("similarity", {})
            archive_check["similarity_archived"] = {
                "arm_shape": expected_sim.get("arm_shape"),
                "full": expected_sim.get("full")}
            archive_check["similarity_match"] = bool(
                expected_sim.get("arm_shape") is not None
                and abs(expected_sim["arm_shape"] - posture_row["s_arm"]) < 1e-12
                and abs(expected_sim["full"] - posture_row["s_full"]) < 1e-12)
        print(f"baseline: tracking={baseline_row['tracking_frames']} "
              f"torso_cached={baseline_row['torso_cached']} archive_match={archive_check['match']} "
              f"s_arm={baseline_row.get('s_arm'):.6f} s_full={baseline_row.get('s_full'):.6f}", flush=True)
    else:
        print(f"baseline: tracking={baseline_row['tracking_frames']} "
              f"torso_cached={baseline_row['torso_cached']} archive_match={archive_check['match']}", flush=True)
    rows.append(baseline_row)

    scan_rows = {}
    for scan_name in selected:
        recorded = []
        for value in SCANS[scan_name]:
            params = {**DEFAULTS, scan_name: value}
            if scan_name == "max_cache_s":
                params[scan_name] = float(value)
            tracked, track_s = run_track(frames, hints, t, scale, params)
            row = {"scan": scan_name, "value": value, **params,
                   **gate_metrics(tracked, t, stages),
                   "track_elapsed_s": track_s}
            if not args.no_posture:
                if not np.any(tracked["status"] == "tracking"):
                    row.update({"s_arm": None, "s_full": None,
                                "posture_error": "no tracking frames"})
                else:
                    try:
                        posture_row, _arrays, _report = posture_similarity(
                            session, frames, hints, t, scale, params, params["neutral_frames"])
                        row.update(posture_row)
                    except Exception as error:  # keep the sweep going; record the failure
                        row.update({"s_arm": None, "s_full": None,
                                    "posture_error": f"{type(error).__name__}: {error}"})
            rows.append(row)
            recorded.append(row)
            extra = ""
            if not args.no_posture:
                if row.get("s_arm") is not None:
                    extra = f" s_arm={row['s_arm']:.6f} s_full={row['s_full']:.6f}"
                else:
                    extra = f" posture=skipped ({row.get('posture_error')})"
            print(f"{scan_name}={value}: tracking={row['tracking_frames']} "
                  f"jumps>20={row['jumps_gt20']} first={row['first_tracking_frame']} "
                  f"torso_cached={row['torso_cached']}{extra} "
                  f"({row['track_elapsed_s'] + row.get('posture_elapsed_s', 0):.1f}s)", flush=True)
        scan_rows[scan_name] = recorded

    columns = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    csv_path = output / "gate_sensitivity.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: ("" if row.get(key) is None else row.get(key))
                             for key in columns})

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "command": " ".join([Path(sys.executable).name, *sys.argv]),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "materials": material_info,
        "defaults": DEFAULTS,
        "posture_audit": "skipped (posture_follow_preview.solve(audit=False)); "
                         "MoveIt collision/state validity not rechecked",
        "archive_check": archive_check,
        "baseline": baseline_row,
        "scans": scan_rows,
        "elapsed_s": time.perf_counter() - total_started,
    }
    json_path = output / "gate_sensitivity.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {csv_path} and {json_path} in {summary['elapsed_s']:.1f}s", flush=True)
    if not archive_check["match"]:
        raise SystemExit("Baseline does not match archived diagnostic_summary.json counts")
    if (not args.no_posture) and archive_check.get("similarity_match") is False:
        raise SystemExit("Baseline posture similarity does not match archived preview_summary.json")


if __name__ == "__main__":
    main()
