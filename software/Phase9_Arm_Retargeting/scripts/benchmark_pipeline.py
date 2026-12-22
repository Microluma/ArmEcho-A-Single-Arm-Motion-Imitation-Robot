"""Benchmark the Phase 9 imitation pipeline stage by stage on an archived session.

The offline reference input is an archived session directory (default:
assets/local_validation_01_gate) with pose_frames.jsonl and capture.json, plus
the original.avi symlink when the 2D wrist gate needs the image size. The
script times the production `posture_follow_preview.solve` stages through its
optional `timing` dictionary (the algorithm and output are unchanged), checks
the resulting metrics against the archived preview_summary.json, and measures
ROS 2 message construction + publish for the replay topics when ROS is sourced.
The MoveIt state-validity audit is only measured when the service is reachable;
otherwise it is recorded as unmeasured rather than estimated.

Run from software with ROS 2 sourced:

    source /opt/ros/jazzy/setup.bash
    /usr/bin/python3 Phase9_Arm_Retargeting/scripts/benchmark_pipeline.py
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
from time import perf_counter

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
SOFTWARE = PROJECT.parent
PHASE8_SCRIPTS = SOFTWARE / "Phase8_Workspace_Analysis/scripts"
for entry in (SOFTWARE, PHASE8_SCRIPTS, PROJECT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

DEFAULT_SESSION = PROJECT / "assets/local_validation_01_gate"
BUDGET_MS = 1000. / 30.
STAGES = ("read_parse", "gate_track", "setup", "targets_neutral", "calibration",
          "roll_targets", "solve_loop", "evaluate", "densify", "collision_setup",
          "collision_check", "metrics")
ONLINE_STAGES = ("read_parse", "gate_track", "solve_loop")
STARTUP_STAGES = ("setup", "targets_neutral", "calibration", "roll_targets")
OFFLINE_STAGES = ("evaluate", "densify", "collision_setup", "collision_check", "metrics")
# README.md (Phase 9.1): MediaPipe Pose Landmarker Lite inference on CPU.
CITED_INFERENCE_MS = {"p50": 10.6, "p95": 17.2,
                      "source": "Phase9 README.md, Pose Landmarker Lite on CPU (not re-measured here)"}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_info():
    info = {}
    for key, args in (("commit", ("rev-parse", "HEAD")), ("branch", ("rev-parse", "--abbrev-ref", "HEAD")),
                      ("dirty", ("status", "--porcelain"))):
        try:
            result = subprocess.run(["git", "-C", str(SOFTWARE), *args],
                                    capture_output=True, text=True, check=True)
            info[key] = result.stdout.strip()
        except Exception as exc:  # pragma: no cover - git is present in the repo
            info[key] = f"unavailable: {type(exc).__name__}"
    info["dirty"] = bool(info.get("dirty"))
    return info


def cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def memory_total_gib():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / (1024 ** 2), 2)
    except OSError:
        pass
    return None


def host_info():
    import cv2
    import scipy
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "cv2": cv2.__version__,
        "cpu_model": cpu_model(),
        "cpu_count": os.cpu_count(),
        "memory_total_gib": memory_total_gib(),
        "ros_distro": os.environ.get("ROS_DISTRO"),
        "ros_domain_id": os.environ.get("ROS_DOMAIN_ID"),
    }


def summarize_ms(seconds):
    values = np.asarray(list(seconds), dtype=float) * 1000.
    if not len(values):
        return {"n": 0}
    return {
        "n": int(len(values)),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
        "min_ms": float(values.min()),
        "max_ms": float(values.max()),
        "mean_ms": float(values.mean()),
    }


def across_runs_ms(seconds):
    values = np.asarray(list(seconds), dtype=float) * 1000.
    if not len(values):
        return {"n": 0}
    return {
        "n": int(len(values)),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "min_ms": float(values.min()),
        "max_ms": float(values.max()),
    }


def moveit_available(timeout=1.0):
    """Probe /check_state_validity and /move_group/get_parameters on the current domain."""
    try:
        import rclpy
        from moveit_msgs.srv import GetStateValidity
        from rcl_interfaces.srv import GetParameters
    except Exception as exc:
        return False, f"ROS 2 / MoveIt Python modules unavailable: {exc}"
    node = None
    try:
        rclpy.init()
        node = rclpy.create_node("phase9_benchmark_probe")
        validity = node.create_client(GetStateValidity, "/check_state_validity")
        parameters = node.create_client(GetParameters, "/move_group/get_parameters")
        has_validity = validity.wait_for_service(timeout_sec=timeout)
        has_parameters = parameters.wait_for_service(timeout_sec=timeout)
    except Exception as exc:
        return False, f"probe failed: {exc}"
    finally:
        if node is not None:
            node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass
    if has_validity and has_parameters:
        return True, "MoveIt /check_state_validity and /move_group reachable"
    return False, (f"MoveIt service unavailable (/check_state_validity={has_validity}, "
                   f"/move_group/get_parameters={has_parameters})")


def fingerprint(report):
    """The deterministic algorithm outputs that must match the archived summary."""
    roll = report.get("forearm_roll") or {}
    return {
        "frames": report["frames"],
        "trusted_frames": report["trusted_frames"],
        "forearm_roll_valid_frames": roll.get("valid_frames"),
        "forearm_roll_tracked_frames": roll.get("tracked_frames"),
        "j5_mode": report["j5"]["mode"],
        "j5_updated_frames": report["j5"]["updated_frames"],
        "j5_step_limited_frames": report["j5"]["step_limited_frames"],
        "solver_failed_frames": len(report["solver_failed_frames"]),
        "full_candidate_checked_states": report["full_candidate_checked_states"],
        "similarity_full": report["similarity"]["full"],
        "upper_median_deg": report["upper_direction_error_deg"]["median"],
        "upper_p95_deg": report["upper_direction_error_deg"]["p95"],
        "forearm_median_deg": report["forearm_direction_error_deg"]["median"],
        "forearm_p95_deg": report["forearm_direction_error_deg"]["p95"],
        "roll_error_median_deg": (roll.get("error_deg") or {}).get("median"),
        "roll_error_p95_deg": (roll.get("error_deg") or {}).get("p95"),
        "urdf_sha256": report.get("urdf_sha256"),
        "srdf_sha256": report.get("srdf_sha256"),
        "collision_audit": report.get("collision_audit"),
        "full_candidate_collisions": (report["full_candidate_collisions"]
                                      if report.get("collision_audit") == "moveit" else None),
    }


def compare_with_archive(report, archive_path):
    if not archive_path.is_file():
        return {"archive": str(archive_path), "available": False}
    archive = json.loads(archive_path.read_text())
    measured = fingerprint(report)
    expected = fingerprint(archive)
    fields = {}
    all_match = True
    for key, want in expected.items():
        got = measured[key]
        if key in ("full_candidate_collisions", "collision_audit", "urdf_sha256", "srdf_sha256") \
                and report.get("collision_audit") != "moveit":
            fields[key] = {"archive": want, "measured": "not_measured", "match": "not_measured"}
            continue
        if isinstance(want, float) and isinstance(got, (int, float)):
            match = bool(np.isclose(got, want, rtol=1e-9, atol=1e-12))
        else:
            match = got == want
        fields[key] = {"archive": want, "measured": got, "match": match}
        all_match = all_match and match
    return {"archive": str(archive_path), "available": True, "fields": fields,
            "all_match": all_match}


def ros_publish_benchmark(session, repetitions=3, loopback_messages=200):
    """Measure replay message construction + publish per frame on the current ROS domain."""
    result = {"status": "unmeasured", "needed": ["sensor_msgs", "visualization_msgs", "rclpy"]}
    try:
        import rclpy
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from sensor_msgs.msg import JointState
        from visualization_msgs.msg import MarkerArray
        import replay_position_preview as replay
    except Exception as exc:
        result["reason"] = f"{type(exc).__name__}: {exc}"
        return result
    preview = session / "preview_summary.json"
    arrays = session / "local_tcp_preview.npz"
    if not preview.is_file() or not arrays.is_file():
        result["reason"] = "session is missing preview_summary.json or local_tcp_preview.npz"
        return result

    info = json.loads(preview.read_text())
    with np.load(arrays) as data:
        times = data["source_time_s"]
        q = data["position_preview_rad"]
        goals = data["target_shoulder_m"]
        positions = data["actual_shoulder_m"]
        status = data["status"]
    t = times - times[0]
    follow = info.get("mapping") == "posture_follow"
    roll = follow and isinstance(info.get("j5"), dict) and info["j5"].get("mode") == "forearm_roll"
    traces = ([replay.trail(8, positions, replay.GREEN, .003, .52)] if follow else
              [replay.trail(7, goals, replay.BLUE, .003, .43),
               replay.trail(8, positions, replay.GREEN, .003, .52)])
    names = [f"J{i}" for i in range(1, 6)]

    rclpy.init()
    node = rclpy.create_node("phase9_benchmark_publish")
    try:
        states = node.create_publisher(JointState, "/phase9/benchmark/virtual_joint_states", 10)
        markers = node.create_publisher(
            MarkerArray, "/phase9/benchmark/markers",
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        # Give DDS a moment to create the local writers before timing publish calls.
        for _ in range(5):
            rclpy.spin_once(node, timeout_sec=0.01)
        per_run = []
        marker_build = []
        frame_all = []
        for repetition in range(repetitions):
            totals = []
            for stamp in t:
                k = max(0, int(np.searchsorted(t, stamp, side="right")) - 1)
                start = perf_counter()
                positions_in_rviz = [float(np.interp(stamp, t, column)) for column in q.T]
                state = JointState(name=names, position=positions_in_rviz)
                state.header.stamp = node.get_clock().now().to_msg()
                states.publish(state)
                actual = np.array([np.interp(stamp, t, column) for column in positions.T])
                tracked = status[k] == "tracking"
                target = goals[k]
                if tracked and k + 1 < len(t) and status[k + 1] == "tracking":
                    frac = (stamp - t[k]) / (t[k + 1] - t[k])
                    target = target + frac * (goals[k + 1] - target)
                build_start = perf_counter()
                message = replay.display_markers(
                    target, actual, tracked, status[k], float(stamp), traces, "local-validation",
                    None, None, follow, mapping=info.get("mapping"), roll=roll,
                    j5_deg=float(np.rad2deg(np.interp(stamp, t, q[:, 4]))))
                build_dt = perf_counter() - build_start
                markers.publish(message)
                elapsed = perf_counter() - start
                totals.append(elapsed)
                marker_build.append(build_dt)
                frame_all.append(elapsed)
            per_run.append(sum(totals))
        result = {
            "status": "measured",
            "frames": int(len(t)),
            "repetitions": int(repetitions),
            "per_frame_ms": summarize_ms(frame_all),
            "marker_build_ms": summarize_ms(marker_build),
            "per_run_total_ms": across_runs_ms(per_run),
            "per_run_ms_per_frame": across_runs_ms([d / len(t) for d in per_run]),
            "scope": "JointState + MarkerArray construction and rclpy publish on the current ROS domain; "
                     "no subscriber/RViz rendering involved",
            "ros_domain_id": os.environ.get("ROS_DOMAIN_ID"),
        }

        # Local publish -> subscription callback loopback latency (lower bound for ROS transport).
        loopback_topic = "/phase9/benchmark/loopback_joint_states"
        latencies = []
        received = [0]

        def on_message(msg):
            now_ns = node.get_clock().now().nanoseconds
            sent_ns = msg.header.stamp.sec * 10 ** 9 + msg.header.stamp.nanosec
            latencies.append((now_ns - sent_ns) / 1e6)
            received[0] += 1

        subscription = node.create_subscription(JointState, loopback_topic, on_message, 10)
        pub = node.create_publisher(JointState, loopback_topic, 10)
        for _ in range(20):
            rclpy.spin_once(node, timeout_sec=0.01)
        sent = 0
        deadline = perf_counter() + 5.0
        while sent < loopback_messages and perf_counter() < deadline:
            msg = JointState(name=names, position=[0.0] * 5)
            msg.header.stamp = node.get_clock().now().to_msg()
            pub.publish(msg)
            sent += 1
            timeout = perf_counter() + 0.5
            while received[0] < sent and perf_counter() < timeout:
                rclpy.spin_once(node, timeout_sec=0.001)
        result["loopback_latency_ms"] = {
            **summarize_ms([value / 1000. for value in latencies]),
            "sent": sent,
            "received": received[0],
            "scope": "same-process publish -> subscription callback (includes executor dispatch, no RViz)",
        }
        node.destroy_subscription(subscription)
        node.destroy_publisher(pub)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return result


def run_benchmark(session, runs, warmup, audit_mode, skip_ros, output):
    from posture_follow_preview import solve

    session = session.resolve()
    pose_path = session / "pose_frames.jsonl"
    capture_path = session / "capture.json"
    if not pose_path.is_file() or not capture_path.is_file():
        raise SystemExit(f"Session needs pose_frames.jsonl and capture.json: {session}")
    capture = json.loads(capture_path.read_text())

    available, probe_detail = moveit_available()
    if audit_mode == "off":
        use_audit, audit_detail = False, "disabled by --audit off"
    elif audit_mode == "on":
        use_audit, audit_detail = True, "forced by --audit on"
        if not available:
            audit_detail += f" ({probe_detail})"
    else:
        use_audit, audit_detail = available, probe_detail

    archive_compare = None
    records = []
    fingerprints = []
    for index in range(-warmup, runs):
        timing = {}
        load_before = list(os.getloadavg())
        start = perf_counter()
        arrays, report = solve(session, audit=use_audit, timing=timing)
        wall = perf_counter() - start
        load_after = list(os.getloadavg())
        if index < 0:
            continue
        record = {
            "run": index + 1,
            "wall_ms": wall * 1000.,
            "stage_ms": {name: round(timing.get(name, 0.) * 1000., 3)
                         for name in STAGES if name in timing},
            "gate_frames": summarize_ms(timing.get("gate_frames", [])),
            "solve_frames": summarize_ms(timing.get("solve_frames", [])),
            "loadavg_before": [round(value, 2) for value in load_before],
            "loadavg_after": [round(value, 2) for value in load_after],
        }
        records.append(record)
        fingerprints.append(fingerprint(report))
        if archive_compare is None:
            archive_compare = compare_with_archive(report, session / "preview_summary.json")
    frames = records[0]["gate_frames"].get("n", 0)
    for record in records[1:]:
        if record["stage_ms"].keys() != records[0]["stage_ms"].keys():
            raise RuntimeError("Stage set changed between runs")
    for fp in fingerprints[1:]:
        if fp != fingerprints[0]:
            raise RuntimeError("Algorithm outputs changed between unmeasured runs")
    present_stages = [name for name in STAGES if name in records[0]["stage_ms"]]

    stage_aggregate = {}
    for name in present_stages:
        stage_aggregate[name] = across_runs_ms([record["stage_ms"][name] / 1000. for record in records])
        stage_aggregate[name]["ms_per_source_frame_median"] = (
            stage_aggregate[name]["median_ms"] / frames if frames else None)
    # Per-frame samples are summarized per run; the aggregate reports the median
    # of per-run medians / P95 values instead of writing all frames to JSON.
    gate_aggregate = {
        "median_of_run_medians_ms": float(np.median([r["gate_frames"]["median_ms"] for r in records])),
        "median_of_run_p95_ms": float(np.median([r["gate_frames"]["p95_ms"] for r in records])),
        "per_run_medians_ms": [r["gate_frames"]["median_ms"] for r in records],
        "per_run_p95_ms": [r["gate_frames"]["p95_ms"] for r in records],
    }
    solve_aggregate = {
        "median_of_run_medians_ms": float(np.median([r["solve_frames"]["median_ms"] for r in records])),
        "median_of_run_p95_ms": float(np.median([r["solve_frames"]["p95_ms"] for r in records])),
        "per_run_medians_ms": [r["solve_frames"]["median_ms"] for r in records],
        "per_run_p95_ms": [r["solve_frames"]["p95_ms"] for r in records],
    }

    ros_result = {"status": "skipped"} if skip_ros else ros_publish_benchmark(session)

    def stage_ms_median(name):
        return stage_aggregate.get(name, {}).get("median_ms")

    def per_frame_stage(name):
        return stage_aggregate.get(name, {}).get("ms_per_source_frame_median")

    online_measure = {
        "read_parse_avg_ms": per_frame_stage("read_parse"),
        "gate_track_p50_ms": gate_aggregate["median_of_run_medians_ms"],
        "gate_track_p95_ms": gate_aggregate["median_of_run_p95_ms"],
        "solve_loop_p50_ms": solve_aggregate["median_of_run_medians_ms"],
        "solve_loop_p95_ms": solve_aggregate["median_of_run_p95_ms"],
        "ros_publish_p50_ms": (ros_result.get("per_frame_ms", {}).get("median_ms")
                               if ros_result.get("status") == "measured" else None),
        "ros_publish_p95_ms": (ros_result.get("per_frame_ms", {}).get("p95_ms")
                               if ros_result.get("status") == "measured" else None),
    }
    def total(suffix):
        parts = [online_measure["read_parse_avg_ms"],
                 online_measure[f"gate_track_{suffix}_ms"],
                 online_measure[f"solve_loop_{suffix}_ms"]]
        if any(part is None for part in parts):
            return None
        ros_value = online_measure[f"ros_publish_{suffix}_ms"]
        if ros_value is not None:
            parts.append(ros_value)
        return float(sum(parts))
    result = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "host": host_info(),
        "git": git_info(),
        "input": {
            "session": str(session),
            "pose_frames": str(pose_path),
            "pose_frames_sha256": sha256_file(pose_path),
            "capture_json_sha256": sha256_file(capture_path),
            "nominal_fps": capture.get("nominal_fps"),
            "frames": frames,
            "original_avi_present": (session / "original.avi").is_file(),
            "preview_summary_sha256": (sha256_file(session / "preview_summary.json")
                                       if (session / "preview_summary.json").is_file() else None),
        },
        "method": {
            "runs": runs,
            "warmup_runs": warmup,
            "statistics": "per-run stage totals (ms); median and P95 across runs use numpy.percentile "
                          "linear interpolation; per-frame P50/P95 are within each run and the "
                          "aggregate takes the median of per-run values",
            "frame_budget_30fps_ms": BUDGET_MS,
            "online_stages": list(ONLINE_STAGES),
            "startup_stages": list(STARTUP_STAGES),
            "offline_verification_stages": list(OFFLINE_STAGES),
            "instrumentation": "posture_follow_preview.solve(timing=...) and pose_gate.track_signals(timing=...) "
                               "append perf_counter durations; timing=None keeps the production path unchanged",
        },
        "moveit": {
            "probe_available": available,
            "probe_detail": probe_detail,
            "audit_enabled": use_audit,
            "audit_detail": audit_detail,
            "collision_check_status": "measured" if use_audit else "unmeasured",
        },
        "runs": records,
        "aggregate": {
            "stage_totals_ms": stage_aggregate,
            "gate_frames_ms": gate_aggregate,
            "solve_frames_ms": solve_aggregate,
        },
        "ros_publish": ros_result,
        "archive_check": archive_compare,
        "per_frame_budget": {
            "online_measurements_ms": online_measure,
            "ros_publish_included": ros_result.get("status") == "measured",
            "online_without_inference_lower_ms": total("p50"),
            "online_without_inference_upper_ms": total("p95"),
            "cited_inference_ms": CITED_INFERENCE_MS,
            "online_with_cited_inference_p50_ms": total("p50") + CITED_INFERENCE_MS["p50"],
            "online_with_cited_inference_p95_ms": total("p95") + CITED_INFERENCE_MS["p95"],
            "budget_ms": BUDGET_MS,
            "headroom_with_cited_inference_p95_ms": BUDGET_MS - (total("p95") + CITED_INFERENCE_MS["p95"]),
            "note": "startup phases (setup, targets_neutral, calibration, roll_targets) are one-time; "
                    "evaluate/densify/metrics/collision_check are offline batch verification, not per-frame; "
                    "ROS delivery and RViz refresh are not included",
        },
    }
    text = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    if output:
        Path(output).write_text(text + "\n")
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", nargs="?", type=Path, default=DEFAULT_SESSION,
                        help="archived session directory (default: assets/local_validation_01_gate)")
    parser.add_argument("--runs", type=int, default=5, help="measured full runs (default 5, minimum 3)")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--audit", choices=("auto", "on", "off"), default="auto",
                        help="MoveIt collision audit: auto probes /check_state_validity")
    parser.add_argument("--skip-ros", action="store_true",
                        help="skip the ROS message construction + publish benchmark")
    parser.add_argument("--output", type=Path, help="write the JSON result to this path")
    args = parser.parse_args()
    if args.runs < 3:
        parser.error("--runs must be at least 3")
    if args.warmup < 0:
        parser.error("--warmup must be nonnegative")
    run_benchmark(args.session, args.runs, args.warmup, args.audit, args.skip_ros, args.output)


if __name__ == "__main__":
    main()
