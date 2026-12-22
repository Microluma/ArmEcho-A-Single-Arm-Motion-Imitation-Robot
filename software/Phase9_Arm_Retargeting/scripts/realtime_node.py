"""Online Phase 9 node: pose JSONL -> PostureEngine -> joints (RT-03).

Reads `phase9.human_pose.v1` JSONL from stdin (default), a file (`--poses`), or a
spawned `vision_stream.py` subprocess (`--spawn-video` / `--spawn-camera`).
A reader thread keeps only the newest unprocessed record in a `LatestMailbox`
(older frames are dropped and counted), the main loop advances the incremental
`PostureEngine` (RT-01) and, unless `--no-ros`, publishes JointState and a
status MarkerArray on `/phase9/realtime/*`.  At the end a latency summary is
written to `--out` (or printed).

Latency is measured from `capture_monotonic_ns` (same-host CLOCK_MONOTONIC from
vision_stream) to the end of engine processing; per-stage timings come from the
engine timing hooks.  Works without ROS (`--no-ros`) and without MediaPipe.

Example:
    /usr/bin/python3 Phase9/scripts/realtime_node.py --spawn-camera 0 --out summary.json
    /usr/bin/python3 Phase9/scripts/realtime_node.py --no-ros --poses poses.jsonl --pace 1.0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from threading import Thread
from time import monotonic, monotonic_ns, perf_counter, sleep

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from latest_mailbox import LatestMailbox  # noqa: E402
from online_safety import SafetyChecker  # noqa: E402
from realtime_bench import summarize_ms  # noqa: E402
from realtime_engine import (DEFAULT_PREDICT_DAMPING, DEFAULT_PREDICT_MAX_LEAD_DEG,  # noqa: E402
                             DEFAULT_PREDICT_TAU_S, PostureEngine)

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_NAMESPACE = "/phase9/realtime"
DEFAULT_MODEL = PROJECT / "assets/pose_landmarker_lite.task"
STAGE_KEYS = ("gate_ms", "roll_ms", "calibrate_ms", "filter_ms", "solve_ms", "total_ms")


class PoseReader(Thread):
    """Read JSONL pose records into a mailbox; optional pacing by source time."""

    def __init__(self, stream, mailbox, *, speed=0.0):
        super().__init__(name="pose-reader", daemon=True)
        self.stream = stream
        self.mailbox = mailbox
        self.speed = speed
        self.lines = 0
        self.malformed = 0
        self.error = None

    def run(self):
        first_ms = None
        start = monotonic()
        try:
            for raw in self.stream:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    record = json.loads(raw)
                except json.JSONDecodeError:
                    self.malformed += 1
                    continue
                stamp_ms = record.get("source_time_ms")
                if self.speed > 0 and isinstance(stamp_ms, (int, float)):
                    if first_ms is None:
                        first_ms = stamp_ms
                    delay = start + (stamp_ms - first_ms) / 1000. / self.speed - monotonic()
                    if delay > 0:
                        sleep(delay)
                record["_recv_ns"] = monotonic_ns()
                self.lines += 1
                if not self.mailbox.put(record):
                    break
        except Exception as exc:  # pragma: no cover - stream/pipe failure
            self.error = repr(exc)
        finally:
            self.mailbox.close()


def _open_ros(namespace):
    """Create the ROS 2 node/publishers, or return None when unavailable."""
    try:
        import rclpy
        from sensor_msgs.msg import JointState
        from visualization_msgs.msg import Marker, MarkerArray
    except Exception as exc:
        print(f"realtime_node: ROS disabled ({exc})", file=sys.stderr, flush=True)
        return None
    rclpy.init()
    node = rclpy.create_node("phase9_realtime_node")
    joint_pub = node.create_publisher(JointState, f"{namespace}/joint_states", 10)
    marker_pub = node.create_publisher(MarkerArray, f"{namespace}/markers", 10)
    return {"rclpy": rclpy, "node": node, "joint_pub": joint_pub, "marker_pub": marker_pub,
            "JointState": JointState, "Marker": Marker, "MarkerArray": MarkerArray}


def _publish(ros, q, status, age_ms):
    msg = ros["JointState"]()
    msg.header.stamp = ros["node"].get_clock().now().to_msg()
    msg.name = [f"J{i}" for i in range(1, 6)]
    msg.position = [float(value) for value in q]
    ros["joint_pub"].publish(msg)
    marker = ros["Marker"]()
    marker.header.frame_id = "base_link"
    marker.header.stamp = msg.header.stamp
    marker.ns = "phase9_realtime"
    marker.id = 0
    marker.type = ros["Marker"].TEXT_VIEW_FACING
    marker.action = ros["Marker"].ADD
    marker.pose.position.x = 0.
    marker.pose.position.y = -0.35
    marker.pose.position.z = 0.25
    marker.scale.z = 0.03
    marker.color.r = 0.88
    marker.color.g = 0.92
    marker.color.b = 0.96
    marker.color.a = 1.0
    detail = status if age_ms is None else f"{status} | {age_ms:.0f} ms"
    marker.text = f"online | {detail}"
    ros["marker_pub"].publish(ros["MarkerArray"](markers=[marker]))


def run_node(stream, *, out=None, no_ros=True, max_frames=None, namespace=DEFAULT_NAMESPACE,
             image_scale=None, speed=0.0, engine_kwargs=None, spawn=None, safety=True,
             clearance_margin_mm=None):
    """Consume a pose stream through the engine; returns the latency summary dict."""
    timings = []
    kwargs = dict(engine_kwargs or {})
    kwargs.setdefault("image_scale", None if image_scale is None else np.asarray(image_scale, dtype=np.float32))
    engine = PostureEngine(timing=timings, **kwargs)
    checker = SafetyChecker(clearance_margin_mm=clearance_margin_mm) if safety else None
    mailbox = LatestMailbox()
    reader = PoseReader(stream, mailbox, speed=speed)
    ros = None if no_ros else _open_ros(namespace)
    reader.start()

    processed = 0
    statuses = []
    ages_ms, queue_ms, safety_ms = [], [], []
    safety_checks = blocked = 0
    violation_counts = {"joint_limits": 0, "step_window": 0, "self_collision": 0}
    near_singular_frames = workspace_unsupported = 0
    min_clearance = float("inf")
    min_condition = float("inf")
    previous_q = previous_stamp = last_safe_q = None
    first_time = last_time = None
    first_proc = last_proc = None
    start_wall = monotonic()
    try:
        while True:
            if max_frames is not None and processed >= max_frames:
                break
            record = mailbox.take(timeout=0.1)
            if record is None:
                if mailbox.drained():
                    break
                if spawn is not None and spawn.poll() is not None and not reader.is_alive():
                    break
                continue
            if engine.image_scale is None and record.get("image_size"):
                engine.image_scale = np.asarray(record["image_size"], dtype=np.float32)
            stamp = record["source_time_ms"] / 1000.
            first_time = stamp if first_time is None else first_time
            last_time = stamp
            process_start = monotonic_ns()
            result = engine.step(record, record, stamp)
            q = result["q_rad"]
            publish_q = q
            if checker is not None and q is not None:
                safety_started = monotonic_ns()
                checked = checker.check(q, previous_q,
                                        None if previous_stamp is None else stamp - previous_stamp)
                safety_ms.append((monotonic_ns() - safety_started) / 1e6)
                safety_checks += 1
                min_clearance = min(min_clearance, checked["min_clearance_mm"])
                min_condition = min(min_condition, checked["condition"])
                near_singular_frames += int(checked["near_singular"])
                workspace_unsupported += int(checked["workspace_support"] is False)
                if checked["ok"]:
                    last_safe_q = q
                else:
                    blocked += 1
                    for reason in checked["violations"]:
                        violation_counts[reason] = violation_counts.get(reason, 0) + 1
                    publish_q = last_safe_q
                previous_q, previous_stamp = q, stamp
            process_end = monotonic_ns()
            if first_proc is None:
                first_proc = process_start
            last_proc = process_end
            queue_ms.append(max(0., (process_start - record["_recv_ns"]) / 1e6))
            capture_ns = record.get("capture_monotonic_ns")
            age = None if capture_ns is None else (process_end - int(capture_ns)) / 1e6
            if age is not None:
                ages_ms.append(age)
            if ros is not None and publish_q is not None:
                _publish(ros, publish_q, result["status"], age)
            statuses.append(result["status"])
            processed += 1
    finally:
        reader.join(timeout=1.0)
        if spawn is not None and spawn.poll() is None:
            spawn.terminate()
            try:
                spawn.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                spawn.kill()
        if ros is not None:
            ros["node"].destroy_node()
            ros["rclpy"].shutdown()

    wall_span = max(1e-9, monotonic() - start_wall)
    active_span = (max(1e-9, (last_proc - first_proc) / 1e9)
                   if first_proc is not None and processed > 1 else wall_span)
    counts = {}
    for status in statuses:
        counts[status] = counts.get(status, 0) + 1
    summary = {
        "processed": processed, "frames_read": reader.lines, "malformed_lines": reader.malformed,
        "dropped_by_queue": mailbox.replaced, "max_frames": max_frames,
        "calibrated": engine.calibrated, "calibration": engine.calibration,
        "status_counts": counts, "solver_failed_frames": engine.solver_failed_frames,
        "latency_ms": {
            "end_to_end_from_capture": summarize_ms(ages_ms),
            "queue_wait": summarize_ms(queue_ms),
            "engine_total": summarize_ms(item["total_ms"] for item in timings)},
        "stages_ms": {key[:-3]: summarize_ms(item[key] for item in timings) for key in STAGE_KEYS},
        "pacing": {"first_source_time_s": first_time, "last_source_time_s": last_time,
                   "wall_span_s": wall_span, "active_span_s": active_span,
                   "processed_hz": processed / active_span},
        "ros": {"enabled": ros is not None, "namespace": namespace},
        "compensation": {"predict_s": engine.predict_s, "damping": engine.predict_damping,
                         "tau_s": engine.predict_tau_s,
                         "max_lead_deg": engine.predict_max_lead_deg,
                         "enabled": engine.predict_s > 0.0},
        "retargeting": {"side": engine.side, "mirror": engine.mirror,
                        "front_flip": engine.front_flip, "elbow_branch": engine.elbow_branch,
                        "neutral_frames": engine.neutral_frames,
                        "calibrate_j5_zero": engine.calibrate_j5_zero,
                        "wrist_gate": engine.gate.wrist_gate,
                        "j5_reference_deg": float(engine._j5_reference)},
        "image_scale": None if engine.image_scale is None
        else [float(x) for x in engine.image_scale],
        "safety": {
            "enabled": checker is not None, "checks": safety_checks,
            "blocked_frames": blocked, "violations": violation_counts,
            "min_clearance_mm": float(min_clearance) if safety_checks else None,
            "min_condition": float(min_condition) if safety_checks else None,
            "near_singular_frames": near_singular_frames,
            "workspace_unsupported_frames": workspace_unsupported,
            "timing_ms": summarize_ms(safety_ms),
            "clearance_margin_mm": None if checker is None else checker.clearance_margin_mm,
        },
    }
    if reader.error:
        summary["reader_error"] = reader.error
    if spawn is not None:
        summary["vision_returncode"] = spawn.returncode
    if out is not None:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def _spawn_vision(args):
    cmd = [str(args.vision_python), str(SCRIPTS / "vision_stream.py"), "--model", str(args.model)]
    if args.spawn_video is not None:
        cmd += ["--video", str(args.spawn_video)]
    else:
        cmd += ["--camera-index", str(args.spawn_camera)]
        if args.camera_width:
            cmd += ["--camera-width", str(args.camera_width)]
        if args.camera_height:
            cmd += ["--camera-height", str(args.camera_height)]
        if args.fourcc:
            cmd += ["--fourcc", args.fourcc]
    if args.vision_max_frames:
        cmd += ["--max-frames", str(args.vision_max_frames)]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, bufsize=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-ros", action="store_true", help="skip ROS 2 publishing")
    parser.add_argument("--no-safety", action="store_true",
                        help="disable the online limits / collision / singularity check")
    parser.add_argument("--clearance-margin-mm", type=float, default=None,
                        help="override the self-collision clearance margin (default from safety asset)")
    parser.add_argument("--out", type=Path, default=None, help="write the summary JSON here")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--namespace", default=DEFAULT_NAMESPACE)
    parser.add_argument("--image-scale", nargs=2, type=float, default=None, metavar=("W", "H"),
                        help="capture pixel size for the 2D wrist gate (else taken from pose records)")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--poses", type=Path, help="read pose JSONL from this file instead of stdin")
    source.add_argument("--spawn-video", type=Path)
    source.add_argument("--spawn-camera", type=int)
    parser.add_argument("--pace", type=float, default=0.0,
                        help="with --poses: replay at this speed factor (0 = as fast as possible)")
    parser.add_argument("--vision-python", type=Path,
                        default=PROJECT / ".venv/bin/python")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--vision-max-frames", type=int, default=None)
    parser.add_argument("--camera-width", type=int, default=None)
    parser.add_argument("--camera-height", type=int, default=None)
    parser.add_argument("--fourcc", default=None)
    parser.add_argument("--predict-s", type=float, default=0.0,
                        help="RT-07 velocity-feed-forward lead time in seconds (0 = off)")
    parser.add_argument("--predict-damping", type=float, default=DEFAULT_PREDICT_DAMPING,
                        help="lead damping factor in [0, 1] (default 0.5)")
    parser.add_argument("--predict-tau", type=float, default=DEFAULT_PREDICT_TAU_S,
                        help="EMA time constant for joint velocity estimate (seconds)")
    parser.add_argument("--predict-max-lead-deg", type=float, default=DEFAULT_PREDICT_MAX_LEAD_DEG,
                        help="clip on per-joint prediction lead (degrees)")
    parser.add_argument("--side", choices=("right", "left"), default=None,
                        help="human arm side to read (default: right, matching position_preview.yaml)")
    parser.add_argument("--mirror", action="store_true",
                        help="mirror targets left-right and negate forearm roll for the left-handed robot arm")
    parser.add_argument("--front-flip", action="store_true",
                        help="turn targets 180 deg about the robot vertical axis (front is opposite "
                             "current reach); can saturate geometric limits on the archived session")
    parser.add_argument("--elbow-branch", choices=("any", "positive", "negative"), default="any",
                        help="restrict J4 to one side of the straight-elbow pose (negative = left-arm natural flex)")
    parser.add_argument("--neutral-frames", type=int, default=None,
                        help="gate calibration frames (default from position_preview.yaml); "
                             "small windows are flagged in the summary")
    parser.add_argument("--calibrate-j5-zero", action="store_true",
                        help="align J5 reference with the directed (mirrored) human neutral hand axis (mod 360 deg)")
    parser.add_argument("--no-wrist-gate", dest="wrist_gate", action="store_false", default=True,
                        help="disable the 2D wrist confidence/palm-overlap gate (synthetic/smoothed sessions)")
    args = parser.parse_args()
    engine_kwargs = {"predict_s": args.predict_s, "predict_damping": args.predict_damping,
                     "predict_tau_s": args.predict_tau, "predict_max_lead_deg": args.predict_max_lead_deg,
                     "mirror": args.mirror, "front_flip": args.front_flip,
                     "elbow_branch": args.elbow_branch, "calibrate_j5_zero": args.calibrate_j5_zero,
                     "wrist_gate": args.wrist_gate}
    if args.side is not None:
        engine_kwargs["side"] = args.side
    if args.neutral_frames is not None:
        engine_kwargs["neutral_frames"] = args.neutral_frames

    spawn = None
    handle = None
    try:
        if args.poses is not None:
            handle = args.poses.open(encoding="utf-8")
            stream = handle
        elif args.spawn_video is not None or args.spawn_camera is not None:
            spawn = _spawn_vision(args)
            stream = spawn.stdout
        else:
            stream = sys.stdin
        summary = run_node(stream, out=args.out, no_ros=args.no_ros, max_frames=args.max_frames,
                           namespace=args.namespace, image_scale=args.image_scale,
                           speed=args.pace if args.poses is not None else 0.0, spawn=spawn,
                           safety=not args.no_safety,
                           clearance_margin_mm=args.clearance_margin_mm,
                           engine_kwargs=engine_kwargs)
    finally:
        if handle is not None:
            handle.close()
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
