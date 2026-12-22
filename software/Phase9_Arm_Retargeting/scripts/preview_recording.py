"""Publish recorded human skeleton and an abstract wrist displacement for RViz."""

import argparse
import json
import math
from pathlib import Path
import signal
from threading import Event
from time import monotonic

from geometry_msgs.msg import Point
import numpy as np
import rclpy
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray

from human_arm import DiagnosticPreview, EDGES, measure_arm, read_frames

FRAME = "phase9_preview"
ANCHOR = np.array([.65, 0., -.22])
GRAY = (.62, .70, .78)
BLUE = (.27, .73, 1.)
GREEN = (.19, .98, .65)


def point(xyz):
    return Point(x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2]))


def marker(identifier, kind, position=(0., 0., 0.), color=GRAY, size=.018):
    msg = Marker()
    msg.header.frame_id = FRAME
    msg.ns, msg.id = "phase9", identifier
    msg.type, msg.action = kind, Marker.ADD
    msg.pose.position = point(position)
    msg.pose.orientation.w = 1.
    msg.scale.x = msg.scale.y = msg.scale.z = size
    msg.color.r, msg.color.g, msg.color.b = color
    msg.color.a = 1.
    return msg


def label(identifier, position, text, color=GRAY, size=.042):
    msg = marker(identifier, Marker.TEXT_VIEW_FACING, position, color, size)
    msg.text = text
    return msg


def make_markers(frame, body, target, side, previous_ids):
    points = body.get("points_body_m", {})
    skeleton = marker(1, Marker.LINE_LIST, size=.013)
    selected = marker(2, Marker.LINE_LIST, color=BLUE, size=.023)
    for a, b in EDGES:
        if a in points and b in points:
            lane = selected if a.startswith(side) and b.startswith(side) and not a.endswith("hip") and not b.endswith("hip") else skeleton
            lane.points.extend([point(points[a]), point(points[b])])
    joints = marker(3, Marker.SPHERE_LIST, color=BLUE, size=.033)
    joints.points = [point(xyz) for xyz in points.values()]
    origin = marker(4, Marker.SPHERE, ANCHOR, GRAY, .024)
    axes = [
        ("Right", [.16, 0, 0], (.96, .34, .31)),
        ("Forward", [0, .16, 0], (.37, .73, .96)),
        ("Up", [0, 0, .16], (.38, .92, .62)),
    ]
    markers = [
        skeleton, selected, joints, origin,
        label(10, [0, 0, .21], "Torso-relative skeleton", BLUE),
        label(11, ANCHOR + [0., 0., .36], "Virtual wrist displacement", GREEN),
        label(12, [.17, 0, -.67],
              f"{side.title()} arm   |   {target['status'].replace('_', ' ')}   |   {frame['source_time_ms'] / 1000:.2f} s"),
    ]
    for i, (name, delta, color) in enumerate(axes):
        tip = ANCHOR + delta
        axis = marker(20 + i, Marker.LINE_STRIP, color=color, size=.006)
        axis.points = [point(ANCHOR), point(tip)]
        markers.extend([axis, label(30 + i, tip, name, color, size=.023)])
    displ = target["displacement_m"]
    if displ is not None:
        endpoint = ANCHOR + displ
        vector = marker(5, Marker.LINE_STRIP, color=GREEN, size=.011)
        vector.points = [point(ANCHOR), point(endpoint)]
        detail = ", ".join(f"{value * 1000:+.0f}" for value in displ)
        markers.extend([
            vector, marker(6, Marker.SPHERE, endpoint, GREEN, .040),
            label(13, ANCHOR + [0, 0, .28], f"R/F/U ({detail}) mm", GREEN, .034),
        ])
    active_ids = {msg.id for msg in markers}
    for stale in previous_ids - active_ids:
        deleted = marker(stale, Marker.SPHERE)
        deleted.action = Marker.DELETE
        markers.append(deleted)
    return MarkerArray(markers=markers), active_ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--side", choices=["left", "right"], default="right")
    parser.add_argument("--confidence", type=float, default=.6)
    parser.add_argument("--neutral-frames", type=int, default=12)
    parser.add_argument("--start-delay", type=float, default=1.5)
    args = parser.parse_args()
    if not 0 <= args.confidence <= 1 or args.neutral_frames < 1 or not math.isfinite(args.start_delay) or args.start_delay < 0:
        parser.error("Check confidence, neutral frames and start delay")
    finished = Event()

    def request_stop(_signal, _frame):
        finished.set()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("phase9_human_arm_preview")
    landmarks = node.create_publisher(String, "/phase9/human_pose", 10)
    diagnostics = node.create_publisher(String, "/phase9/diagnostics", 10)
    display = node.create_publisher(MarkerArray, "/phase9/markers", 10)

    preview = DiagnosticPreview(args.neutral_frames)
    previous_ids = set()
    try:
        if finished.wait(args.start_delay):
            return
        started = monotonic()
        with args.recording.open(encoding="utf-8") as file:
            first_stamp = None
            for frame in read_frames(file):
                stamp = frame["source_time_ms"]
                if first_stamp is None:
                    first_stamp = stamp
                if finished.wait(max(0, started + (stamp - first_stamp) / 1000 - monotonic())):
                    break
                landmarks.publish(String(data=json.dumps(frame, allow_nan=False)))
                body = measure_arm(frame, args.side, args.confidence)
                target = preview.update(body)
                displacement = target["displacement_m"]
                diagnostics.publish(String(data=json.dumps({
                    "frame_id": frame["frame_id"], "source_time_ms": stamp, "side": args.side,
                    "status": target["status"], "elbow_flexion_deg": body.get("elbow_flexion_deg"),
                    "wrist_displacement_m": displacement.tolist() if displacement is not None else None,
                })))
                message, previous_ids = make_markers(frame, body, target, args.side, previous_ids)
                display.publish(message)
        finished.wait(.25)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
