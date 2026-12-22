"""Replay the audited simulation path as ROS joint states and RViz markers."""

import argparse
import json
import signal
from threading import Event
from time import monotonic

from geometry_msgs.msg import Point
import numpy as np
import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import JointState
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

from workspace_core import PHASE

FOLDER = PHASE / "data/grasp_paths"
PHASES = ("approach", "reach", "retreat")
CYCLE_PHASES = ("outbound", *PHASES, "return")
NEAR_COLOR = (1., .34, .24)
PHASE_LABELS = {"outbound": "Zero to staging", "return": "Return to zero"}
PALETTE = {
    "outbound": (.63, .71, 1.),
    "return": (.67, .52, 1.),
    "approach": (.17, .73, .98),
    "reach": (.18, .96, .61),
    "retreat": (1., .68, .16),
}


def marker(identifier, kind, xyz=(0., 0., 0.), color=(1., 1., 1.), scale=(.01, .01, .01)):
    msg = Marker()
    msg.header.frame_id = "base_link"
    msg.ns, msg.id = "phase8_grasp", identifier
    msg.type, msg.action = kind, Marker.ADD
    msg.pose.position = Point(x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2]))
    msg.pose.orientation.w = 1.
    msg.color.r, msg.color.g, msg.color.b = color
    msg.color.a = 1.
    msg.scale.x, msg.scale.y, msg.scale.z = scale
    return msg


def point(xyz):
    return Point(x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2]))


def xyz_mm_as_text(xyz):
    return ", ".join(f"{item:.0f}" for item in xyz)


def render_markers(path, phase, idx, caption, goal, condition, elapsed, threshold):
    result = []
    full_cycle = "outbound_time_s" in path
    for i, name in enumerate(PHASES[:2]):
        line = marker(i, Marker.LINE_STRIP, color=PALETTE[name], scale=(.004, .004, .004))
        line.points = [point(p) for p in path[f"{name}_position_m"][::5]]
        line.points.append(point(path[f"{name}_position_m"][-1]))
        result.append(line)
    if full_cycle:
        transfer = phase if phase in PHASE_LABELS else "outbound"
        transit_xyz = path[f"{transfer}_position_m"]
        transit_condition = path[f"{transfer}_condition"]
        route = marker(10, Marker.LINE_STRIP, color=PALETTE[transfer], scale=(.003,) * 3)
        indices = [*range(0, len(transit_xyz) - 1, 6), len(transit_xyz) - 1]
        route.points = [point(transit_xyz[i]) for i in indices]
        route.colors = [
            ColorRGBA(r=color[0], g=color[1], b=color[2], a=1.)
            for color in (NEAR_COLOR if transit_condition[i] >= threshold else PALETTE[transfer] for i in indices)
        ]
        result.append(route)
        result.append(marker(11, Marker.SPHERE, path["outbound_position_m"][0],
                             color=(.94, .94, 1.), scale=(.013,) * 3))
    current = path[f"{phase}_position_m"][idx]
    axis = path[f"{phase}_tool_z"][idx]
    for i, (xyz, color, size) in enumerate((
        (path["approach_position_m"][0], PALETTE["approach"], .014),
        (path["reach_position_m"][0], (.85, .86, .90), .013),
        (path["reach_position_m"][-1], PALETTE["reach"], .017),
    ), start=2):
        result.append(marker(i, Marker.SPHERE, xyz, color=color, scale=(size,) * 3))
    near = full_cycle and condition >= threshold
    active_color = NEAR_COLOR if near else PALETTE[phase]
    arrow = marker(5, Marker.ARROW, color=active_color, scale=(.005, .011, .012))
    arrow.points = [point(current), point(current + .045 * axis)]
    result.append(arrow)
    target_text = marker(6, Marker.TEXT_VIEW_FACING, goal + np.array([.07, .014, .038]),
                         color=(.83, 1., .90), scale=(.017,) * 3)
    target_text.text = "TCP target"
    result.append(target_text)
    lead = marker(9, Marker.LINE_STRIP, color=(.53, .74, .65), scale=(.0014,) * 3)
    lead.points = [point(goal), target_text.pose.position]
    result.append(lead)
    title = marker(7, Marker.TEXT_VIEW_FACING, [0., -.31, .22], scale=(.028,) * 3)
    title.text = caption
    result.append(title)
    status = marker(8, Marker.TEXT_VIEW_FACING, [0., -.264, .22], color=active_color, scale=(.022,) * 3)
    label = PHASE_LABELS.get(phase, phase.capitalize())
    status.text = f"{label}   |   condition {condition:.1f}"
    if full_cycle:
        status.text += f"   |   {elapsed:.2f} s"
        if near:
            status.text += "   |   NEAR SINGULAR"
    result.append(status)
    return MarkerArray(markers=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=("downward", "horizontal"))
    parser.add_argument("--speed", type=float, default=3.)
    parser.add_argument("--hold", choices=CYCLE_PHASES)
    parser.add_argument("--full-cycle", action="store_true")
    parser.add_argument("--start-delay", type=float, default=0.)
    args = parser.parse_args()
    if not np.isfinite(args.speed) or args.speed <= 0:
        parser.error("Playback speed must be positive")
    if not np.isfinite(args.start_delay) or args.start_delay < 0:
        parser.error("Start delay must be nonnegative")
    folder = PHASE / "data/grasp_cycles" if args.full_cycle else FOLDER
    phases = CYCLE_PHASES if args.full_cycle else PHASES
    if args.hold and args.hold not in phases:
        parser.error("Transfer snapshots require --full-cycle")
    with np.load(folder / f"{args.scenario}.npz") as data:
        path = {name: data[name] for name in data.files}
    audit = json.loads((folder / "summary.json").read_text())
    threshold = audit["near_condition_threshold"]
    record = audit["scenarios"][args.scenario]
    goal = np.array(record["target_shoulder_mm"]) / 1000
    world_xyz = xyz_mm_as_text(record["target_display_world_mm"])
    names = [f"J{i}" for i in range(1, 6)]
    finished = Event()

    def request_stop(_signal, _frame):
        finished.set()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("phase8_grasp_replay")
    states = node.create_publisher(JointState, "/phase8_grasp/joint_states", 10)
    markers = node.create_publisher(MarkerArray, "/phase8_grasp/markers",
                                   QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    # Normalize the phases for equally legible RViz previews. The saved data preserve MoveIt timing.
    showing = {"approach": 2.8, "reach": 2.1, "retreat": 3.1}
    if args.full_cycle:
        showing = {phase: path[f"{phase}_time_s"][-1] / args.speed for phase in phases}
    gap = .65 if args.full_cycle else .85
    cycle_offsets = dict(zip(phases, np.cumsum([0., *[path[f"{p}_time_s"][-1] for p in phases[:-1]]]), strict=True))
    start = monotonic() + args.start_delay

    def update():
        if args.hold:
            phase = args.hold
            progress = {"approach": .48, "reach": 1., "retreat": .77, "outbound": .07, "return": .96}[phase]
        else:
            speed = 1. if args.full_cycle else args.speed / 3.
            age = (max(0., monotonic() - start) * speed) % (sum(showing.values()) + len(phases) * gap)
            for phase in phases:
                stop = showing[phase] + gap
                if age <= stop:
                    break
                age -= stop
            progress = min(1., age / showing[phase])
        t = path[f"{phase}_time_s"]
        q = path[f"{phase}_q_rad"]
        stamp = progress * t[-1]
        joints = [float(np.interp(stamp, t, values)) for values in q.T]
        js = JointState(name=names, position=joints)
        js.header.stamp = node.get_clock().now().to_msg()
        states.publish(js)
        idx = min(np.searchsorted(t, stamp), len(t)-1)
        condition = float(np.interp(stamp, t, path[f"{phase}_condition"]))
        caption = f"{args.scenario.capitalize()} grasp   |   target ({world_xyz}) mm"
        markers.publish(render_markers(path, phase, idx, caption, goal, condition,
                                       cycle_offsets[phase] + stamp, threshold))

    timer = node.create_timer(1 / 40, update)
    try:
        while not finished.is_set():
            rclpy.spin_once(node, timeout_sec=.1)
    finally:
        node.destroy_timer(timer)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
