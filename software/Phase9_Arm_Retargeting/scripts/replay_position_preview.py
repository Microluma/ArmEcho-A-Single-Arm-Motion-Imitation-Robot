"""Display the archived, checked TCP path in the isolated RViz model."""

import argparse
import json
from pathlib import Path
import signal
from threading import Event
from time import monotonic

import numpy as np
import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import JointState
from visualization_msgs.msg import Marker, MarkerArray

from preview_recording import marker as make_marker, point

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data/position_preview"
SCOPE = "/phase9/position_preview"
GREEN = (.16, 1., .64)
BLUE = (.25, .76, 1.)
AMBER = (1., .73, .36)


def marker(identifier, kind, position=(0., 0., 0.), color=BLUE, size=.018, frame="base_link"):
    msg = make_marker(identifier, kind, position, color, size)
    msg.header.frame_id = frame
    msg.ns = "phase9_position_preview"
    return msg


def caption(identifier, xyz, text, color=BLUE, size=.026):
    msg = marker(identifier, Marker.TEXT_VIEW_FACING, xyz, color, size)
    msg.text = text
    return msg


def trail(identifier, xyz, color, size, alpha):
    msg = marker(identifier, Marker.LINE_LIST, color=color, size=size)
    msg.color.a = alpha
    for a, b in zip(xyz[:-1], xyz[1:], strict=True):
        if np.isfinite([a, b]).all():
            msg.points.extend([point(a), point(b)])
    return msg


def display_markers(target, actual, tracked, state, playback_s, traces, variant, transition,
                    start_caption=None, posture=False, mapping=None, roll=False, j5_deg=None):
    actual_marker = marker(1, Marker.SPHERE, color=GREEN, size=.019, frame="tcp")
    actual_marker.frame_locked = True
    follow = mapping == "posture_follow"
    if variant == "archived":
        title = "Recorded TCP position preview"
    elif variant == "local-validation":
        title = "Local recording   |   TCP + arm shape" if posture else "Local recording   |   TCP position only"
    elif variant.startswith("filter-"):
        title = f"Wrist low-pass 3 Hz   |   {variant.rsplit('-', 1)[-1]}"
    elif variant.startswith("real-"):
        speed = variant.rsplit("-", 1)[-1]
        condition = "controlled wrist mask" if "-masked-" in variant else "original landmarks"
        title = f"Recorded arm circles   |   {speed} / {condition}"
    elif variant.endswith("-circle"):
        title = f"Continuous arm circles   |   {variant.split('-')[0]}"
    else:
        title = f"Recovery comparison   |   {variant}"
    legend = ("Green  Actual TCP   |   posture follow (J1-J5)" if roll else
              "Green  Actual TCP   |   posture follow (J1-J4)") if follow else "Blue  Raw target   /   Green  Actual TCP"
    if variant.startswith("filter-"):
        legend += "   /   Amber  Filtered target"
    elif variant.endswith("ms"):
        legend += "   /   Amber  Transition"
    msgs = [*traces, actual_marker, caption(
        4, [.0, -.35, .25], title, (.90, .95, .98), .031
    ), caption(5, [.0, -.30, .25], legend, (.83, .90, .96), .023)]
    if start_caption:
        msgs.append(caption(13, [0., -.20, .25], start_caption, (.79, .85, .91), .019))
    goal_marker = marker(0, Marker.SPHERE, color=BLUE, size=.027)
    gap = marker(3, Marker.LINE_STRIP, color=(.88, .90, .93), size=.003)
    interim = marker(9, Marker.SPHERE, color=AMBER, size=.015)
    if tracked and transition is not None and np.linalg.norm(transition - target) > .0001:
        interim.pose.position = point(transition)
    else:
        interim.action = Marker.DELETE
    if tracked and not follow:
        goal_marker.pose.position = point(target)
        goal_marker.color.a = .73
        gap.points = [point(target), point(actual)]
        text = f"{playback_s:.2f} s    |    error {np.linalg.norm(target - actual) * 1000:.1f} mm"
        color = (.87, .92, .94)
    elif tracked:
        goal_marker.action = gap.action = Marker.DELETE
        if roll:
            text = (f"{playback_s:.2f} s  |  posture follow J1-J5  |  J5 {j5_deg:+.1f} deg"
                    if j5_deg is not None else f"{playback_s:.2f} s    |    posture follow J1-J5")
        else:
            text = f"{playback_s:.2f} s    |    posture follow J1-J4"
        color = (.87, .92, .94)
    else:
        goal_marker.action = gap.action = Marker.DELETE
        detail = {
            "calibrating": "calibrating",
            "wrist_overlap": "wrist overlap - holding pose",
            "wrist_reacquiring": "wrist reacquiring - holding pose",
            "wrist_low_confidence": "wrist low confidence - holding pose",
        }.get(state, "low confidence - holding pose")
        text = f"{playback_s:.2f} s    |    {detail}"
        color = AMBER
    msgs.extend([goal_marker, gap, interim, caption(6, [0., -.25, .25], text, color)])
    return MarkerArray(markers=msgs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-delay", type=float, default=1.6)
    parser.add_argument("--variant", choices=["archived", "direct", "100ms", "200ms", "300ms", "normal-circle", "slow-circle", "real-clean-original", "real-clean-half",
                                 "real-masked-original", "real-masked-half",
                                 "filter-clean-original", "filter-clean-half",
                                 "filter-masked-original", "filter-masked-half", "local-validation"],
                        default="archived")
    parser.add_argument("--session-dir", type=Path)
    args = parser.parse_args()
    if not np.isfinite(args.start_delay) or args.start_delay < 0:
        parser.error("Start delay must be nonnegative")
    recovery = args.variant != "archived"
    if (args.variant == "local-validation") != (args.session_dir is not None):
        parser.error("The local-validation variant requires --session-dir")
    if args.session_dir:
        folder = args.session_dir
    elif args.variant.startswith("filter-"):
        folder = PROJECT / "data/wrist_filter"
    elif args.variant.startswith("real-"):
        folder = PROJECT / "data/real_arm_circle"
    elif args.variant.endswith("-circle"):
        folder = PROJECT / "data/continuous_preview"
    else:
        folder = PROJECT / "data/recovery_preview" if recovery else DATA
    info = json.loads((folder / ("preview_summary.json" if args.session_dir else "summary.json")).read_text())
    if recovery and not args.session_dir:
        info = info["variants"][args.variant]
    if info["dense_collision_states"] != 0:
        raise RuntimeError("The archived preview did not pass collision validation")
    archive = f"{args.variant}.npz" if recovery else "recorded_tcp_preview.npz"
    if args.session_dir:
        archive = "local_tcp_preview.npz"
    with np.load(folder / archive) as data:
        times = data["source_time_s"]
        q, goals = data["position_preview_rad"], data["target_shoulder_m"]
        positions, status = data["actual_shoulder_m"], data["status"]
        commands = data["command_shoulder_m"] if "command_shoulder_m" in data.files else None
    t = times - times[0]
    start_caption = None
    posture = args.session_dir is not None and (
        "shape_weight_m" in info or info.get("mapping") == "posture_follow")
    mapping = info.get("mapping")
    follow = mapping == "posture_follow"
    roll = follow and isinstance(info.get("j5"), dict) and info["j5"].get("mode") == "forearm_roll"
    if args.variant == "local-validation":
        angles = ", ".join(f"{angle:g}" for angle in np.round(np.rad2deg(q[0]), 2))
        start_caption = f"Preview start J1-J5: ({angles}) deg"
    # Connect only consecutive valid targets; otherwise the line crosses an occlusion gap.
    traces = ([trail(8, positions, GREEN, .003, .52)] if follow else
              [trail(7, goals, BLUE, .003, .43), trail(8, positions, GREEN, .003, .52)])
    finished = Event()

    def request_stop(_signal, _frame):
        finished.set()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("phase9_recorded_position_replay")
    states = node.create_publisher(JointState, f"{SCOPE}/virtual_joint_states", 10)
    markers = node.create_publisher(MarkerArray, f"{SCOPE}/markers",
                                   QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    start = monotonic() + args.start_delay
    names = [f"J{i}" for i in range(1, 6)]

    def publish():
        wall = max(0., monotonic() - start)
        stamp = min(wall, t[-1])
        k = max(0, int(np.searchsorted(t, stamp, side="right")) - 1)
        positions_in_rviz = [float(np.interp(stamp, t, column)) for column in q.T]
        state = JointState(name=names, position=positions_in_rviz)
        state.header.stamp = node.get_clock().now().to_msg()
        states.publish(state)
        actual = np.array([np.interp(stamp, t, column) for column in positions.T])
        tracked = status[k] == "tracking"
        target = goals[k]
        command = commands[k] if commands is not None else None
        if tracked and k + 1 < len(t) and status[k + 1] == "tracking":
            frac = (stamp - t[k]) / (t[k + 1] - t[k])
            target = target + frac * (goals[k + 1] - target)
            if command is not None:
                command = command + frac * (commands[k + 1] - command)
        markers.publish(display_markers(target, actual, tracked, status[k], stamp, traces,
                                       args.variant, command, start_caption, posture, mapping=mapping,
                                       roll=roll, j5_deg=float(np.rad2deg(np.interp(stamp, t, q[:, 4])))))

    timer = node.create_timer(1 / 40, publish)
    try:
        while not finished.is_set():
            rclpy.spin_once(node, timeout_sec=.1)
    finally:
        node.destroy_timer(timer)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
