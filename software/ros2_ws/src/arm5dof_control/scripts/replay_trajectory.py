#!/usr/bin/env python3
"""Send position commands to the arm5dof mock ros2_control chain and measure tracking.

Two controllers are supported:
  jtrajectory       /arm_controller (joint_trajectory_controller/JointTrajectoryController)
                    action /arm_controller/follow_joint_trajectory; error is taken from
                    /arm_controller/controller_state (reference vs feedback per cycle).
  forward_position  /position_controller (ForwardCommandController)
                    topic /position_controller/commands (Float64MultiArray); error is taken
                    from /joint_states.

Archive format (JSONL, see export_trajectory_archive.py):
  {"schema": "arm5dof.joint_trajectory.v1", "joints": ["J1", ...], ...}
  {"t_s": 0.0333, "q": [q1, q2, q3, q4, q5]}
  ...

Examples:
  ros2 run arm5dof_control replay_trajectory.py --controller jtrajectory \\
      --archive $(ros2 pkg prefix arm5dof_control)/share/arm5dof_control/data/replay_video_pose.jsonl \\
      --out /tmp/mock_replay.json
  ros2 run arm5dof_control replay_trajectory.py --controller forward_position \\
      --static 0.2,-0.1,0.3,0.0,0.1 --out /tmp/mock_static.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node

from control_msgs.action import FollowJointTrajectory
from control_msgs.msg import JointTrajectoryControllerState
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from trajectory_msgs.msg import JointTrajectoryPoint

JOINTS = ["J1", "J2", "J3", "J4", "J5"]


def load_archive(path: Path):
    records = []
    meta = {}
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if "schema" in record:
                meta = record
                continue
            records.append((float(record["t_s"]), [float(v) for v in record["q"]]))
    if not records:
        raise ValueError(f"archive has no trajectory points: {path}")
    if len(records[0][1]) != len(JOINTS):
        raise ValueError(f"archive q must have {len(JOINTS)} values, got {len(records[0][1])}")
    return meta, records


class ReplayNode(Node):
    def __init__(self):
        super().__init__("arm5dof_mock_replay")
        self.joint_state = None
        self.joint_state_samples = []
        self.controller_state = []
        self.create_subscription(JointState, "/joint_states", self._on_joint_state, 50)
        self.create_subscription(
            JointTrajectoryControllerState,
            "/arm_controller/controller_state",
            self._on_controller_state,
            50,
        )
        self.command_pub = self.create_publisher(
            Float64MultiArray, "/position_controller/commands", 10
        )

    def _on_joint_state(self, msg: JointState):
        positions = dict(zip(msg.name, msg.position))
        if not all(name in positions for name in JOINTS):
            return
        self.joint_state = [float(positions[name]) for name in JOINTS]
        self.joint_state_samples.append(
            {
                "stamp_s": msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
                "recv_s": time.monotonic(),
                "q": list(self.joint_state),
            }
        )

    def _on_controller_state(self, msg: JointTrajectoryControllerState):
        self.controller_state.append(
            {
                "recv_s": time.monotonic(),
                "reference": [float(v) for v in msg.reference.positions],
                "feedback": [float(v) for v in msg.feedback.positions],
            }
        )

    def wait_for_joint_state(self, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and self.joint_state is None:
            rclpy.spin_once(self, timeout_sec=0.05)
        if self.joint_state is None:
            raise TimeoutError("/joint_states not received; is the controller active?")


def _error_stats(rows, key_ref="reference", key_fb="feedback"):
    if not rows:
        return None
    per_joint_max = [0.0] * len(JOINTS)
    per_joint_sum = [0.0] * len(JOINTS)
    overall_max = 0.0
    for row in rows:
        for index in range(len(JOINTS)):
            error = abs(row[key_ref][index] - row[key_fb][index])
            per_joint_max[index] = max(per_joint_max[index], error)
            per_joint_sum[index] += error
            overall_max = max(overall_max, error)
    count = len(rows)
    return {
        "samples": count,
        "max_abs_rad": overall_max,
        "max_abs_deg": overall_max * 57.29577951308232,
        "mean_abs_rad_per_joint": [value / count for value in per_joint_sum],
        "max_abs_rad_per_joint": per_joint_max,
        "max_abs_deg_per_joint": [value * 57.29577951308232 for value in per_joint_max],
    }


def run_jtrajectory(node: ReplayNode, args):
    meta, records = load_archive(Path(args.archive))
    node.wait_for_joint_state(args.timeout)

    client = ActionClient(node, FollowJointTrajectory, "/arm_controller/follow_joint_trajectory")
    if not client.wait_for_server(timeout_sec=args.timeout):
        raise TimeoutError("follow_joint_trajectory action server not available")

    goal = FollowJointTrajectory.Goal()
    goal.trajectory.joint_names = list(JOINTS)

    approach_s = args.approach_s
    first_index = 0
    if approach_s > 0.0:
        point = JointTrajectoryPoint()
        point.positions = list(records[0][1])
        point.time_from_start.sec = int(approach_s)
        point.time_from_start.nanosec = int((approach_s % 1.0) * 1e9)
        goal.trajectory.points.append(point)
        first_index = 1

    for t_s, q in records[first_index:]:
        point = JointTrajectoryPoint()
        point.positions = list(q)
        total = approach_s + t_s / args.speed
        point.time_from_start.sec = int(total)
        point.time_from_start.nanosec = int((total % 1.0) * 1e9)
        goal.trajectory.points.append(point)

    node.controller_state.clear()
    node.joint_state_samples.clear()
    sent_at = time.monotonic()
    future = client.send_goal_async(goal)
    rclpy.spin_until_future_complete(node, future, timeout_sec=args.timeout)
    goal_handle = future.result()
    if goal_handle is None or not goal_handle.accepted:
        raise RuntimeError("trajectory goal was rejected")

    result_future = goal_handle.get_result_async()
    rclpy.spin_until_future_complete(node, result_future, timeout_sec=args.timeout + 30.0)
    result_response = result_future.result()
    if result_response is None:
        raise TimeoutError("trajectory execution did not finish")
    wall_s = time.monotonic() - sent_at
    # Drain a few more state broadcasts after the action result.
    end = time.monotonic() + 0.2
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.02)

    all_states = list(node.controller_state)
    replay_states = [
        row
        for row in all_states
        if row["recv_s"] >= sent_at + max(0.0, approach_s - 0.05)
    ]
    final_reference = records[-1][1]
    final_joint_state = node.joint_state_samples[-1]["q"] if node.joint_state_samples else None
    final_error = (
        None
        if final_joint_state is None
        else max(abs(a - b) for a, b in zip(final_joint_state, final_reference))
    )
    return {
        "controller": "jtrajectory",
        "archive": str(args.archive),
        "archive_meta": meta,
        "archive_points": len(records),
        "speed": args.speed,
        "approach_s": approach_s,
        "goal_status": int(result_response.status),
        "error_code": int(result_response.result.error_code),
        "wall_s": wall_s,
        "controller_state_samples": len(all_states),
        "controller_state_err_all": _error_stats(all_states),
        "controller_state_err_replay": _error_stats(replay_states),
        "joint_states_samples": len(node.joint_state_samples),
        "final_command_rad": final_reference,
        "final_joint_state_rad": final_joint_state,
        "final_abs_error_rad": final_error,
        "final_abs_error_deg": None if final_error is None else final_error * 57.29577951308232,
    }


def run_forward_position(node: ReplayNode, args):
    node.wait_for_joint_state(args.timeout)
    node.joint_state_samples.clear()

    if args.static:
        target = [float(v) for v in args.static.split(",")]
        if len(target) != len(JOINTS):
            raise ValueError("--static needs 5 comma-separated values")
        start = time.monotonic()
        msg = Float64MultiArray(data=target)
        while time.monotonic() - start < args.hold_s:
            node.command_pub.publish(msg)
            rclpy.spin_once(node, timeout_sec=0.02)
        samples = []
        for _ in range(10):
            node.command_pub.publish(msg)
            rclpy.spin_once(node, timeout_sec=0.02)
            samples.append({"ref": target, "state": list(node.joint_state)})
        return {
            "controller": "forward_position",
            "mode": "static",
            "target_rad": target,
            "hold_s": args.hold_s,
            "joint_states_samples": len(node.joint_state_samples),
            "errors": _error_stats(
                [{"reference": row["ref"], "feedback": row["state"]} for row in samples]
            ),
            "final_joint_state_rad": list(node.joint_state),
        }

    meta, records = load_archive(Path(args.archive))
    errors = []
    start = time.monotonic()
    first_t = records[0][0]
    for t_s, q in records:
        due = start + (t_s - first_t) / args.speed
        while time.monotonic() < due:
            rclpy.spin_once(node, timeout_sec=0.005)
        node.command_pub.publish(Float64MultiArray(data=list(q)))
        rclpy.spin_once(node, timeout_sec=0.01)
        errors.append({"reference": q, "feedback": list(node.joint_state)})
    wall_s = time.monotonic() - start
    return {
        "controller": "forward_position",
        "mode": "replay",
        "archive": str(args.archive),
        "archive_meta": meta,
        "archive_points": len(records),
        "speed": args.speed,
        "wall_s": wall_s,
        "joint_states_samples": len(node.joint_state_samples),
        "errors": _error_stats(errors),
        "final_command_rad": records[-1][1],
        "final_joint_state_rad": list(node.joint_state),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", choices=("jtrajectory", "forward_position"), default="jtrajectory")
    parser.add_argument("--archive", type=Path, default=None)
    parser.add_argument("--static", default=None, help="5 comma-separated joint positions (rad)")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--approach-s", type=float, default=1.0)
    parser.add_argument("--hold-s", type=float, default=0.5)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.controller == "jtrajectory" and args.archive is None:
        parser.error("--archive is required for --controller jtrajectory")
    if args.controller == "forward_position" and args.static is None and args.archive is None:
        parser.error("--static or --archive is required for --controller forward_position")

    rclpy.init()
    node = ReplayNode()
    try:
        if args.controller == "jtrajectory":
            result = run_jtrajectory(node, args)
        else:
            result = run_forward_position(node, args)
    finally:
        node.destroy_node()
        rclpy.shutdown()

    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
