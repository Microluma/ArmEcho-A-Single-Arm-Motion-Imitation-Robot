"""End-to-end test of the arm5dof mock ros2_control chain (no Gazebo).

Launches `ros2 launch arm5dof_control mock_control.launch.py` in an isolated
ROS_DOMAIN_ID, waits for controller_manager to activate the controllers, then
drives replay_trajectory.py and checks the measured tracking errors.

Run (from software/ros2_ws after sourcing /opt/ros/jazzy and the workspace):
  /usr/bin/python3 -m pytest -q src/arm5dof_control/test/test_mock_control_loop.py
or via colcon test --packages-select arm5dof_control.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import pytest

PKG_SHARE = Path(__file__).resolve().parents[1]
REPLAY_SCRIPT = PKG_SHARE / "scripts" / "replay_trajectory.py"
ARCHIVE = PKG_SHARE / "data" / "replay_video_pose.jsonl"
JOINTS = ["J1", "J2", "J3", "J4", "J5"]
ROS2_BIN = shutil.which("ros2") or "/opt/ros/jazzy/bin/ros2"


def _clean_env(domain_id: int) -> dict:
    env = os.environ.copy()
    env["ROS_DOMAIN_ID"] = str(domain_id)
    # Prefer the system interpreter over any venv that lacks rclpy/catkin_pkg.
    env["PATH"] = "/usr/bin:" + env.get("PATH", "")
    return env


class MockStack:
    def __init__(self, controller: str, domain_id: int, log_path: Path):
        self.controller = controller
        self.env = _clean_env(domain_id)
        self.log_path = log_path
        self.proc = None
        self.startup_s = None

    def start(self, timeout_s: float = 45.0):
        log = self.log_path.open("w", encoding="utf-8")
        self._log = log
        self.proc = subprocess.Popen(
            [
                ROS2_BIN,
                "launch",
                "arm5dof_control",
                "mock_control.launch.py",
                f"controller:={self.controller}",
            ],
            env=self.env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        started = time.monotonic()
        expected = {"joint_state_broadcaster", "arm_controller" if self.controller == "jtrajectory" else "position_controller"}
        deadline = started + timeout_s
        last_output = ""
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"launch exited early ({self.proc.returncode}):\n{self._tail()}")
            try:
                proc = subprocess.run(
                    [ROS2_BIN, "control", "list_controllers", "-c", "/controller_manager"],
                    env=self.env,
                    capture_output=True,
                    text=True,
                    timeout=4.0,
                )
                last_output = proc.stdout + proc.stderr
            except subprocess.TimeoutExpired:
                last_output = "list_controllers timed out"
            else:
                if proc.returncode == 0:
                    active = set()
                    for line in proc.stdout.splitlines():
                        parts = line.split()
                        if len(parts) >= 3 and parts[2] == "active":
                            active.add(parts[0])
                    if expected <= active:
                        self.startup_s = time.monotonic() - started
                        return
            time.sleep(0.25)
        raise AssertionError(
            f"controllers {sorted(expected)} not active within {timeout_s}s; last output:\n{last_output}\n{self._tail()}"
        )

    def _tail(self, lines: int = 40) -> str:
        try:
            self._log.flush()
            text = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            return "\n".join(text[-lines:])
        except OSError:
            return "<no log>"

    def run_replay(self, extra_args, out_path: Path, timeout_s: float = 60.0) -> dict:
        cmd = [
            "/usr/bin/python3",
            str(REPLAY_SCRIPT),
            "--controller",
            self.controller,
            "--out",
            str(out_path),
            *extra_args,
        ]
        proc = subprocess.run(
            cmd, env=self.env, capture_output=True, text=True, timeout=timeout_s
        )
        assert proc.returncode == 0, f"replay failed:\n{proc.stdout}\n{proc.stderr}"
        return json.loads(out_path.read_text(encoding="utf-8"))

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGINT)
                self.proc.wait(timeout=8.0)
            except (subprocess.TimeoutExpired, ProcessLookupError):
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.proc.wait(timeout=5.0)
        try:
            self._log.close()
        except Exception:
            pass


def _domain_id(offset: int = 0) -> int:
    # Avoid collisions with the default domain (0) and other parallel runs.
    return 160 + ((os.getpid() + offset * 7) % 60)


@pytest.fixture
def stack_factory(tmp_path):
    stacks = []

    def factory(controller: str):
        stack = MockStack(controller, _domain_id(len(stacks)), tmp_path / f"launch_{controller}.log")
        stacks.append(stack)
        stack.start()
        return stack

    yield factory
    for stack in stacks:
        stack.stop()


def test_forward_position_static_and_description(tmp_path, stack_factory):
    stack = stack_factory("forward_position")
    assert stack.startup_s is not None and stack.startup_s < 30.0

    topics = subprocess.run(
        [ROS2_BIN, "topic", "list"], env=stack.env, capture_output=True, text=True, timeout=10.0
    )
    assert topics.returncode == 0, topics.stderr
    topic_list = topics.stdout.split()
    for required in ("/joint_states", "/robot_description", "/position_controller/commands"):
        assert required in topic_list, f"missing topic {required}: {topic_list}"

    # The description must carry the mock ros2_control block unchanged from xacro.
    description = subprocess.run(
        [
            ROS2_BIN, "param", "get", "/robot_state_publisher", "robot_description",
        ],
        env=stack.env, capture_output=True, text=True, timeout=10.0,
    )
    assert description.returncode == 0, description.stderr
    assert "mock_components/GenericSystem" in description.stdout
    xml_text = description.stdout.split("String value is:", 1)[1].strip()
    root = ET.fromstring(xml_text)
    joints = sorted(j.attrib["name"] for j in root.findall("./ros2_control/joint"))
    assert joints == sorted(JOINTS)

    target = "0.2,-0.1,0.3,-0.2,0.05"
    result = stack.run_replay(["--static", target], tmp_path / "static.json")
    errors = result["errors"]
    assert errors["samples"] >= 10
    assert errors["max_abs_rad"] < 1e-6, errors
    assert result["joint_states_samples"] > 10
    for got, want in zip(result["final_joint_state_rad"], [float(v) for v in target.split(",")]):
        assert abs(got - want) < 1e-6
    assert stack.startup_s < 30.0


def test_jtrajectory_archive_replay_tracking(tmp_path, stack_factory):
    stack = stack_factory("jtrajectory")
    result = stack.run_replay(
        ["--archive", str(ARCHIVE), "--speed", "1.0", "--approach-s", "0.5"],
        tmp_path / "replay.json",
        timeout_s=90.0,
    )
    assert result["goal_status"] == 4, result  # STATUS_SUCCEEDED
    assert result["error_code"] == 0, result
    replay_err = result["controller_state_err_replay"]
    assert replay_err is not None and replay_err["samples"] > 100, result
    assert replay_err["max_abs_rad"] < 0.05, replay_err
    assert replay_err["max_abs_rad"] > 0.0, "expected at least one-cycle lag in mock state feedback"
    assert result["final_abs_error_rad"] < 1e-6, result
    assert result["archive_points"] == 196
    assert result["wall_s"] < result["archive_meta"]["points"] / 30.0 + 5.0
