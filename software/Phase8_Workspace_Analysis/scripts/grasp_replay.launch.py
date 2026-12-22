"""Show the saved, audited grasp trajectory with the existing arm URDF."""

import os
from pathlib import Path
import sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import yaml


def generate_launch_description():
    phase = Path(__file__).resolve().parents[1]
    software = phase.parent
    conf = yaml.safe_load((phase / "config/analysis_config.yaml").read_text())["upright_display"]
    x, y, z = map(str, conf["xyz_m"])
    roll, pitch, yaw = map(str, conf["rpy_rad"])
    urdf = software / "ros2_ws/src/arm5dof_description/urdf/arm_5dof.urdf"
    def replay(context):
        cmd = [sys.executable, str(phase / "scripts/replay_grasp_path.py"),
               LaunchConfiguration("scenario"), "--speed", LaunchConfiguration("speed")]
        if LaunchConfiguration("full_cycle").perform(context) == "true":
            cmd.append("--full-cycle")
        return [ExecuteProcess(
            cmd=cmd, cwd=str(software), output="screen",
            additional_env={"PYTHONPATH": os.pathsep.join((str(software), os.environ.get("PYTHONPATH", "")))},
        )]

    return LaunchDescription([
        DeclareLaunchArgument("scenario", default_value="downward", choices=["downward", "horizontal"]),
        DeclareLaunchArgument("speed", default_value="3"),
        DeclareLaunchArgument("full_cycle", default_value="false", choices=["true", "false"]),
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[{"robot_description": urdf.read_text(), "publish_frequency": 40.0}],
             remappings=[("joint_states", "/phase8_grasp/joint_states")]),
        Node(package="tf2_ros", executable="static_transform_publisher",
             arguments=["--x", x, "--y", y, "--z", z, "--roll", roll, "--pitch", pitch, "--yaw", yaw,
                        "--frame-id", "display_world", "--child-frame-id", "base_link"]),
        Node(package="rviz2", executable="rviz2",
             arguments=["-d", str(phase / "config/grasp_playback.rviz")], output="screen"),
        OpaqueFunction(function=replay),
    ])
