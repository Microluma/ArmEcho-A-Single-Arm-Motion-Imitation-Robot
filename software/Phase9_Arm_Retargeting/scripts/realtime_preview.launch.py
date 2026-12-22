"""Launch the online Phase 9 camera/node pipeline in RViz (RT-03).

Runs `realtime_node.py` (which spawns `vision_stream.py` with the Phase 9 vision
interpreter), robot_state_publisher remapped to `/phase9/realtime/joint_states`
and RViz with `config/realtime_preview.rviz`.  Use an isolated ROS domain, e.g.:
    export ROS_DOMAIN_ID=88 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
    ros2 launch Phase9_Arm_Retargeting/scripts/realtime_preview.launch.py camera_index:=0
"""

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
    cfg = yaml.safe_load((software / "Phase8_Workspace_Analysis/config/analysis_config.yaml").read_text())
    upright = cfg["upright_display"]
    urdf = software / "ros2_ws/src/arm5dof_description/urdf/arm_5dof.urdf"

    def pipeline(context):
        def value(name):
            return LaunchConfiguration(name).perform(context)

        cmd = [sys.executable, str(phase / "scripts/realtime_node.py"),
               "--vision-python", value("vision_python"), "--model", value("model")]
        video = value("video")
        if video:
            cmd += ["--spawn-video", video]
        else:
            cmd += ["--spawn-camera", value("camera_index")]
            if value("camera_width"):
                cmd += ["--camera-width", value("camera_width")]
            if value("camera_height"):
                cmd += ["--camera-height", value("camera_height")]
        if value("vision_max_frames"):
            cmd += ["--vision-max-frames", value("vision_max_frames")]
        x, y, z = map(str, upright["xyz_m"])
        roll, pitch, yaw = map(str, upright["rpy_rad"])
        config = value("rviz_config") or str(phase / "config/realtime_preview.rviz")
        return [
            Node(package="robot_state_publisher", executable="robot_state_publisher",
                 parameters=[{"robot_description": urdf.read_text(), "publish_frequency": 60.0}],
                 remappings=[("joint_states", "/phase9/realtime/joint_states"),
                             ("robot_description", "/phase9/realtime/robot_description")]),
            Node(package="tf2_ros", executable="static_transform_publisher",
                 arguments=["--x", x, "--y", y, "--z", z, "--roll", roll, "--pitch", pitch,
                            "--yaw", yaw, "--frame-id", "display_world",
                            "--child-frame-id", "base_link"]),
            Node(package="rviz2", executable="rviz2", arguments=["-d", config], output="screen"),
            ExecuteProcess(cmd=cmd, cwd=str(software), output="screen"),
        ]

    arguments = [
        DeclareLaunchArgument("camera_index", default_value="0"),
        DeclareLaunchArgument("video", default_value="",
                              description="use this video file instead of a camera"),
        DeclareLaunchArgument("vision_python", default_value=str(phase / ".venv/bin/python")),
        DeclareLaunchArgument("model", default_value=str(phase / "assets/pose_landmarker_lite.task")),
        DeclareLaunchArgument("vision_max_frames", default_value=""),
        DeclareLaunchArgument("camera_width", default_value=""),
        DeclareLaunchArgument("camera_height", default_value=""),
        DeclareLaunchArgument("rviz_config", default_value=""),
    ]
    return LaunchDescription([*arguments, OpaqueFunction(function=pipeline)])
