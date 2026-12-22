"""Launch an isolated robot-state publisher and RViz for offline replay."""

from hashlib import sha256
import json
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
    phase8 = software / "Phase8_Workspace_Analysis/config/analysis_config.yaml"
    cfg = yaml.safe_load(phase8.read_text())["upright_display"]
    x, y, z = map(str, cfg["xyz_m"])
    roll, pitch, yaw = map(str, cfg["rpy_rad"])
    urdf = software / "ros2_ws/src/arm5dof_description/urdf/arm_5dof.urdf"
    def replay(context):
        variant = LaunchConfiguration("variant").perform(context)
        session = LaunchConfiguration("session_dir").perform(context)
        if (variant == "local-validation") != bool(session):
            raise RuntimeError("The local-validation variant requires a session_dir")
        if session:
            folder = None
        elif variant.startswith("filter-"):
            folder = "wrist_filter"
        elif variant.startswith("real-"):
            folder = "real_arm_circle"
        elif variant.endswith("-circle"):
            folder = "continuous_preview"
        else:
            folder = "position_preview" if variant == "archived" else "recovery_preview"
        summary = Path(session) / "preview_summary.json" if session else phase / "data" / folder / "summary.json"
        record = json.loads(summary.read_text())
        extra = ["--session-dir", str(Path(session).resolve())] if session else []
        config = LaunchConfiguration("rviz_config").perform(context) or str(phase / "config/position_preview.rviz")
        description = urdf.read_bytes()
        if sha256(description).hexdigest() != record["urdf_sha256"]:
            raise RuntimeError("The URDF differs from the model checked for this preview")
        return [
            Node(package="robot_state_publisher", executable="robot_state_publisher",
                 parameters=[{"robot_description": description.decode(), "publish_frequency": 60.0}],
                 remappings=[("joint_states", "/phase9/position_preview/virtual_joint_states"),
                             ("robot_description", "/phase9/position_preview/robot_description")]),
            Node(package="tf2_ros", executable="static_transform_publisher",
                 arguments=["--x", x, "--y", y, "--z", z, "--roll", roll, "--pitch", pitch, "--yaw", yaw,
                            "--frame-id", "display_world", "--child-frame-id", "base_link"]),
            Node(package="rviz2", executable="rviz2",
                 arguments=["-d", config], output="screen"),
            ExecuteProcess(
                cmd=[sys.executable, str(phase / "scripts/replay_position_preview.py"),
                     "--start-delay", LaunchConfiguration("start_delay"), "--variant", variant, *extra],
                cwd=str(software), output="screen",
            ),
        ]

    return LaunchDescription([
        DeclareLaunchArgument("variant", default_value="archived",
                              choices=["archived", "direct", "100ms", "200ms", "300ms",
                                       "normal-circle", "slow-circle", "real-clean-original", "real-clean-half",
                                       "real-masked-original", "real-masked-half", "filter-clean-original",
                                       "filter-clean-half", "filter-masked-original", "filter-masked-half", "local-validation"]),
        DeclareLaunchArgument("session_dir", default_value=""),
        DeclareLaunchArgument("rviz_config", default_value="",
                              description="override RViz config (e.g. config/position_preview_closeup.rviz)"),
        DeclareLaunchArgument("start_delay", default_value="2.8"),
        OpaqueFunction(function=replay),
    ])
