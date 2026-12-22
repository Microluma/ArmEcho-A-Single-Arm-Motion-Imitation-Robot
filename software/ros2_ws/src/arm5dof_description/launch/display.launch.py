"""Lightweight ROS 2 viewer for the kinematic URDF.

Usage (after colcon build and sourcing the overlay):
    ros2 launch arm5dof_description display.launch.py
    ros2 launch arm5dof_description display.launch.py use_gui:=false use_rviz:=false
"""

from __future__ import annotations

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    package_share = get_package_share_directory("arm5dof_description")
    urdf_path = os.path.join(package_share, "urdf", "arm_5dof.urdf")
    rviz_config = os.path.join(package_share, "rviz", "display.rviz")
    with open(urdf_path, "r", encoding="utf-8") as stream:
        robot_description = stream.read()

    use_gui = LaunchConfiguration("use_gui")
    use_rviz = LaunchConfiguration("use_rviz")
    show_floor = LaunchConfiguration("show_floor")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "use_gui",
                default_value="true",
                description="Start joint_state_publisher_gui (otherwise a non-GUI joint_state_publisher is used).",
            ),
            DeclareLaunchArgument(
                "use_rviz",
                default_value="true",
                description="Start RViz2 with the bundled display configuration.",
            ),
            DeclareLaunchArgument(
                "show_floor",
                default_value=use_rviz,
                description="Publish the CAD mounting reference frame for an RViz viewer.",
            ),
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                name="robot_state_publisher",
                parameters=[{"robot_description": robot_description}],
                output="screen",
            ),
            Node(
                package="joint_state_publisher_gui",
                executable="joint_state_publisher_gui",
                condition=IfCondition(use_gui),
                output="screen",
            ),
            Node(
                package="joint_state_publisher",
                executable="joint_state_publisher",
                condition=UnlessCondition(use_gui),
                output="screen",
            ),
            # Align the CAD mounting face with the display floor. The
            # shoulder frame and all robot transforms remain in CAD coordinates.
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="arm5dof_display_floor",
                arguments=[
                    "--x", "0", "--y", "0.1565", "--z", "1.24",
                    "--roll", "-1.570796326795", "--pitch", "-0.0850087671", "--yaw", "0",
                    "--frame-id", "display_world", "--child-frame-id", "base_link",
                ],
                condition=IfCondition(show_floor),
                output="screen",
            ),
            Node(
                package="rviz2",
                executable="rviz2",
                arguments=["-d", rviz_config],
                condition=IfCondition(use_rviz),
                output="screen",
            ),
        ]
    )
