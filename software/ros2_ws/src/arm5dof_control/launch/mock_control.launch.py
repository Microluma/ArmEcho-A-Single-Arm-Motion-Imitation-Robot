"""Bring up the arm5dof mock ros2_control chain without Gazebo.

Starts:
  * robot_state_publisher (description = arm5dof_description URDF + mock ros2_control)
  * controller_manager/ros2_control_node with mock_components/GenericSystem
  * controller_manager spawner: joint_state_broadcaster, then the command controller

Launch arguments:
  controller:=jtrajectory       JointTrajectoryController as /arm_controller (default)
  controller:=forward_position  ForwardCommandController as /position_controller
  use_rviz:=true                also start RViz2 (optional, default false)

Example (isolated domain):
  ROS_DOMAIN_ID=73 ros2 launch arm5dof_control mock_control.launch.py
"""

from __future__ import annotations

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _launch_setup(context, *args, **kwargs):
    controller = LaunchConfiguration("controller").perform(context)
    use_rviz = LaunchConfiguration("use_rviz").perform(context)

    share = get_package_share_directory("arm5dof_control")
    xacro_path = os.path.join(share, "urdf", "arm_5dof.ros2_control.urdf.xacro")
    if controller == "jtrajectory":
        controllers_yaml = os.path.join(share, "config", "controllers.yaml")
        controller_name = "arm_controller"
    elif controller == "forward_position":
        controllers_yaml = os.path.join(share, "config", "position_controllers.yaml")
        controller_name = "position_controller"
    else:
        raise ValueError(f"unknown controller argument: {controller!r}")

    # Same URDF string (with mock ros2_control) feeds both nodes.
    robot_description = ParameterValue(Command(["xacro ", xacro_path]), value_type=str)

    nodes = [
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            name="robot_state_publisher",
            parameters=[{"robot_description": robot_description}],
            output="screen",
        ),
        Node(
            package="controller_manager",
            executable="ros2_control_node",
            name="controller_manager",
            parameters=[controllers_yaml, {"robot_description": robot_description}],
            output="screen",
        ),
        Node(
            package="controller_manager",
            executable="spawner",
            name="spawner_joint_state_broadcaster",
            arguments=[
                "joint_state_broadcaster",
                "--controller-manager", "/controller_manager",
                "--controller-manager-timeout", "30",
            ],
            output="screen",
        ),
        Node(
            package="controller_manager",
            executable="spawner",
            name=f"spawner_{controller_name}",
            arguments=[
                controller_name,
                "--controller-manager", "/controller_manager",
                "--controller-manager-timeout", "30",
            ],
            output="screen",
        ),
    ]
    if use_rviz.lower() in ("1", "true", "yes"):
        nodes.append(
            Node(
                package="rviz2",
                executable="rviz2",
                name="rviz2",
                arguments=[
                    "-d",
                    os.path.join(
                        get_package_share_directory("arm5dof_description"), "rviz", "display.rviz"
                    ),
                ],
                output="screen",
            )
        )
    return nodes


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "controller",
                default_value="jtrajectory",
                description="jtrajectory (JointTrajectoryController) or forward_position (ForwardCommandController).",
            ),
            DeclareLaunchArgument(
                "use_rviz",
                default_value="false",
                description="Start RViz2 with the arm5dof_description display configuration.",
            ),
            OpaqueFunction(function=_launch_setup),
        ]
    )
