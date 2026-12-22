"""Run either the unfiltered collision audit or offline planning."""

from math import radians
from pathlib import Path
from xml.etree import ElementTree as ET

import yaml

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def start_move_group(context):
    description = Path(get_package_share_directory("arm5dof_description"))
    package = Path(get_package_share_directory("arm5dof_moveit_config"))
    simulation = LaunchConfiguration("profile").perform(context) == "simulation"
    srdf_path = package / "config/arm_5dof.srdf"
    semantics = srdf_path.read_text(encoding="utf-8")
    if simulation:
        srdf = ET.fromstring(semantics)
        contacts = yaml.safe_load(
            (package / "config/allowed_contacts_simulation.yaml").read_text(encoding="utf-8")
        )
        for link1, link2 in contacts["allowed_contacts"]:
            ET.SubElement(srdf, "disable_collisions", link1=link1, link2=link2, reason="Adjacent")
        poses = {
            "reach_demo": (20, 15, 10, 25, -20),
            "bent_demo": (-25, -25, 20, -35, 30),
            "column_collision": (0, -49, 0, -30, 0),
        }
        poses.update(yaml.safe_load(
            (package / "config/offline_cues.yaml").read_text(encoding="utf-8")
        )["poses"])
        for name, angles in poses.items():
            state = ET.SubElement(srdf, "group_state", name=name, group="arm")
            for i, angle in enumerate(angles, start=1):
                ET.SubElement(state, "joint", name=f"J{i}", value=str(radians(angle)))
        semantics = ET.tostring(srdf, encoding="unicode")

    parameters = {
        "robot_description": (description / "urdf/arm_5dof.urdf").read_text(encoding="utf-8"),
        "robot_description_semantic": semantics,
        "publish_robot_description_semantic": True,
        "allow_trajectory_execution": False,
        "planning_pipelines": ["ompl"],
        "default_planning_pipeline": "ompl",
        "ompl": {
            "planning_plugins": ["ompl_interface/OMPLPlanner"],
            "request_adapters": [
                "default_planning_request_adapters/CheckStartStateBounds",
                "default_planning_request_adapters/CheckStartStateCollision",
            ],
            "planner_configs": {"RRTConnect": {"type": "geometric::RRTConnect"}},
            "arm": {"planner_configs": ["RRTConnect"]},
        },
    }
    if simulation:
        parameters["robot_description_planning"] = yaml.safe_load(
            (package / "config/joint_limits_simulation.yaml").read_text(encoding="utf-8")
        )
        parameters["ompl"]["arm"]["longest_valid_segment_fraction"] = 0.002
        parameters["ompl"]["response_adapters"] = [
            "default_planning_response_adapters/AddTimeOptimalParameterization",
            "default_planning_response_adapters/ValidateSolution",
            "default_planning_response_adapters/DisplayMotionPath",
        ]

    use_rviz = LaunchConfiguration("use_rviz").perform(context)
    actions = [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(description / "launch/display.launch.py")),
            launch_arguments={
                "use_rviz": "false" if simulation else use_rviz,
                "use_gui": "false" if simulation else use_rviz,
                "show_floor": use_rviz,
            }.items(),
        ),
        Node(
            package="moveit_ros_move_group",
            executable="move_group",
            parameters=[parameters],
            output="screen",
        ),
    ]
    if simulation:
        actions.append(Node(
            package="rviz2",
            executable="rviz2",
            arguments=["-d", str(package / "config/offline_planning.rviz")],
            parameters=[{name: parameters[name] for name in (
                "robot_description", "robot_description_semantic", "robot_description_planning",
            )}],
            condition=IfCondition(use_rviz),
            output="screen",
        ))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("use_rviz", default_value="false"),
        DeclareLaunchArgument("profile", default_value="audit", choices=["audit", "simulation"]),
        OpaqueFunction(function=start_move_group),
    ])
