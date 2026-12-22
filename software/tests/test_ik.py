import numpy as np

from arm5dof.ik import solve_tcp_ik
from arm5dof.limits import simulation_bounds_rad
from arm5dof.model import load_robot_model
from arm5dof.poe import forward_kinematics


def test_tcp_ik_solves_position_and_direction_within_bounds():
    model = load_robot_model()
    tool_to_tcp = np.eye(4)
    tcp_home = np.array([0.15206, 0.35847, 0.27259])
    tool_to_tcp[:3, 3] = model.M[:3, :3].T @ (tcp_home - model.M[:3, 3])
    lower, upper = simulation_bounds_rad()
    target = forward_kinematics(model, np.deg2rad([-25, -25, 20, -35, 30])) @ tool_to_tcp

    result = solve_tcp_ik(model, tool_to_tcp, target[:3, 3], target[:3, 2], lower, upper)

    assert result.solutions
    for solution in result.solutions:
        joints = solution.joint_angles
        assert np.all(joints >= lower) and np.all(joints <= upper)
        recovered = forward_kinematics(model, joints) @ tool_to_tcp
        assert np.linalg.norm(recovered[:3, 3] - target[:3, 3]) <= 0.001
        assert recovered[:3, 2] @ target[:3, 2] >= np.cos(np.deg2rad(1.0))


def test_tcp_ik_reports_failure_for_out_of_reach_position():
    model = load_robot_model()
    result = solve_tcp_ik(
        model, np.eye(4), [1.2, 0.1, 0.1], [0, 0, 1],
        *simulation_bounds_rad(),
    )

    assert not result.solutions
    assert result.best.position_error_m > 0.001


def test_tcp_ik_default_bounds_come_from_limits_config():
    model = load_robot_model()
    tool_to_tcp = np.eye(4)
    tcp_home = np.array([0.15206, 0.35847, 0.27259])
    tool_to_tcp[:3, 3] = model.M[:3, :3].T @ (tcp_home - model.M[:3, 3])
    target = forward_kinematics(model, np.deg2rad([-25, -25, 20, -35, 30])) @ tool_to_tcp
    lower, upper = simulation_bounds_rad()

    result = solve_tcp_ik(model, tool_to_tcp, target[:3, 3], target[:3, 2])

    assert result.solutions
    for solution in result.solutions:
        assert np.all(solution.joint_angles >= lower)
        assert np.all(solution.joint_angles <= upper)
