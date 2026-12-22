"""Command-line interface for inspecting the model and evaluating FK."""

from __future__ import annotations

import argparse
import sys

import numpy as np

from .model import load_robot_model
from .poe import forward_kinematics


def _print_matrix(title: str, matrix: np.ndarray) -> None:
    print(title)
    with np.printoptions(precision=12, suppress=True, linewidth=160):
        print(matrix)


def _cmd_fk(args: argparse.Namespace) -> int:
    model = load_robot_model(args.geometry)
    if args.deg:
        angles = np.radians(np.asarray(args.q, dtype=float))
    else:
        angles = np.asarray(args.q, dtype=float)
    transform = forward_kinematics(model, angles)
    _print_matrix(f"T({angles.tolist()}) =", transform)
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    model = load_robot_model(args.geometry)
    print(f"robot: {model.name}")
    print(f"dof: {model.dof}, joint_type: {model.joint_type}")
    print(f"base: {model.base_frame}, tool: {model.tool_frame}")
    print(f"joints: {', '.join(model.joint_names)}")
    print(f"tool origin [m]: {model.tool_origin.tolist()}")
    print(f"axis distance to base origin [m]: {model.axis_distance_to_origin.tolist()}")
    _print_matrix("Slist (6xn, columns are joints):", model.slist)
    _print_matrix("M (4x4):", model.M)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--geometry",
        default=None,
        help="path to robot_geometry.yaml (defaults to ARM5DOF_GEOMETRY or project file)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    fk_parser = subparsers.add_parser("fk", help="evaluate forward kinematics")
    fk_parser.add_argument("q", nargs="+", type=float, help="five joint angles")
    fk_parser.add_argument("--deg", action="store_true", help="interpret q as degrees")
    fk_parser.set_defaults(func=_cmd_fk)

    inspect_parser = subparsers.add_parser("inspect", help="print Slist and M")
    inspect_parser.set_defaults(func=_cmd_inspect)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
