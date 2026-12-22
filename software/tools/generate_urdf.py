#!/usr/bin/env python3
"""Regenerate the ROS 2 URDF with CAD visuals, collision meshes and measured TCP."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from arm5dof.model import load_robot_model  # noqa: E402
from arm5dof.urdf import generate_urdf  # noqa: E402


# The six meshes use metres in CS_SHOULDER_J1. The J5 mesh was corrected
# in CAD coordinates; the POE geometry and joint origins stay unchanged.
MESH_DIRECTORY = "package://arm5dof_description/meshes"
CAD_MESHES = {
    "base_link": f"{MESH_DIRECTORY}/base_link.STL",
    **{f"link{i}": f"{MESH_DIRECTORY}/link_{i}.STL" for i in range(1, 5)},
    "link5": f"{MESH_DIRECTORY}/link_5_poe_zero.STL",
}
COLLISION_MESHES = {
    "base_link": f"{MESH_DIRECTORY}/collision/base_link_collision.STL",
    **{f"link{i}": f"{MESH_DIRECTORY}/collision/link_{i}_collision.STL" for i in range(1, 6)},
}
# v1.4 master record, section 11.1: the CAD sketch centre in the shoulder frame.
TCP_SHOULDER_M = (0.15206, 0.35847, 0.27259)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--geometry",
        default=None,
        help="path to robot_geometry.yaml (default: project robot_geometry.yaml)",
    )
    parser.add_argument(
        "--output",
        default=str(
            PROJECT_ROOT
            / "ros2_ws"
            / "src"
            / "arm5dof_description"
            / "urdf"
            / "arm_5dof.urdf"
        ),
        help="output URDF path",
    )
    visuals = parser.add_mutually_exclusive_group()
    visuals.add_argument(
        "--placeholder-visuals",
        action="store_true",
        help="use the legacy preview primitives instead of CAD meshes",
    )
    visuals.add_argument(
        "--no-placeholder-visuals",
        action="store_true",
        help="omit all visuals, including CAD meshes",
    )
    args = parser.parse_args()

    model = load_robot_model(args.geometry)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        generate_urdf(
            model,
            placeholders=args.placeholder_visuals,
            meshes=None if args.placeholder_visuals or args.no_placeholder_visuals else CAD_MESHES,
            collision_meshes=COLLISION_MESHES,
            tcp_base_m=TCP_SHOULDER_M,
        ),
        encoding="utf-8",
    )
    print(f"wrote {output}")
    print(f"  robot: {model.name}")
    print(f"  joints: {', '.join(model.joint_names)}")
    print(
        f"  root link: base_link (frame {model.base_frame}), "
        f"wrist: tool0 (frame {model.tool_frame}), tip: tcp"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
