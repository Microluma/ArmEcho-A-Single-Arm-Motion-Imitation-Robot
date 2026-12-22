"""Produce controlled hand translations with whole-body rotation and occlusion."""

import json
import math
import sys

import numpy as np

from human_arm import pose_record


def main():
    base = {
        "left_shoulder": (-.18, 0, 0), "right_shoulder": (.18, 0, 0),
        "left_hip": (-.14, 0, -.41), "right_hip": (.14, 0, -.41),
        "left_elbow": (-.23, .09, -.26), "right_elbow": (.25, .16, -.24),
        "left_wrist": (-.25, .24, -.45), "right_wrist": (.28, .39, -.30),
    }
    cases = [("neutral", None), ("right", 0), ("forward", 1), ("up", 2), ("occlusion", None)]
    for i in range(150):
        case, axis = cases[i // 30]
        movement = np.zeros(3)
        if axis is not None:
            movement[axis] = .12 * math.sin(math.pi * (i % 30) / 29)
        theta = .45 * math.sin(i / 46)
        rotation = np.array(((math.cos(theta), -math.sin(theta), 0),
                             (math.sin(theta), math.cos(theta), 0), (0, 0, 1)))
        shift = [.16 * math.sin(i / 29), .05, 1.1]
        points = {}
        for name, xyz in base.items():
            modified = np.array(xyz)
            if name == "right_wrist":
                modified += movement
            if name == "right_elbow":
                modified += .4 * movement
            p = rotation @ modified + shift
            visible = float(case != "occlusion" or name != "right_wrist")
            points[name] = {"xyz_m": p.tolist(), "visibility": visible, "presence": visible}
        frame = pose_record(i, i * 40, points, "synthetic")
        frame["fixture_case"] = case
        frame["expected_displacement_m"] = movement.tolist()
        print(json.dumps(frame), file=sys.stdout)


if __name__ == "__main__":
    main()
