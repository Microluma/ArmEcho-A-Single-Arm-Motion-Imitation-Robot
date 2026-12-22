#!/usr/bin/env python3
"""Convert a Phase 9 pose archive (phase9.human_pose.v1 JSONL) to a joint trajectory archive.

Runs the same incremental PostureEngine as Phase 9's realtime_node (no ROS needed) and
writes the joint positions as `arm5dof.joint_trajectory.v1`:

  {"schema": "arm5dof.joint_trajectory.v1", "joints": [...], "source": "...", ...}
  {"t_s": 0.0333, "q": [...]}
  ...

Frames before calibration completes (engine.q_rad is None) are dropped and counted.

Usage (from software/):
  /usr/bin/python3 ros2_ws/src/arm5dof_control/scripts/export_trajectory_archive.py \\
      Phase9_Arm_Retargeting/data/sample_video_pose.jsonl \\
      --out ros2_ws/src/arm5dof_control/data/replay_video_pose.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys


def _find_phase9_scripts(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.resolve()
    here = Path(__file__).resolve()
    for parent in [Path.cwd(), *Path.cwd().parents, *here.parents]:
        candidate = parent / "Phase9_Arm_Retargeting" / "scripts"
        if (candidate / "realtime_engine.py").exists():
            return candidate
    raise FileNotFoundError("Phase9_Arm_Retargeting/scripts not found; pass --phase9-scripts")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("poses", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase9-scripts", type=Path, default=None)
    args = parser.parse_args(argv)

    scripts = _find_phase9_scripts(args.phase9_scripts)
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    from realtime_engine import PostureEngine  # noqa: E402

    engine = PostureEngine()
    points = []
    skipped = 0
    first_ms = None
    total = 0
    with args.poses.open("r", encoding="utf-8") as stream:
        for raw in stream:
            raw = raw.strip()
            if not raw:
                continue
            record = json.loads(raw)
            total += 1
            stamp_ms = record.get("source_time_ms")
            stamp_s = (stamp_ms or 0.0) / 1000.0
            if first_ms is None:
                first_ms = stamp_ms or 0.0
            result = engine.step(record, record, stamp_s)
            q = result["q_rad"]
            if q is None:
                skipped += 1
                continue
            if not points:
                first_point_ms = stamp_ms or 0.0
            points.append(
                {
                    "t_s": round(((stamp_ms or 0.0) - first_point_ms) / 1000.0, 6),
                    "q": [float(v) for v in q],
                }
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(args.poses.read_bytes()).hexdigest()
    meta = {
        "schema": "arm5dof.joint_trajectory.v1",
        "joints": ["J1", "J2", "J3", "J4", "J5"],
        "units": "rad",
        "source_pose_archive": str(args.poses),
        "source_sha256": digest,
        "source_frames": total,
        "dropped_before_calibration": skipped,
        "points": len(points),
        "note": "Derived from Phase 9 PostureEngine output; joint signs/zero offsets follow the Phase 9 model, not measured hardware.",
    }
    with args.out.open("w", encoding="utf-8") as stream:
        stream.write(json.dumps(meta, ensure_ascii=False) + "\n")
        for point in points:
            stream.write(json.dumps(point) + "\n")
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
