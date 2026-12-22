"""Verify the synthetic coordinate cases and the ROS bag round trip."""

from collections import Counter
import json
from pathlib import Path

import numpy as np
from rclpy.serialization import deserialize_message
import rosbag2_py
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray

from human_arm import DiagnosticPreview, measure_arm, read_frames


def synthetic_check(path):
    counts = Counter()
    preview, max_error = DiagnosticPreview(12), 0.
    with path.open(encoding="utf-8") as stream:
        for frame in read_frames(stream):
            result = preview.update(measure_arm(frame, "right", .6))
            counts[result["status"]] += 1
            if frame["fixture_case"] == "occlusion":
                assert result["status"] == "arm_low_confidence" and result["displacement_m"] is None
            elif result["status"] == "tracking":
                max_error = max(max_error, np.linalg.norm(
                    result["displacement_m"] - frame["expected_displacement_m"]))
    assert counts == {"calibrating": 11, "tracking": 109, "arm_low_confidence": 30}
    assert max_error < 1e-12
    return {"status_counts": dict(counts), "max_displacement_error_m": max_error}


def bag_check(bag, reference):
    types = {
        "/phase9/human_pose": String,
        "/phase9/diagnostics": String,
        "/phase9/markers": MarkerArray,
    }
    counters, raw_frames, statuses, marker_states = Counter(), [], [], []
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id="mcap"),
                rosbag2_py.ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"))
    while reader.has_next():
        topic, payload, _ = reader.read_next()
        msg = deserialize_message(payload, types[topic])
        counters[topic] += 1
        if topic == "/phase9/human_pose":
            raw_frames.append(json.loads(msg.data))
        elif topic == "/phase9/diagnostics":
            statuses.append(json.loads(msg.data))
        else:
            marker_states.append({(item.id, item.action) for item in msg.markers})
    with reference.open(encoding="utf-8") as f:
        source = list(read_frames(f))
    assert raw_frames == source
    assert all(counters[name] == len(source) for name in types)
    states = Counter(row["status"] for row in statuses)
    for index, (data, markers) in enumerate(zip(statuses, marker_states, strict=True)):
        assert data["frame_id"] == source[index]["frame_id"]
        tracked = data["status"] == "tracking"
        assert ((6, Marker.ADD) in markers) == tracked
        if index > 0 and statuses[index - 1]["status"] == "tracking" and not tracked:
            assert (6, Marker.DELETE) in markers and data["wrist_displacement_m"] is None
    times = [frame["inference_ms"] for frame in source]
    p50, p95 = np.percentile(times, [50, 95])
    return {"source_frames": len(source), "ros_messages_by_topic": dict(counters),
            "status_counts": dict(states), "inference_only_p50_ms": float(p50),
            "inference_only_p95_ms": float(p95)}


def main():
    data = Path(__file__).resolve().parents[1] / "data"
    result = {"synthetic": synthetic_check(data / "synthetic_axes.jsonl"),
              "video": bag_check(data / "upper_limb_preview_bag", data / "sample_video_pose.jsonl")}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
