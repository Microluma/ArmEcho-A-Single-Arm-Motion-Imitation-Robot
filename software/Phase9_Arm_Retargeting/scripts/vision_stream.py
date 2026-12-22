"""Online pose stream: capture -> MediaPipe LIVE_STREAM -> JSONL pose frames (RT-03).

Runs in the Phase 9 vision environment (mediapipe + opencv, e.g. the Phase 9
`.venv`).  One `phase9.human_pose.v1` record per line is written to stdout and
flushed immediately; diagnostics and end-of-run statistics go to stderr.

Capture runs in its own thread and writes into a single-slot mailbox
(`LatestMailbox`): while MediaPipe is busy, an older unprocessed frame is
overwritten by the newest one instead of queuing up, so latency stays bounded
when inference is slower than the source.  MediaPipe runs in LIVE_STREAM mode
and at most one detection is in flight; `inference_ms` is measured from
`detect_async` submission to the result callback.

Each record adds two fields on top of the offline `extract_pose.py` schema:
`capture_monotonic_ns` (CLOCK_MONOTONIC at capture, shared by both processes on
one host) and `inference_ms`.

Example (from the repository root, vision venv piped to the ROS-side node):

    Phase9/.venv/bin/python Phase9/scripts/vision_stream.py --video clip.mp4 --max-frames 300 | \
      /usr/bin/python3 Phase9/scripts/realtime_node.py --no-ros
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from threading import Event, Lock, Thread
from time import monotonic_ns, perf_counter, sleep

import cv2
import numpy as np

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from human_arm import LANDMARKS, pose_record  # noqa: E402
from latest_mailbox import LatestMailbox  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = PROJECT / "assets/pose_landmarker_lite.task"
HAND_HINTS = {"left_pinky": 17, "left_index": 19, "left_thumb": 21,
              "right_pinky": 18, "right_index": 20, "right_thumb": 22}


def open_capture(args):
    if args.camera_index is not None:
        cap = cv2.VideoCapture(args.camera_index, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(args.camera_index)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open camera {args.camera_index}")
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if args.camera_width:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.camera_width)
        if args.camera_height:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.camera_height)
        if args.fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*args.fourcc))
        return cap, True
    if not args.video.is_file():
        raise RuntimeError(f"Video file unavailable: {args.video}")
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open video {args.video}")
    return cap, False


def capture_loop(cap, camera, fps, mailbox, max_frames, pace, started_ns):
    """Read frames into the mailbox; the newest frame always wins."""
    index = 0
    try:
        while max_frames is None or index < max_frames:
            if not camera and pace and fps > 0:
                target = started_ns + int(index * 1e9 / fps)
                delay = (target - monotonic_ns()) / 1e9
                if delay > 0:
                    sleep(delay)
            ok, bgr = cap.read()
            if not ok:
                break
            stamp_ns = monotonic_ns()
            if not mailbox.put((index, bgr, stamp_ns)):
                break
            index += 1
    finally:
        mailbox.close()


def extract_points(result):
    """Turn a MediaPipe pose result into the Phase 9 landmark dictionary."""
    indices = {**LANDMARKS, **HAND_HINTS}
    points = {}
    if result.pose_world_landmarks:
        for name, i in indices.items():
            landmark = result.pose_world_landmarks[0][i]
            point = {"xyz_m": [float(landmark.x), float(landmark.y), float(landmark.z)],
                     "visibility": float(landmark.visibility),
                     "presence": float(landmark.presence)}
            if result.pose_landmarks:
                image_point = result.pose_landmarks[0][i]
                point["image_xy"] = [float(image_point.x), float(image_point.y)]
            points[name] = point
    return points


def run_stream(args, stdout=None, stderr=None):
    """Capture + LIVE_STREAM inference loop; returns the end-of-run stats dict."""
    stdout = sys.stdout if stdout is None else stdout
    stderr = sys.stderr if stderr is None else stderr
    if args.max_frames is not None and args.max_frames < 1:
        raise ValueError("max-frames must be positive")
    if not Path(args.model).is_file():
        raise RuntimeError(f"Model file unavailable: {args.model}")

    cap, camera = open_capture(args)
    fps = args.fps if args.fps else cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.
    import mediapipe as mp
    started_ns = monotonic_ns()
    mailbox = LatestMailbox()
    capture = None
    source = "camera" if camera else "video"
    write_lock = Lock()
    pending = {}
    pending_lock = Lock()
    inference_ms = []
    emitted = 0
    prev_ts_ms = -1
    frame_id = 0

    def on_result(result, output_image, timestamp_ms):
        with pending_lock:
            meta = pending.pop(timestamp_ms, None)
        if meta is None:
            return
        try:
            elapsed_ms = (perf_counter() - meta["submit"]) * 1000.
            points = extract_points(result)
            record = pose_record(meta["frame_id"], int(timestamp_ms), points, source,
                                 inference_ms=elapsed_ms)
            record["capture_monotonic_ns"] = int(meta["capture_ns"])
            record["image_size"] = meta["image_size"]
            line = json.dumps(record, allow_nan=False)
            with write_lock:
                stdout.write(line + "\n")
                stdout.flush()
            inference_ms.append(elapsed_ms)
        finally:
            meta["event"].set()

    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.model)),
        running_mode=mp.tasks.vision.RunningMode.LIVE_STREAM,
        num_poses=1, result_callback=on_result)
    try:
        with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
            # Start capture only after the model is loaded, so startup time is
            # not spent dropping frames and timestamps begin with the first frame.
            started_ns = monotonic_ns()
            capture = Thread(target=capture_loop, name="capture",
                             args=(cap, camera, fps, mailbox, args.max_frames,
                                   not args.no_pace, started_ns), daemon=True)
            capture.start()
            while True:
                item = mailbox.take(timeout=0.1)
                if item is None:
                    if mailbox.drained():
                        break
                    continue
                index, bgr, stamp_ns = item
                ts_ms = max(prev_ts_ms + 1, (stamp_ns - started_ns) // 1_000_000)
                prev_ts_ms = ts_ms
                height, width = bgr.shape[:2]
                rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                done = Event()
                with pending_lock:
                    pending[ts_ms] = {"event": done, "frame_id": frame_id,
                                      "capture_ns": stamp_ns, "submit": perf_counter(),
                                      "image_size": [int(width), int(height)]}
                landmarker.detect_async(image, ts_ms)
                if not done.wait(timeout=5.0):
                    with pending_lock:
                        pending.pop(ts_ms, None)
                    print(f"vision_stream: frame {frame_id} timed out waiting for result",
                          file=stderr, flush=True)
                frame_id += 1
                emitted += 1
            loop_end_ns = monotonic_ns()
    finally:
        cap.release()
        if capture is not None:
            capture.join(timeout=1.0)
    elapsed_s = max(1e-9, (loop_end_ns - started_ns) / 1e9)
    values = np.asarray(inference_ms, dtype=float)
    stats = {
        "source": source, "video": None if camera else str(Path(args.video).resolve()),
        "camera_index": args.camera_index, "fps": float(fps),
        "captured": mailbox.captured, "replaced": mailbox.replaced,
        "submitted": emitted, "elapsed_s": elapsed_s,
        "output_hz": emitted / elapsed_s,
        "inference_ms": {} if not len(values) else {
            "n": int(len(values)), "median_ms": float(np.median(values)),
            "p95_ms": float(np.percentile(values, 95)), "max_ms": float(values.max())},
    }
    print("vision_stream: " + json.dumps(stats, allow_nan=False), file=stderr, flush=True)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--camera-index", type=int)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--fps", type=float, default=None, help="pace video files at this rate")
    parser.add_argument("--no-pace", action="store_true", help="read video files as fast as possible")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--camera-width", type=int, default=None)
    parser.add_argument("--camera-height", type=int, default=None)
    parser.add_argument("--fourcc", default=None, help="camera pixel format, e.g. MJPG")
    args = parser.parse_args()
    try:
        run_stream(args)
    except RuntimeError as exc:
        parser.exit(2, f"vision_stream: {exc}\n")


if __name__ == "__main__":
    main()
