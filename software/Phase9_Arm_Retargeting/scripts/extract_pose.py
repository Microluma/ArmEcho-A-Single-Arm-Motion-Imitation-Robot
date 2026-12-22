"""Extract timestamped MediaPipe landmarks to JSONL from an explicit input source."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from time import monotonic_ns

import cv2
import mediapipe as mp

from human_arm import LANDMARKS, pose_record

HAND_HINTS = {"left_pinky": 17, "left_index": 19, "left_thumb": 21,
              "right_pinky": 18, "right_index": 20, "right_thumb": 22}


def recorded_images(path):
    img = cv2.imread(str(path))
    if img is None:
        raise RuntimeError(f"Cannot read image {path}")
    yield 0, img


def capture_frames(source, *, camera):
    if not camera and not Path(source).is_file():
        raise RuntimeError(f"Video file unavailable: {source}")
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open input {source}")
    begin = monotonic_ns()
    fps = capture.get(cv2.CAP_PROP_FPS)
    last = -1
    try:
        for index in range(sys.maxsize):
            ok, img = capture.read()
            if not ok:
                if not index or camera:
                    raise RuntimeError(f"Cannot read frame from {source}")
                break
            if camera:
                stamp = (monotonic_ns() - begin) // 1_000_000
            else:
                stamp = round(capture.get(cv2.CAP_PROP_POS_MSEC))
                if stamp <= last:
                    if fps <= 0:
                        raise RuntimeError("Video has no usable timestamps or FPS")
                    stamp = round(1000 * index / fps)
            stamp = max(last + 1, stamp)
            last = stamp
            yield stamp, img
    finally:
        capture.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--image", type=Path)
    source.add_argument("--camera-index", type=int)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--capture-manifest", type=Path)
    parser.add_argument("--include-image-xy", action="store_true")
    parser.add_argument("--include-hand-hints", action="store_true")
    args = parser.parse_args()
    if not args.model.is_file() or (args.max_frames is not None and args.max_frames < 1):
        parser.error("A readable model file and positive frame limit are required")
    if args.capture_manifest and (not args.video or args.max_frames is not None):
        parser.error("--capture-manifest requires the corresponding full video")
    if args.include_hand_hints and not args.include_image_xy:
        parser.error("--include-hand-hints requires --include-image-xy")
    indices = {**LANDMARKS, **HAND_HINTS} if args.include_hand_hints else LANDMARKS
    timed = None
    if args.capture_manifest:
        manifest = json.loads(args.capture_manifest.read_text())
        timed = manifest["frame_time_ms"]
        if (args.video.name != manifest["video"] or not timed or
                any(b <= a for a, b in zip(timed[:-1], timed[1:], strict=True))):
            parser.error("Capture manifest does not match the video or timestamps are not increasing")
    kind = "image" if args.image else ("video" if args.video else "camera")
    frames = recorded_images(args.image) if args.image else capture_frames(
        str(args.video) if args.video else args.camera_index, camera=kind == "camera")
    mode = mp.tasks.vision.RunningMode.IMAGE if args.image else mp.tasks.vision.RunningMode.VIDEO
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.model)), running_mode=mode, num_poses=1)
    output = args.output.open("x", encoding="utf-8") if args.output else nullcontext(sys.stdout)
    written = 0
    with output as stream, mp.tasks.vision.PoseLandmarker.create_from_options(options) as tracker:
        for number, (stamp, bgr) in enumerate(frames):
            if args.max_frames is not None and number >= args.max_frames:
                break
            if timed is not None:
                if number >= len(timed):
                    raise RuntimeError("Capture video contains more frames than the manifest")
                stamp = timed[number]
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            start = monotonic_ns()
            result = tracker.detect(img) if args.image else tracker.detect_for_video(img, stamp)
            elapsed = (monotonic_ns() - start) / 1e6
            points = {}
            if result.pose_world_landmarks:
                for name, i in indices.items():
                    landmark = result.pose_world_landmarks[0][i]
                    points[name] = {"xyz_m": [landmark.x, landmark.y, landmark.z],
                                    "visibility": landmark.visibility, "presence": landmark.presence}
                    if args.include_image_xy:
                        image_point = result.pose_landmarks[0][i]
                        points[name]["image_xy"] = [image_point.x, image_point.y]
            print(json.dumps(pose_record(number, stamp, points, kind, elapsed), allow_nan=False), file=stream, flush=True)
            written += 1
    frames.close()
    if timed is not None and written != len(timed):
        raise RuntimeError("Capture video contains fewer frames than the manifest")


if __name__ == "__main__":
    main()
