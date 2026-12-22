"""Build desensitized worst-case pose streams for RT-09 robustness regression.

Runs under the Phase 9 vision venv (needs cv2 + MediaPipe pose_landmarker_lite):

    /home/rog/newworkspace/机械臂自制/software/Phase9_Arm_Retargeting/.venv/bin/python \
        Phase9_Arm_Retargeting/scripts/build_robustness_materials.py \
        --video "/home/rog/视频/视频训练/3.实战姿势与直刺_哔哩哔哩_bilibili.mp4" \
        --alt-video "/home/rog/视频/视频训练/5.直刺进攻_哔哩哔哩_bilibili.mp4"

Only the pose JSONL (landmarks, confidence, image_xy, inference_ms) and a meta.json
are written into ``data/robustness/<variant>/``; the derived videos stay in the
scratch directory and are never committed.  Source clips are third-party / local
training footage; do not commit them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import sys

import cv2
import numpy as np

SCRIPTS = Path(__file__).resolve().parent
PROJECT = SCRIPTS.parent
DEFAULT_OUT = PROJECT / "data/robustness"
DEFAULT_MODEL = PROJECT / "assets/pose_landmarker_lite.task"

FPS = 25.0
WIDTH, HEIGHT = 848, 478
SECONDS = 4.5
KEEP_KEYS = ("schema", "frame_id", "source_time_ms", "landmarks", "inference_ms")


def read_frames(video, seconds, *, step=1):
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open {video}")
    frames = []
    wanted = int(round(seconds * FPS)) * step
    for _ in range(wanted):
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    if not frames:
        raise RuntimeError(f"No frames read from {video}")
    return frames[::step][: int(round(seconds * FPS))]


def write_video(frames, path):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise RuntimeError("OpenCV VideoWriter could not open")
    for frame in frames:
        writer.write(frame)
    writer.release()


def resize_canvas(frame):
    if frame.shape[1] != WIDTH or frame.shape[0] != HEIGHT:
        frame = cv2.resize(frame, (WIDTH, HEIGHT))
    return frame


def transform_dark(frames, gain=0.42):
    return [np.clip(frame.astype(np.float32) * gain, 0, 255).astype(np.uint8) for frame in frames]


def transform_foreshortened(frames, squeeze=0.58):
    cx = WIDTH / 2.0
    matrix = np.array([[squeeze, 0.0, cx * (1.0 - squeeze)], [0.0, 1.0, 0.0]], dtype=np.float32)
    return [cv2.warpAffine(frame, matrix, (WIDTH, HEIGHT)) for frame in frames]


def transform_occlusion(frames, start_s=0.9, end_s=2.4):
    out = []
    x0, x1 = int(0.20 * WIDTH), int(0.82 * WIDTH)
    y0, y1 = int(0.10 * HEIGHT), int(0.94 * HEIGHT)
    for i, frame in enumerate(frames):
        t = i / FPS
        img = frame.copy()
        if start_s <= t <= end_s:
            img[y0:y1, x0:x1] = 32
        out.append(img)
    return out


def transform_camera_move(frames):
    out = []
    crop_w, crop_h = int(0.76 * WIDTH), int(0.84 * HEIGHT)
    n = max(1, len(frames) - 1)
    for i, frame in enumerate(frames):
        frac = i / n
        x0 = int((WIDTH - crop_w) * (0.15 + 0.7 * frac))
        y0 = int((HEIGHT - crop_h) * (0.35 + 0.3 * np.sin(2 * np.pi * frac)))
        crop = frame[y0:y0 + crop_h, x0:x0 + crop_w]
        out.append(cv2.resize(crop, (WIDTH, HEIGHT)))
    return out


def extract(video, output, vision_python, model):
    command = [str(vision_python), str(SCRIPTS / "extract_pose.py"), "--video", str(video),
               "--model", str(model), "--output", str(output), "--include-image-xy",
               "--include-hand-hints"]
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(f"extract_pose failed: {completed.stderr[-800:]}")


def compact_session(raw_jsonl, out_jsonl):
    count = 0
    with raw_jsonl.open(encoding="utf-8") as src, out_jsonl.open("w", encoding="utf-8") as dst:
        for line in src:
            record = json.loads(line)
            slim = {key: record[key] for key in KEEP_KEYS if key in record}
            dst.write(json.dumps(slim, separators=(",", ":"), allow_nan=False) + "\n")
            count += 1
    return count


def build(source_video, alt_video, out_root, vision_python, model, seconds=SECONDS):
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    base = read_frames(source_video, seconds)
    alt = read_frames(alt_video, seconds) if alt_video else None
    fast_source = read_frames(source_video, seconds, step=2)
    variants = {
        "normal_fencing": ("正常光照、正面全身实战姿势片段（基线）", base),
        "dark": ("暗光：亮度 ×0.42", transform_dark(base)),
        "turn_foreshortened": ("侧身/转身近似：水平压缩 0.58 模拟透视缩短", transform_foreshortened(base)),
        "fast_2x": ("快速动作：2× 变速（跳帧）", fast_source),
        "long_occlusion": ("长时间遮挡：0.9–2.4 s 中央区域整块遮挡", transform_occlusion(base)),
        "camera_move": ("相机移动：滑动裁剪 + 缩放 0.76×0.84", transform_camera_move(base)),
    }
    if alt is not None:
        variants["alt_clip"] = ("换片段/场景：另一段训练视频同一时长", alt)
    tmp = Path(tempfile.mkdtemp(prefix="armecho_robust_"))
    try:
        for name, (description, frames) in variants.items():
            session = out_root / name
            session.mkdir(parents=True, exist_ok=True)
            video_path = tmp / f"{name}.mp4"
            raw_path = tmp / f"{name}.jsonl"
            write_video([resize_canvas(frame) for frame in frames], video_path)
            extract(video_path, raw_path, vision_python, model)
            count = compact_session(raw_path, session / "pose_frames.jsonl")
            inference = []
            with (session / "pose_frames.jsonl").open(encoding="utf-8") as stream:
                for line in stream:
                    value = json.loads(line).get("inference_ms")
                    if isinstance(value, (int, float)):
                        inference.append(float(value))
            meta = {
                "variant": name, "description": description, "frames": count,
                "image_size": [WIDTH, HEIGHT], "fps": FPS,
                "duration_s": round(count / FPS, 3),
                "source": "training_video (desensitized landmarks only; source video not committed)",
                "derivation": "synthetic worst-case transform applied to a 4.5 s training clip",
                "inference_ms_median": float(np.median(inference)) if inference else None,
                "inference_ms_p95": float(np.percentile(inference, 95)) if inference else None,
            }
            (session / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
                                               encoding="utf-8")
            print(f"{name}: {count} frames, inference median {meta['inference_ms_median']:.2f} ms, "
                  f"p95 {meta['inference_ms_p95']:.2f} ms")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--alt-video", type=Path, default=None)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--vision-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--seconds", type=float, default=SECONDS)
    args = parser.parse_args()
    build(args.video, args.alt_video, args.out_root, args.vision_python, args.model, args.seconds)


if __name__ == "__main__":
    main()
