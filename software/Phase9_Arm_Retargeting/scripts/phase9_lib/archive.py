"""Reading archived Phase 9 sessions, trajectories and capture metadata."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from human_arm import read_frames
from pose_gate import has_hand_hints


def load_pose_frames(session):
    """Return ``(frames, times_s)`` from ``<session>/pose_frames.jsonl``."""
    session = Path(session)
    with (session / "pose_frames.jsonl").open(encoding="utf-8") as stream:
        frames = list(read_frames(stream))
    times = np.array([frame["source_time_ms"] for frame in frames]) / 1000.
    return frames, times


def load_pose_times(session):
    """Return source timestamps in seconds from ``pose_frames.jsonl``."""
    session = Path(session)
    times = []
    with (session / "pose_frames.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            times.append(json.loads(line)["source_time_ms"] / 1000.)
    return np.array(times)


def load_preview_archive(session):
    """Return the archived ``local_tcp_preview.npz`` arrays as a dict."""
    with np.load(Path(session) / "local_tcp_preview.npz") as data:
        return {key: data[key] for key in data.files}


def read_session(folder):
    """Read a captured session: frames, timestamps (s) and per-frame stage ids."""
    folder = Path(folder)
    with (folder / "pose_frames.jsonl").open(encoding="utf-8") as f:
        frames = list(read_frames(f))
    meta = json.loads((folder / "capture.json").read_text())
    t_ms = np.array([frame["source_time_ms"] for frame in frames])
    np.testing.assert_array_equal(t_ms, meta["frame_time_ms"])
    t = t_ms / 1000
    stages = np.full(len(t), "", dtype="<U16")
    for stage in meta["stages"]:
        selected = (t >= stage["start_s"]) & (t < stage["end_s"])
        if np.any(stages[selected] != ""):
            raise ValueError("Capture stages overlap")
        stages[selected] = stage["id"]
    if np.any(stages == ""):
        raise ValueError("A frame is outside the capture stages")
    return frames, t, stages


def find_hints(folder, frames):
    """Use session-level 2D hand hints when present, else the session frames themselves."""
    candidate = Path(folder) / "hip_recovery/pose_hints.jsonl"
    if not candidate.is_file():
        return frames, "session_frames"
    with candidate.open(encoding="utf-8") as stream:
        hints = list(read_frames(stream))
    if len(hints) != len(frames) or any(
            hint["source_time_ms"] != frame["source_time_ms"]
            for hint, frame in zip(hints, frames, strict=True)):
        raise ValueError("pose_hints.jsonl does not match the session frames")
    return hints, "hip_recovery/pose_hints.jsonl"


def archived_image_size(folder):
    """Frame size recorded in capture.json or preview_summary.json, if valid."""
    folder = Path(folder)
    for name in ("capture.json", "preview_summary.json"):
        path = folder / name
        if not path.is_file():
            continue
        try:
            value = json.loads(path.read_text()).get("image_size")
            size = np.asarray(value, dtype=np.float32)
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            continue
        if size.shape == (2,) and np.isfinite(size).all() and np.all(size > 0):
            return size
    return None


def image_scale_with_info(session):
    """``(scale, info)`` for the 2D palm-overlap test plus where it came from.

    Prefers ``original.avi``, then the archived ``image_size`` field in
    ``capture.json`` / ``preview_summary.json``.  ``info`` carries
    ``original_avi_present``, ``image_scale_px`` and ``image_scale_source``.
    """
    session = Path(session)
    video_path = session / "original.avi"
    info = {"original_avi_present": video_path.exists(), "image_scale_px": None,
            "image_scale_source": "unavailable"}
    try:
        import cv2
    except ImportError:
        cv2 = None
    if info["original_avi_present"] and cv2 is not None:
        capture = cv2.VideoCapture(str(video_path))
        if capture.isOpened():
            scale = np.array([capture.get(cv2.CAP_PROP_FRAME_WIDTH),
                              capture.get(cv2.CAP_PROP_FRAME_HEIGHT)], dtype=np.float32)
            capture.release()
            if np.all(scale > 0):
                info.update(image_scale_px=[float(v) for v in scale],
                            image_scale_source="original.avi")
                return scale, info
        else:
            capture.release()
    for name in ("capture.json", "preview_summary.json"):
        path = session / name
        if not path.is_file():
            continue
        try:
            value = json.loads(path.read_text()).get("image_size")
            scale = np.asarray(value, dtype=np.float32)
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            continue
        if scale.shape == (2,) and np.isfinite(scale).all() and np.all(scale > 0):
            info.update(image_scale_px=[float(v) for v in scale],
                        image_scale_source=name)
            return scale, info
    return None, info


def resolve_image_scale(folder, hints=None):
    """Capture image size for the 2D palm-overlap test, or None when unavailable.

    Prefer the source video when present, then the size recorded in
    capture.json / preview_summary.json.  When neither is available and the
    hints carry 2D hand detail, raise instead of silently disabling the wrist
    overlap gate and producing a different set of metrics.
    """
    folder = Path(folder)
    scale, _info = image_scale_with_info(folder)
    if scale is not None:
        return scale
    if hints is not None and has_hand_hints(hints):
        raise RuntimeError(
            f"Cannot determine image size for {folder}: original.avi is missing and "
            "capture.json/preview_summary.json have no image_size. Restore the video or "
            "record image_size in capture.json; otherwise the 2D wrist-overlap gate would "
            "be silently disabled.")
    return None
