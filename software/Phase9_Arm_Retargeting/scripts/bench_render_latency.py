"""Measure render latency of RViz vs the lightweight Tk viewer (RT-10).

Both viewers are driven on the current X display and measured the same way:
a frame-capture thread grabs the viewer's viewport and timestamps the first
frame whose pixels reflect a change published/written at a known monotonic
timestamp.  Reported latency = capture completion time - send time (ms),
bounded below by the capture interval (also reported).

RViz path: launch rviz2 with ``config/render_bench.rviz``, publish a large
Cube marker on ``/render_bench/marker`` that alternates red/blue and detect
the red<->blue flip inside the 3D viewport.

Lightweight path: launch ``lightweight_preview.py`` (separate process, stdin
JSON lines), alternate two joint poses and detect the frame change; its own
receive->paint / draw timings come from the viewer's ``--stats-json``.

Run (needs the desktop X display and ROS 2 for the RViz half):

    source /opt/ros/jazzy/setup.bash
    DISPLAY=:1 XAUTHORITY=... ROS_DOMAIN_ID=91 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
        /usr/bin/python3 Phase9_Arm_Retargeting/scripts/bench_render_latency.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
PROJECT = SCRIPTS.parent
DEFAULT_OUT = PROJECT / "data/render_latency/summary.json"
DEFAULT_RVIZ_CONFIG = PROJECT / "config/render_bench.rviz"
VIEWER_SCRIPT = SCRIPTS / "lightweight_preview.py"
WINDOW_RE = re.compile(
    r'^\s*(0x[0-9a-fA-F]+)\s+"([^"]*)":\s*\(([^)]*)\)\s+(\d+)x(\d+)\+(-?\d+)\+(-?\d+)\s+\+(-?\d+)\+(-?\d+)')


def summarize_ms(values):
    values = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not values:
        return {"n": 0, "median": None, "p95": None, "max": None}
    p95 = float(np.percentile(values, 95))
    return {"n": len(values), "median": float(np.median(values)), "p95": p95,
            "max": float(max(values))}


def parse_window_lines(text):
    windows = []
    for line in text.splitlines():
        match = WINDOW_RE.match(line)
        if not match:
            continue
        wid, title, cls, w, h, _rx, _ry, ax, ay = match.groups()
        windows.append({"id": wid, "title": title, "class": cls,
                        "width": int(w), "height": int(h),
                        "x": int(ax), "y": int(ay)})
    return windows


def find_window(title_substr, class_substr=None, timeout=20.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            text = subprocess.run(["xwininfo", "-root", "-tree"], capture_output=True,
                                  text=True, timeout=5).stdout
        except (OSError, subprocess.SubprocessError):
            text = ""
        for window in parse_window_lines(text):
            if title_substr in window["title"] and (class_substr is None
                                                    or class_substr in window["class"]):
                if window["width"] > 1 and window["height"] > 1:
                    return window
        time.sleep(0.2)
    raise RuntimeError(f"window {title_substr!r} not found within {timeout:.0f} s")


class FrameCapture:
    """Grabs one screen rectangle through ffmpeg x11grab (~60 fps) in a thread."""

    def __init__(self, bbox, fps=60):
        self.bbox = tuple(int(v) for v in bbox)
        self.x, self.y, self.x2, self.y2 = self.bbox
        self.width = self.x2 - self.x
        self.height = self.y2 - self.y
        self.fps = int(fps)
        self.frames = []  # (t_read, mean_red_minus_blue, thumb_uint8)
        self._lock = threading.Lock()
        self._stop = False
        self._process = None
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        display = os.environ.get("DISPLAY", ":0")
        command = ["ffmpeg", "-loglevel", "error", "-f", "x11grab", "-framerate", str(self.fps),
                   "-video_size", f"{self.width}x{self.height}",
                   "-i", f"{display}+{self.x},{self.y}", "-f", "rawvideo",
                   "-pix_fmt", "bgr24", "-"]
        self._process = subprocess.Popen(command, stdout=subprocess.PIPE,
                                         stderr=subprocess.DEVNULL)
        self._thread.start()
        return self

    def stop(self):
        self._stop = True
        if self._process is not None:
            try:
                self._process.terminate()
                self._process.wait(timeout=2.0)
            except Exception:
                self._process.kill()
        self._thread.join(timeout=2.0)

    def snapshot(self):
        with self._lock:
            return list(self.frames)

    def count(self):
        with self._lock:
            return len(self.frames)

    def wait_flip(self, start_index, t_send, target_positive, timeout=1.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                for k in range(start_index, len(self.frames)):
                    end_time, r_minus_b, _thumb = self.frames[k]
                    if end_time >= t_send and (r_minus_b > 0.0) == target_positive:
                        return end_time
            time.sleep(0.002)
        return None

    def wait_change(self, start_index, t_send, reference_thumb, threshold, timeout=1.0):
        deadline = time.monotonic() + timeout
        ref = reference_thumb.astype(np.int16)
        while time.monotonic() < deadline:
            with self._lock:
                for k in range(start_index, len(self.frames)):
                    end_time, _rb, thumb = self.frames[k]
                    if end_time < t_send:
                        continue
                    diff = float(np.mean(np.abs(thumb.astype(np.int16) - ref)))
                    if diff > threshold:
                        return end_time
            time.sleep(0.002)
        return None

    def _run(self):
        size = self.width * self.height * 3
        stream = self._process.stdout if self._process is not None else None
        while not self._stop and stream is not None:
            buffer = stream.read(size)
            if len(buffer) < size:
                break
            ended = time.monotonic()
            array = np.frombuffer(buffer, dtype=np.uint8).reshape(self.height, self.width, 3)
            bgr = array.astype(np.float32)
            r_minus_b = float(bgr[:, :, 2].mean() - bgr[:, :, 0].mean())
            gray = array.mean(axis=2)
            ys = np.linspace(0, self.height, 25).astype(int)
            xs = np.linspace(0, self.width, 33).astype(int)
            thumb = np.empty((24, 32), dtype=np.uint8)
            for row in range(24):
                y0, y1 = ys[row], max(ys[row] + 1, ys[row + 1])
                for col in range(32):
                    x0, x1 = xs[col], max(xs[col] + 1, xs[col + 1])
                    thumb[row, col] = int(gray[y0:y1, x0:x1].mean())
            with self._lock:
                self.frames.append((ended, r_minus_b, thumb))


def capture_interval_ms(frames):
    if len(frames) < 2:
        return None
    intervals = np.diff([frame[0] for frame in frames]) * 1000.
    return {"median": float(np.median(intervals)), "p95": float(np.percentile(intervals, 95))}


def detect_flip(frames, start_index, t_send, target_positive, timeout=1.0):
    deadline = t_send + timeout
    for end_time, r_minus_b, _thumb in frames[start_index:]:
        if end_time < t_send:
            continue
        if end_time > deadline:
            break
        positive = r_minus_b > 0.0
        if positive == target_positive:
            return end_time
    return None


def detect_frame_change(frames, start_index, t_send, reference_thumb, threshold, timeout=1.0):
    deadline = t_send + timeout
    ref = reference_thumb.astype(np.int16)
    for end_time, _rb, thumb in frames[start_index:]:
        if end_time < t_send:
            continue
        if end_time > deadline:
            break
        diff = float(np.mean(np.abs(thumb.astype(np.int16) - ref)))
        if diff > threshold:
            return end_time
    return None


def _start_bench_ros():
    import rclpy
    from rclpy.node import Node
    from visualization_msgs.msg import Marker
    rclpy.init()
    node = Node("render_latency_bench")
    publisher = node.create_publisher(Marker, "/render_bench/marker", 10)

    def marker(positive):
        msg = Marker()
        msg.header.frame_id = "map"
        msg.type = Marker.CUBE
        msg.action = Marker.ADD
        msg.pose.position.z = 0.0
        msg.pose.orientation.w = 1.0
        msg.scale.x = 1.2
        msg.scale.y = 1.2
        msg.scale.z = 1.2
        if positive:
            msg.color.r, msg.color.g, msg.color.b = 1.0, 0.0, 0.0
        else:
            msg.color.r, msg.color.g, msg.color.b = 0.0, 0.0, 1.0
        msg.color.a = 1.0
        return msg

    return rclpy, node, publisher, marker


def bench_rviz(config, toggles, settle_s, interval_s, timeout_s=1.0):
    rclpy, node, publisher, marker = _start_bench_ros()
    log_file = tempfile.NamedTemporaryFile(prefix="rviz_render_", suffix=".log", delete=False)
    process = subprocess.Popen(
        ["bash", "-lc", f"source /opt/ros/jazzy/setup.bash && exec rviz2 -d {config}"],
        stdout=log_file, stderr=subprocess.STDOUT)
    try:
        window = find_window("render_bench.rviz - RViz", "rviz2", timeout=25.0)
        time.sleep(2.5)
        deadline = time.monotonic() + 5.0
        while publisher.get_subscription_count() < 1 and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)
        warm_pos = True
        for _ in range(4):
            publisher.publish(marker(warm_pos))
            warm_pos = not warm_pos
            time.sleep(0.1)
        publisher.publish(marker(True))
        time.sleep(0.5)
        x, y, w, h = window["x"], window["y"], window["width"], window["height"]
        bbox = (x + int(0.42 * w), y + int(0.30 * h), x + int(0.98 * w), y + int(0.88 * h))
        capture = FrameCapture(bbox).start()
        try:
            latencies = []
            target = False  # next toggle switches to blue
            for _ in range(toggles):
                time.sleep(settle_s)
                start_index = capture.count()
                t_send = time.monotonic()
                publisher.publish(marker(target))
                seen = capture.wait_flip(start_index, t_send, target, timeout_s)
                if seen is not None:
                    latencies.append((seen - t_send) * 1000.)
                target = not target
        finally:
            capture.stop()
        frames = capture.snapshot()
        rclpy.spin_once(node, timeout_sec=0.05)
        log_file.flush()
        log_text = Path(log_file.name).read_text(encoding="utf-8", errors="ignore")
        gl_match = re.search(r"OpenGl version:\s*([^\n]+)", log_text)
        return {
            "window": window, "capture_interval_ms": capture_interval_ms(frames),
            "latency_ms": summarize_ms(latencies), "toggles_requested": toggles,
            "opengl": gl_match.group(1).strip() if gl_match else None,
        }
    finally:
        process.terminate()
        try:
            process.wait(timeout=4)
        except subprocess.TimeoutExpired:
            process.kill()
        log_file.close()
        node.destroy_node()
        rclpy.shutdown()


def bench_tk(toggles, settle_s, interval_s, timeout_s=1.0):
    stats_file = tempfile.NamedTemporaryFile(prefix="tk_preview_stats_", suffix=".json",
                                             delete=False)
    stats_file.close()
    process = subprocess.Popen(
        [sys.executable, str(VIEWER_SCRIPT), "--stats-json", stats_file.name],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True)
    try:
        window = find_window("ArmEcho Lightweight Preview", "tk", timeout=15.0)
        x, y, w, h = window["x"], window["y"], window["width"], window["height"]
        bbox = (x, y, x + w, y + h)

        def send(pose):
            message = {"q_deg": pose, "t": time.monotonic()}
            process.stdin.write(json.dumps(message) + "\n")
            process.stdin.flush()
            return message["t"]

        pose_a = [-80.0, -80.0, -80.0, -80.0, -80.0]
        pose_b = [80.0, 80.0, 80.0, 80.0, 80.0]
        send(pose_a)
        time.sleep(0.4)
        capture = FrameCapture(bbox)
        capture.start()
        time.sleep(0.25)  # collect stationary reference frames
        latencies = []
        current = pose_a
        for _ in range(toggles):
            time.sleep(settle_s)
            frames = capture.snapshot()
            start_index = len(frames)
            reference = frames[-1][2] if frames else np.zeros((24, 32), dtype=np.uint8)
            noise = 0.0
            if len(frames) >= 4:
                diffs = [float(np.mean(np.abs(frames[i][2].astype(np.int16)
                                            - frames[i - 1][2].astype(np.int16))))
                         for i in range(len(frames) - 3, len(frames))]
                noise = float(np.median(diffs))
            threshold = max(2.5, 5.0 * noise + 1.0)
            current = pose_b if current == pose_a else pose_a
            t_send = send(current)
            seen = capture.wait_change(start_index, t_send, reference, threshold, timeout_s)
            if seen is not None:
                latencies.append((seen - t_send) * 1000.)
        capture.stop()
        frames = capture.snapshot()
        process.stdin.close()
        process.send_signal(signal.SIGTERM)
        try:
            process.wait(timeout=4)
        except subprocess.TimeoutExpired:
            process.kill()
        internal = None
        try:
            internal = json.loads(Path(stats_file.name).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
        return {
            "window": window, "capture_interval_ms": capture_interval_ms(frames),
            "latency_ms": summarize_ms(latencies), "toggles_requested": toggles,
            "internal_stats": internal,
        }
    finally:
        if process.poll() is None:
            process.kill()
        try:
            os.unlink(stats_file.name)
        except OSError:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--viewer", choices=("rviz", "tk", "both"), default="both")
    parser.add_argument("--toggles", type=int, default=10)
    parser.add_argument("--settle-s", type=float, default=0.70)
    parser.add_argument("--interval-s", type=float, default=0.70)
    parser.add_argument("--rviz-config", type=Path, default=DEFAULT_RVIZ_CONFIG)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if not os.environ.get("DISPLAY"):
        parser.error("DISPLAY is not set; run this on the desktop X display")
    result = {"display": os.environ.get("DISPLAY"), "toggles": args.toggles,
              "settle_s": args.settle_s, "interval_s": args.interval_s,
              "note": "latency = capture completion - publish/write time; bounded by capture interval"}
    if args.viewer in ("rviz", "both"):
        result["rviz"] = bench_rviz(args.rviz_config, args.toggles, args.settle_s, args.interval_s)
    if args.viewer in ("tk", "both"):
        result["lightweight_tk"] = bench_tk(args.toggles, args.settle_s, args.interval_s)
    if "rviz" in result and "lightweight_tk" in result:
        rviz_med = result["rviz"]["latency_ms"]["median"]
        tk_med = result["lightweight_tk"]["latency_ms"]["median"]
        result["comparison"] = {
            "median_difference_ms": None if rviz_med is None or tk_med is None else rviz_med - tk_med,
            "rviz_slower_factor": None if not tk_med else rviz_med / tk_med}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
