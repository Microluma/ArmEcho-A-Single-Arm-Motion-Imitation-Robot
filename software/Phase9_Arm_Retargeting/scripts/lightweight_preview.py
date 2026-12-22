"""Lightweight Tk joint-state preview for RT-10 (no ROS required by default).

Reads newline-delimited JSON from stdin:

    {"q_deg": [0, 0, -90, 0, 0], "t": <optional monotonic stamp>}

or joint-state style ``{"name": [...], "position": [rad, ...]}``.  With
``--ros`` it subscribes to ``/phase9/realtime/joint_states`` instead.  The
window draws five joint-angle bars plus numeric values and keeps only the
newest message (no queue build-up).  Rendering is intentionally a separate
process so the realtime node latency metrics never include UI rendering.

    /usr/bin/python3 Phase9_Arm_Retargeting/scripts/lightweight_preview.py \
        --ros --stats-json /tmp/preview_stats.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import signal
import sys
import threading
import time

WIDTH, HEIGHT = 480, 320
BAR_BASE = 250
BAR_HEIGHT = 180


def percentile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    low = int(math.floor(pos))
    high = int(math.ceil(pos))
    if low == high:
        return float(ordered[low])
    return float(ordered[low] * (high - pos) + ordered[high] * (pos - low))


def summarize(values):
    if not values:
        return {"n": 0, "median": None, "p95": None, "max": None}
    return {"n": len(values), "median": percentile(values, 0.5),
            "p95": percentile(values, 0.95), "max": float(max(values))}


def parse_message(data):
    q = data.get("q_deg")
    if q is None and "position" in data:
        q = [math.degrees(float(v)) for v in data["position"]]
    if q is None:
        q = [0.0] * 5
    return [max(-180.0, min(180.0, float(v))) for v in list(q)[:5]] + [0.0] * max(0, 5 - len(q))


class Preview:
    def __init__(self, root, args):
        import tkinter as tk
        self.tk = tk
        self.root = root
        self.args = args
        root.title("ArmEcho Lightweight Preview")
        root.geometry(f"{WIDTH}x{HEIGHT}+120+120")
        root.configure(bg="#0e1116")
        root.protocol("WM_DELETE_WINDOW", self.request_stop)
        self.canvas = tk.Canvas(root, width=WIDTH, height=HEIGHT, bg="#0e1116",
                                highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.bar_bg = []
        self.bar_fg = []
        self.labels = []
        for i in range(5):
            x = 34 + i * 88
            self.bar_bg.append(self.canvas.create_rectangle(x, BAR_BASE - BAR_HEIGHT,
                                                            x + 52, BAR_BASE,
                                                            fill="#1c2430", outline="#33415a"))
            self.bar_fg.append(self.canvas.create_rectangle(x, BAR_BASE, x + 52, BAR_BASE,
                                                            fill="#3fa9f5", outline=""))
            self.labels.append(self.canvas.create_text(x + 26, BAR_BASE + 16, text=f"J{i + 1} 0.0",
                                                       fill="#d7e2f0", font=("TkDefaultFont", 10)))
        self.hint = self.canvas.create_text(WIDTH / 2, 18, text="waiting for joint states...",
                                            fill="#8fa3bf", font=("TkDefaultFont", 10))
        self.status = self.canvas.create_text(WIDTH / 2, HEIGHT - 16,
                                              text="lightweight preview | frames 0",
                                              fill="#8fa3bf", font=("TkDefaultFont", 9))
        self.lock = threading.Lock()
        self.latest = None
        self.received = 0
        self.drawn = 0
        self.dropped = 0
        self.draw_ms = []
        self.internal_ms = []
        self.e2e_ms = []
        self.stop = False
        self.state = "idle"
        self.ros_node = None
        self.node = None
        self.ros = None
        self.reader = None
        if args.ros:
            self._init_ros()
        else:
            self.reader = threading.Thread(target=self._read_stdin, daemon=True)
            self.reader.start()
        signal.signal(signal.SIGTERM, lambda *_: self.request_stop())
        signal.signal(signal.SIGINT, lambda *_: self.request_stop())
        self.root.after(4, self.tick)

    def _init_ros(self):
        import rclpy
        from sensor_msgs.msg import JointState
        rclpy.init()
        self.ros = rclpy
        self.node = rclpy.create_node("armecho_lightweight_preview")
        self.ros_node = self.node
        topic = self.args.topic
        self.node.create_subscription(JointState, topic, self._on_ros, 5)
        self.state = "ros"

    def _store(self, message):
        with self.lock:
            if self.latest is not None:
                self.dropped += 1
            self.latest = message
            self.received += 1

    def _on_ros(self, msg):
        now = time.monotonic()
        q = [math.degrees(v) for v in msg.position]
        self._store({"t": None, "recv": now, "q": parse_message({"q_deg": q})})

    def _read_stdin(self):
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            now = time.monotonic()
            self._store({"t": data.get("t"), "recv": now, "q": parse_message(data)})
        self.state = "eof"

    def request_stop(self):
        self.stop = True

    def _draw(self, q):
        c = self.canvas
        for i, value in enumerate(q):
            frac = (value + 180.0) / 360.0
            top = BAR_BASE - frac * BAR_HEIGHT
            c.coords(self.bar_fg[i], 34 + i * 88, top, 34 + i * 88 + 52, BAR_BASE)
            c.itemconfigure(self.labels[i], text=f"J{i + 1} {value:+.0f}")

    def tick(self):
        if self.stop:
            self.finish()
            return
        if self.ros_node is None and self.args.ros:
            self.ros.spin_once(self.node, timeout_sec=0.)
        with self.lock:
            message = self.latest
            self.latest = None
        if message is not None:
            started = time.monotonic()
            self._draw(message["q"])
            self.root.update_idletasks()
            done = time.monotonic()
            self.draw_ms.append((done - started) * 1000.)
            self.internal_ms.append((done - message["recv"]) * 1000.)
            if message["t"] is not None:
                self.e2e_ms.append((done - message["t"]) * 1000.)
            self.drawn += 1
            self.canvas.itemconfigure(self.status,
                                      text=f"lightweight preview | frames {self.drawn}")
            if self.args.max_messages and self.drawn >= self.args.max_messages:
                self.request_stop()
                self.finish()
                return
        self.root.after(4, self.tick)

    def finish(self):
        stats = {
            "received": self.received, "drawn": self.drawn, "dropped": self.dropped,
            "draw_ms": summarize(self.draw_ms),
            "receive_to_paint_ms": summarize(self.internal_ms),
            "send_to_paint_ms": summarize(self.e2e_ms),
        }
        if self.args.stats_json:
            Path(self.args.stats_json).write_text(json.dumps(stats, indent=2) + "\n",
                                                 encoding="utf-8")
        if self.node is not None:
            self.node.destroy_node()
        if self.ros is not None:
            self.ros.shutdown()
        try:
            self.root.destroy()
        except self.tk.TclError:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ros", action="store_true", help="subscribe to a ROS joint state topic")
    parser.add_argument("--topic", default="/phase9/realtime/joint_states")
    parser.add_argument("--stats-json", type=Path, default=None)
    parser.add_argument("--max-messages", type=int, default=None)
    args = parser.parse_args()
    import tkinter as tk
    root = tk.Tk()
    Preview(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()
