"""User-triggered local recording with structured upper-arm movement cues."""

import argparse
from bisect import bisect_right
from itertools import accumulate
import json
from pathlib import Path
from time import monotonic_ns
import tkinter as tk
from tkinter import ttk

import cv2
from PIL import Image, ImageTk

STAGES = (
    ("still", "静止", 5, "自然放松右臂，保持不动。让双肩、双髋和右手完整入镜。"),
    ("lateral", "左右", 6, "右腕慢慢向右、向左移动，各回到中间。身体尽量不动。"),
    ("vertical", "上下", 6, "右腕上下移动两次，再回到中间。"),
    ("depth", "前后", 7, "右腕向摄像头伸出，再收回，两次。保持躯干位置。"),
    ("circles", "连续大幅绕臂", 9, "右臂连续绕两到三圈。幅度以舒适且手腕仍在画面内为准。"),
    ("occlusion", "短时遮挡", 8, "用左手短暂挡住右腕，再移开。遮挡时保持右腕不动。做两次。"),
)
ENDS = tuple(accumulate(stage[2] for stage in STAGES))
COUNTDOWN_S = 6


def stage_at(seconds):
    return min(bisect_right(ENDS, seconds), len(STAGES) - 1)


class CaptureWindow:
    def __init__(self, root, destination, camera_index):
        self.root = root
        self.destination = destination
        self.camera_index = camera_index
        self.camera = self.writer = None
        self.image_size = None
        self.active = False
        self.timestamps = []
        self.output_started_ns = None
        root.title("Phase 9 · 本机摄像头动作录制")
        root.geometry("1000x780")
        root.minsize(730, 610)
        root.protocol("WM_DELETE_WINDOW", self.close)
        panel = ttk.Frame(root, padding=20)
        panel.pack(fill="both", expand=True)
        self.title = ttk.Label(panel, text="人体腕点验证录制", font=("Sans", 25, "bold"))
        self.title.pack(pady=(0, 6))
        self.instructions = ttk.Label(panel, wraplength=830, justify="center", font=("Sans", 14))
        self.instructions.pack(pady=(0, 12))
        self.image_panel = ttk.Label(panel, anchor="center")
        self.image_panel.pack(fill="both", expand=True)
        self.progress = ttk.Progressbar(panel, maximum=ENDS[-1])
        self.progress.pack(fill="x", pady=(12, 10))
        self.button = ttk.Button(panel, text="开启摄像头并录制", command=self.start)
        self.button.pack(pady=4)
        self.footer = ttk.Label(panel, text="只保存本机视频，无音频。关闭窗口可取消。")
        self.footer.pack(pady=6)
        self.instructions.configure(text="面向镜头，确保双肩、双髋和右腕入镜。点按钮后有 6 秒摆位时间。")

    def start(self):
        self.button.state(["disabled"])
        self.camera = cv2.VideoCapture(self.camera_index, cv2.CAP_V4L2)
        if not self.camera.isOpened():
            self.failed("摄像头无法打开。请确认未被其他应用占用。")
            return
        self.camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.camera.set(cv2.CAP_PROP_FPS, 30)
        self.active = True
        self.countdown_begin_ns = monotonic_ns()
        self.root.after(0, self.update)

    def update(self):
        if not self.active:
            return
        ok, bgr = self.camera.read()
        now = monotonic_ns()
        if not ok:
            self.failed("摄像头已打开，但读取视频帧失败。")
            return
        elapsed = (now - self.countdown_begin_ns) / 1e9
        if elapsed < COUNTDOWN_S:
            self.title.configure(text=f"准备 · {COUNTDOWN_S - int(elapsed)}")
            self.instructions.configure(text="请检查画面。双肩、双髋和右腕都应入镜。录制开始后跟随上方提示。")
        else:
            if self.writer is None:
                self.destination.mkdir(mode=0o700, parents=True, exist_ok=False)
                size = (bgr.shape[1], bgr.shape[0])
                self.image_size = [int(size[0]), int(size[1])]
                fps = self.camera.get(cv2.CAP_PROP_FPS)
                self.fps = float(fps if 5 <= fps <= 120 else 30.)
                self.writer = cv2.VideoWriter(str(self.destination / "original.partial.avi"),
                                              cv2.VideoWriter_fourcc(*"MJPG"), self.fps, size)
                if not self.writer.isOpened():
                    self.failed("无法创建视频文件。")
                    return
                self.output_started_ns = now
            recorded_s = (now - self.output_started_ns) / 1e9
            if recorded_s >= ENDS[-1]:
                self.finish()
                return
            i = stage_at(recorded_s)
            _, name, _, cue = STAGES[i]
            self.title.configure(text=f"{i+1}/{len(STAGES)}  {name} · {max(1, int(ENDS[i] - recorded_s + .99))} 秒")
            self.instructions.configure(text=cue)
            self.progress["value"] = recorded_s
            self.writer.write(bgr)
            self.timestamps.append(round(recorded_s * 1000))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        photo = Image.fromarray(rgb)
        photo.thumbnail((840, max(250, self.root.winfo_height() - 210)))
        self.image = ImageTk.PhotoImage(photo)
        self.image_panel.configure(image=self.image)
        self.root.after(4, self.update)

    def failed(self, message):
        self.close_camera()
        self.instructions.configure(text=message)
        self.title.configure(text="录制中断")
        self.footer.configure(text="请关闭窗口后重试。未完成录像不会进入分析。")
        if self.destination.exists():
            partial = self.destination / "original.partial.avi"
            partial.unlink(missing_ok=True)
            self.destination.rmdir()

    def finish(self):
        self.close_camera()
        start_s = (0, *ENDS[:-1])
        manifest = {
            "video": "original.avi", "nominal_fps": self.fps,
            "image_size": self.image_size,
            "frame_time_ms": self.timestamps,
            "stages": [{"id": stage[0], "label": stage[1], "start_s": start, "end_s": end}
                       for stage, start, end in zip(STAGES, start_s, ENDS, strict=True)],
        }
        (self.destination / "original.partial.avi").rename(self.destination / "original.avi")
        (self.destination / "capture.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        self.image_panel.configure(image="")
        self.title.configure(text="录制完成")
        self.instructions.configure(text="原视频已保存。请在 Codex 聊天中回复「录好了」。")
        self.footer.configure(text=str(self.destination))
        self.progress["value"] = ENDS[-1]
        print(f"CAPTURE_READY {self.destination}", flush=True)

    def close_camera(self):
        self.active = False
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        if self.camera is not None:
            self.camera.release()
            self.camera = None

    def close(self):
        self.close_camera()
        if self.destination.exists() and not (self.destination / "capture.json").exists():
            (self.destination / "original.partial.avi").unlink(missing_ok=True)
            self.destination.rmdir()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory to keep earlier recordings")
    root = tk.Tk()
    CaptureWindow(root, args.output.resolve(), args.camera)
    root.mainloop()


if __name__ == "__main__":
    main()
