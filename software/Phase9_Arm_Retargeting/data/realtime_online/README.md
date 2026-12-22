# 在线实时链路实测（RT-03）

`vision_stream.py` → `latest_mailbox.py` → `realtime_node.py` 全链路，无 ROS 发布（`--no-ros`），来源为本地击剑教学视频前 300 帧（848×478，25 fps，`source_time_ms` 按视频节拍回放）。

复现（`software/` 下，视觉环境用仓库的 Phase 9 `.venv`）：

```bash
/usr/bin/python3 Phase9_Arm_Retargeting/scripts/realtime_node.py --no-ros \
  --spawn-video "<clip.mp4>" --vision-max-frames 300 \
  --out Phase9_Arm_Retargeting/data/realtime_online/summary_training_video.json
```

`summary_training_video.json` 结果（本机 i9-14900HX，2026-12-22；引擎默认 One-Euro 滚转滤波 + 在线安全层）：

- 采集 300 帧，节点读取 300 行、处理 266 帧，`dropped_by_queue = 34`（全部发生在启动标定的 1.43 s 内），状态计数 calibrating 11 / tracking 255；标定阻塞过去后队列等待回落（P95 0.18 ms），延迟不累积。
- MediaPipe LIVE_STREAM 推理（vision 进程 stderr 统计）：中位 16.9 ms、P95 23.3 ms、最大 46.8 ms；视频流输出 25.04 Hz。
- 端到端帧龄（采集时间戳 → 引擎+safety 输出）：中位 24.0 ms、P95 33.5 ms；最大值 1,445 ms 仅出现在标定那一帧。
- 引擎分项（中位 / P95）：gate 0.41 / 0.73 ms，roll 0.17 / 0.33 ms，solve 3.93 / 8.25 ms，total 4.56 / 9.16 ms。
- 在线安全层（RT-04，与 MediaPipe 进程并发）：255 帧检查，0 拦截，分类违规全为 0；最小净空 102 mm，最小条件数 69.2，近奇异标记 148 帧，TCP 体素无支撑 5 帧（诊断项）；单帧检查耗时中位 0.77 ms、P95 1.22 ms、最大 1.29 ms（离线单独审计同一实现为 0.35 / 0.38 / 0.92 ms）。
- 有效输出约 22.3 Hz（266 帧 / 11.92 s 活跃段，含一次标定停顿）。

其他已验证路径：

- 摄像头 0（640×480）：`realtime_node.py --no-ros --spawn-camera 0 --vision-max-frames 25`，25 帧全部处理，端到端中位 20.0 ms / P95 27.8 ms；无人入镜时状态为 `torso_low_confidence`，符合预期。
- ROS 2 发布：`--poses <300 帧归档关键点> --pace 3 --image-scale 1280 720` 在隔离域 87 启动，`ros2 topic echo --once /phase9/realtime/joint_states` 收到 5 关节 `JointState`；`realtime_preview.launch.py --show-args` 解析正常。
- 启动时模型加载约 5 s，不进入流式延迟统计。

已知限制：

- 启动标定（62 个种子最小二乘）在第 12 个有效帧触发，单帧约 1.34 s；期间输出停顿，首帧延迟很大，最新帧队列丢弃过期帧后恢复。后续可把标定移到启动阶段或异步进行。
- `capture_monotonic_ns` 取 `read()` 返回时刻，不含相机曝光/传输与采集线程调度中的固定延迟；RViz 渲染延迟未计入。
- 训练视频为教学片，单帧可能有多个目标；当前 `num_poses=1`，只取 MediaPipe 给出的第一人，仅用于链路验证，不用于动作精度评估。
