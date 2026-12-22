# RT-10 渲染延迟：RViz vs 轻量 Tk 预览

`bench_render_latency.py` 在同一台桌面显示上分别驱动 RViz 和 `lightweight_preview.py`，用同一个 ffmpeg x11grab（60 fps）抓屏线程测“发布/写入 → 屏幕像素变化”的端到端可见延迟。测量环境：Xorg 显示 `:1`（4096×2560，GNOME/Mutter 合成器），RViz 报告 OpenGL 4.6（GLSL 4.6），抓屏间隔中位 16.7 ms（P95 17.4 ms），因此单次读数带约一帧抓屏粒度（±17 ms），数值偏保守上限，适合同环境相对比较。

## 被测路径

- **RViz**：用最小配置 `config/render_bench.rviz`（Grid + Marker 显示 `/render_bench/marker`）启动 `rviz2`，发布 1.2 m 立方体 Marker 在红/蓝之间切换，在 3D 视口中心区域检测 mean(R)−mean(B) 变号；窗口 640×546，RViz 启动后等 2.5 s 再测。
- **轻量预览**：`scripts/lightweight_preview.py`（Tkinter，480×320，五个关节角柱状图 + 数值）。独立进程运行，默认从 stdin 读 JSON 行（`{"q_deg": [...], "t": ...}`），也可 `--ros` 订阅 `/phase9/realtime/joint_states`；只保留最新一条消息、不排队。基准时交替写入 ±80° 五个关节位姿，抓屏检测画面变化；同一轮读取 viewer 自己写入的 `--stats-json`（接收→绘制完成耗时）。

## 实测结果（`data/render_latency/summary.json`，2026-12-22，10 次切换）

| 路径 | 外部可见延迟 中位 / P95 / 最大 | 抓屏间隔 中位 / P95 | 内部处理耗时 中位 / P95 |
|---|---:|---:|---:|
| RViz（Marker 立方体） | 71.3 / 78.0 / 78.0 ms | 16.7 / 17.4 ms | 未测（进程内） |
| 轻量 Tk 预览（外部） | 41.8 / 56.6 / 57.3 ms | 16.7 / 17.5 ms | 接收→绘制 2.45 / 3.90 ms；绘制 0.62 / 1.18 ms |

两者中位差 29.4 ms，RViz 约为轻量预览的 1.70 倍。Tk 预览内部“收到消息→update_idletasks 返回”只有约 2.5 ms，外部可见延迟的大头来自合成器/显示合成与抓屏粒度，说明这部分是显示栈固有开销，不是绘制逻辑慢。

## 结论与用法

- RViz 比轻量 Tk 预览多出约 30 ms 的可见延迟（在最小场景下），因此低延迟观测不要把 RViz 的回显当作实时性指标；RViz 仍保留给完整三维模型、TF、MoveIt 等验证流程，现有 `realtime_preview.launch.py` / `realtime_preview.rviz` 未改动。
- 轻量预览作为可选查看器：`lightweight_preview.py --ros`（或 stdin 管道）单独进程运行，只画关节柱状示意，不加载机器人模型；适合调试实时链路时低延迟看数值/趋势。它不是 RViz 的替代品（没有三维姿态与场景）。
- **渲染已与延迟指标路径分离**：`realtime_node.py` 的 `latency_ms.end_to_end_from_capture` 只统计采集时间戳→队列→引擎/安全输出的帧龄，不含任何 UI 渲染；轻量预览是独立进程，慢或崩溃都不阻塞节点；渲染延迟只用本基准脚本单独测量，不混入节点摘要。
- 局限：单机单次测量（10 次切换、单一窗口尺寸、最小 RViz 场景与 Marker 立方体，非完整机器人网格场景）；Mutter 合成与抓屏会放大读数；换机器/窗口大小/软件渲染会不同。

## 复现

需要桌面 X 显示与 ROS 2（RViz 半程需要 rclpy）：

```bash
source /opt/ros/jazzy/setup.bash
DISPLAY=:1 XAUTHORITY=/run/user/1000/gdm/Xauthority \
ROS_DOMAIN_ID=91 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
  /usr/bin/python3 software/Phase9_Arm_Retargeting/scripts/bench_render_latency.py \
  --toggles 10 --settle-s 0.6
```

只用轻量预览或只用 RViz 时加 `--viewer tk` / `--viewer rviz`；`lightweight_preview.py` 不需要 ROS 也能以 stdin 方式运行。无 GUI 的 CI 只跑工具函数与检测逻辑单测（`tests/test_render_latency.py`）。
