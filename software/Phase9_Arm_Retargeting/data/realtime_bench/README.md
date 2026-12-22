# 实时回放台架基线（RT-02）

由 `scripts/realtime_bench.py` 按 `assets/local_validation_01_gate` 的原始时间戳以 1x 节拍驱动 `realtime_engine.PostureEngine` 测得，未启动摄像头、MediaPipe 与 ROS。

复现（在 `software/` 下）：

```bash
/usr/bin/python3 Phase9_Arm_Retargeting/scripts/realtime_bench.py \
  Phase9_Arm_Retargeting/assets/local_validation_01_gate \
  --speed 1.0 --image-scale 1280 720 \
  --out Phase9_Arm_Retargeting/data/realtime_bench/latency_summary.json
```

本机（i9-14900HX，2026-12-22）结果：

- 1,229 帧全部处理，0 丢帧，输出 29.99 Hz；状态与归档逐帧一致，关节角最大差 0°。
- 引擎单帧 `total`：中位 8.83 ms、P95 11.80 ms（gate 0.80/0.97，roll 0.41/0.50，solve 7.61/10.38，filter 0.02/0.02）。
- 帧龄（模拟采集时刻 → 输出）：中位 9.13 ms、P95 13.58 ms；排队等待中位 0.16 ms、P95 0.26 ms。
- 启动标定在第 35 帧触发，单帧耗时 1.33 s，随后约 1.3 s 的帧序被阻塞（排队/帧龄最大值均由此产生）；在线实现需要把标定放在启动阶段，或配合最新帧队列丢弃积压帧。
- 时移滞后：最优滞后 0 ms，零滞后方向误差中位约 9.4e-6°（J1–J4 拟合精确；J5 滚转的滤波滞后不在方向误差内）。
- 预算对照：仅引擎+队列，P95 13.58 ms，对照 150 ms 目标余量充足；MediaPipe Lite CPU 推理引用值 P50 10.6 ms / P95 17.2 ms（README），合计仍低于 150 ms，但摄像头采集、ROS 发布与 RViz 渲染延迟尚未测量。

`latency_summary.json` 包含逐项统计、预算判断、归档一致性与 `tracking_lag` 字段。
