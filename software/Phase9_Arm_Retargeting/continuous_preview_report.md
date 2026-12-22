# 连续大幅度 TCP 位置跟随仿真

用无掉帧的合成人体关键点生成连续两圈肩臂绕圈。人体腕点的左右峰峰值约 500 mm，上下峰峰值约 480 mm。保持 Phase 9 的 0.30 倍映射后，直立显示坐标下的 TCP 目标范围约为左右 **150 mm**、前后 **30 mm**、上下 **144 mm**，两圈合计约 933 mm。合成肘位置满足上臂 290 mm、前臂 260 mm 的固定体段长度。两组空间目标相同，动作时长分别设为 6 s 与 12 s，均以 30 Hz 重采样。

复用现有五轴位置求解、50°/s 的仿真逐帧变化上限、V1.5 临时数字限位、简化碰撞体和 MoveIt 仿真 ACM。比较仅涉及 TCP 位置。姿态从既有 RViz 参考位开始，动作前后各有 0.5 s 静止区间。下表位置误差只统计两圈动作区间。

| 测试项 | 6 s 两圈 | 12 s 两圈 |
|---|---:|---:|
| 目标最大速度 | 240.56 mm/s | 120.36 mm/s |
| TCP 误差 P95 | **13.73 mm** | **0.011 mm** |
| TCP 最大误差 | 19.65 mm | 0.013 mm |
| 单轴相邻帧最大变化 | 1.70° | 1.23° |
| 触到当前单步上限 | 64 / 181 帧 | 0 / 361 帧 |
| MoveIt 自碰撞 / 加密检查点 | 0 / 2,313 | 0 / 2,647 |

在 6 s 轨迹上独立检查了 181 个动作目标。每个目标均找到既满足静态位置容差又通过自碰撞检查的构型，最大目标残差低于 0.001 mm。两种跟随轨迹也分别通过加密插值碰撞检查，采样间隔不超过 10 ms 且任一轴步长不超过 0.10°。分析结论适用于这条无器械合成轨迹和当前仿真模型。慢组的残差描述数字模型内的求解结果，真实摄像头估计、实物标定和控制误差需要各自测量。

在这个幅度下，较快回放仍出现了跟随滞后，且发生在无掉帧条件下。较慢回放的同一路径没有触发逐帧变化上限。因而下一轮加入真实录像时可以把这一组作为对照，分别统计连续快动作和遮挡恢复的误差。

[目标与实际路径及误差曲线](visualization/continuous_preview/continuous_comparison.png) · [6 s RViz 回放](visualization/continuous_preview/rviz_normal.mp4) · [12 s RViz 回放](visualization/continuous_preview/rviz_slow.mp4) · [数值记录](data/continuous_preview/summary.json)

![连续绕圈的 RViz 示意](visualization/continuous_preview/rviz_continuous_circle.png)

## 复测

按 [Phase 9.2 的说明](position_preview_report.md#复测) 启动隔离的 MoveIt 仿真，在另一终端加载同一 ROS 域和环境。

```bash
PYTHONPATH="$PWD:$PWD/Phase8_Workspace_Analysis/scripts:$PYTHONPATH" \
  /usr/bin/python3 Phase9_Arm_Retargeting/scripts/compare_continuous_preview.py
```

使用独立的 RViz 域回放已验证轨迹，选择 `normal-circle` 或 `slow-circle`。蓝点表示目标，绿点表示实际 TCP。

```bash
export ROS_DOMAIN_ID=88 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
ros2 launch "$PWD/Phase9_Arm_Retargeting/scripts/position_preview.launch.py" variant:=normal-circle
```

POE 零位、TCP、原始 STL 与原有录像和回放保持原样。
