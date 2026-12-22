# Phase 9.2 录像驱动的 TCP 位置跟随仿真

使用 Phase 9.1 已保存的无器械上肢录像关键点，通过现有五轴 POE 计算位置跟随，再用 ROS 2 Jazzy 和 RViz 回放数字模型。蓝点是映射目标，绿点固定在 URDF 的 `tcp` TF 帧，橙线显示位置偏差。回放只在隔离的 RViz 域发布虚拟关节状态。原始 STL、POE 零位、URDF 和 TCP 保持原样。

![RViz 中的目标点和实际 TCP](visualization/position_preview/rviz_tcp_position_following.png)

## 跟随与碰撞结果

| 指标 | 结果 |
|---|---:|
| 录像时长 | 6.867 s |
| 总帧、有效跟随帧 | 207、167 |
| 标定、低置信度帧 | 11、29 |
| 有效帧位置误差的中位数、P95 | 6.49 mm、35.26 mm |
| 有效帧位置误差的 RMS、最大值 | 17.19 mm、40.80 mm |
| 单轴相邻帧最大角差 | 1.70° |
| 达到逐帧变化上限的有效帧 | 103 |
| 最小临时关节限位余量 | 21.89° |
| 加密检查状态数、自碰撞状态数 | 2,323、0 |

最大误差发生于录像第 **2.833 s**。该帧在变化上限处，肩部参考系下目标为 (229.59, 191.22, 336.16) mm，实际 TCP 为 (217.43, 220.91, 361.36) mm。跟随误差统计覆盖全部有效帧。低置信度帧保持上一有效姿态并隐藏目标点，直到检测恢复。RViz 的目标轨迹也在遮挡处断开。

相邻录像帧的关节角按时间做分段线性插值，加密到相邻检查点时间间隔最多 10 ms，任一轴角差最多 0.10°。每个点经 `/check_state_validity` 核验，另以已知的零位和机械手碰柱姿态作阴阳对照。有限步长检查使用当前六个简化碰撞体和仿真 ACM，场景为空。回放时比较了 40 组时间戳一致的 RViz TCP TF 与 POE，最大位置误差为 6.52×10⁻¹³ m。

## 映射与取舍

- 以前 12 个连续有效帧建立人体侧参考。腕部在躯干坐标系中的右、前、上位移缩放为 **0.30 倍**，分别映射到直立显示坐标的 X、Y、Z，再转换为肩部坐标下的 TCP 位置目标。
- 预备姿态使用 J1～J5 = `(−10°, 5°, −25°, 25°, 15°)`，其零位定义与机械臂 POE 零位各自独立。参考点换用前，同一录像和步长设置下的 P95 位置误差为 54.35 mm。当前设定保留原目标变化和较大的关节限位余量。
- 位置逆解只使用 XYZ。用上帧关节向量作为连续性参考，在临时关节限位和单步变化范围内做有界最小二乘。TOOL +Z 的方向保持自由。50°/s 用于限定这一录制片段的虚拟逐帧变化，1.70° 是此录像的观测最大帧差。这个上限被频繁触发，快速变化仍存在可见滞后。
- 结果适用于这段录像、缩放和临时模型。摄像头端到端延迟、外部物体碰撞及实物运动均未在此轮测量。

[完整 RViz 回放](visualization/position_preview/rviz_tcp_position_following.mp4) · [目标、实际、误差与关节曲线](visualization/position_preview/tcp_position_tracking.png) · [统计 JSON](data/position_preview/summary.json) · [逐帧记录](data/position_preview/recorded_tcp_preview.npz)

## 复测

在 `software` 根目录启动隔离的 MoveIt 2 仿真。

```bash
source /opt/ros/jazzy/setup.bash
source ros2_ws/install/setup.bash
export ROS_DOMAIN_ID=87 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
ros2 launch arm5dof_moveit_config collision_audit.launch.py profile:=simulation
```

另一终端加载相同环境与域，运行离线验证。

```bash
PYTHONPATH="$PWD:$PWD/Phase8_Workspace_Analysis/scripts:$PYTHONPATH" \
  /usr/bin/python3 Phase9_Arm_Retargeting/scripts/solve_position_preview.py
```

使用域 88 回放已经验证的文件。播放一次后保持结束姿态，避免循环重置造成跳变。

```bash
export ROS_DOMAIN_ID=88 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
ros2 launch "$PWD/Phase9_Arm_Retargeting/scripts/position_preview.launch.py"
```

输入素材及署名见 [Phase 9.1 感知原型](README.md#素材来源)。
