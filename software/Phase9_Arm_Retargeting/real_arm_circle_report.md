# 真人连续大幅绕臂的 TCP 位置跟随

从公开的真人无器械绕臂示范中选取原视频 15.015～23.991 s 的连续镜头。MediaPipe Pose Landmarker Lite 提取右臂及躯干关键点。同一批 270 帧观测分别以原时钟和时间间隔乘二的时钟输入位置跟随求解，每组都重新求解并做自碰撞检查。此处的半速意味着目标到来间隔翻倍，录像姿态和置信度保持相同。原视频只用于提取关键点，报告配套视频为 RViz 回放。[DVIDS · Arm Circles，Capt. Matthew Holfinger](https://www.dvidshub.net/video/551356/arm-circles)

沿用 0.30 倍位移缩放、同一 RViz 参考姿态以及 50°/s 的虚拟逐帧变化上限。TCP 目标在直立坐标中的峰峰值为 X **63.4 mm**、Y **180.7 mm**、Z **201.0 mm**。此前合成绕臂对应 X/Y/Z 约 150/30/144 mm。原速实测的相邻目标差最大值为 76.07 mm，发生在片段 8.942 s。这里测量的是单目关键点映射的目标变化，没有独立人体测量可以区分真实腕部运动和视觉估计波动。

## 连续运动

原始输入有 11 帧用于建立参考，之后 259 帧均有效，没有观测到低于本次置信度门限后又恢复的事件。连续跟随和受控遮挡实验分开统计。

| 输入与速度 | 有效帧 | 位置误差中位数（mm） | P95（mm） | 最大误差（mm） | 单轴最大帧差，30 Hz（°） | 自碰撞 / 加密检查点 |
|---|---:|---:|---:|---:|---:|---:|
| 真人原速 | 259 | 24.94 | 51.72 | 78.80 | 1.67 | 0 / 4,427 |
| 真人半速 | 259 | 1.76 | 33.78 | 63.76 | 1.67 | 0 / 7,083 |
| 合成 6 s 两圈 | 181 | 0.012 | 13.73 | 19.65 | 1.67 | 0 / 2,313 |
| 合成 12 s 两圈 | 361 | 0.0045 | 0.011 | 0.013 | 1.25 | 0 / 2,647 |

合成轨迹按相同的 30 Hz 时间格复算关节帧差。半速真人相邻原始观测的时间间隔约为 67 ms，因此表中用统一的 30 Hz 插值网格比较帧差。两种真人回放的最大虚拟关节变化率均为 50°/s。半速把触到单步上限的帧数从 242 降到 140。真人与合成输入的动作轨迹、方向幅度和速度分布均有差异，误差差值无法单独归因于视觉。

## 受控遮挡恢复

原始片段未触发掉帧。为同时验证恢复行为，单独将片段时间 3.60～4.07 s 的右腕点标为不可用，共 14 帧，人体原始关键点数据保留。恢复模式沿用此前对照中的直接恢复。恢复窗口按相同的源录像区间比较，即恢复后源时间 0.20 s 内的 7 帧；该区间在半速回放中长约 0.40 s。

| 速度 | 恢复外连续段 P95（mm） | 恢复窗口 P95（mm） | 恢复首帧误差（mm） | 恢复后首次进入 5 mm（回放时间，s） | 自碰撞 / 加密检查点 |
|---|---:|---:|---:|---:|---:|
| 原速 | 56.82 | 92.65 | 99.17 | 0.267 | 0 / 4,241 |
| 半速 | 33.99 | 95.22 | 103.82 | 0.534 | 0 / 6,815 |

屏蔽区间结束时，前后两个有效目标相距 131.86 mm。半速改善了恢复区间之外的连续跟随，但这个受控遮挡的恢复首帧仍有约 100 mm 偏差。两组进入 5 mm 误差带发生在相同源录像帧，按回放时间半速组用时加倍。本测试的遮挡组使用真人图像所提取的轨迹和人工屏蔽窗口。

四组 MoveIt 自碰撞检查覆盖 22,566 个状态，相邻检查点间隔最多 10 ms 且任一轴角差最多 0.10°。模型使用原简化碰撞体、仿真 ACM 和 V1.5 临时限位。复现和回放均在隔离的无器械仿真环境中完成，POE 零位、TCP 和原始 STL 保持不变。

## 输出与复测

![真人绕臂的 RViz 位置跟随](visualization/real_arm_circle/rviz_real_circle.png)

[原速 RViz 回放](visualization/real_arm_circle/rviz_real_original.mp4) · [半速 RViz 回放](visualization/real_arm_circle/rviz_real_half.mp4) · [对照曲线](visualization/real_arm_circle/real_circle_comparison.png) · [统计 JSON](data/real_arm_circle/summary.json)

[已提取的关键点数据](data/real_arm_circle/pose_frames.jsonl)含源视频帧号和原始时间。从已提取数据复测可沿用 [Phase 9.2 的隔离 MoveIt 仿真](position_preview_report.md#复测)，加载同一 ROS 域和环境后，在 `software` 中运行。

```bash
PYTHONPATH="$PWD:$PWD/Phase8_Workspace_Analysis/scripts:$PYTHONPATH" \
  /usr/bin/python3 Phase9_Arm_Retargeting/scripts/compare_real_arm_circle.py
```

将域切为 88 后可在 RViz 播放已经验证的轨迹，选择 `real-clean-original`、`real-clean-half`、`real-masked-original` 或 `real-masked-half`。

```bash
export ROS_DOMAIN_ID=88 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
ros2 launch "$PWD/Phase9_Arm_Retargeting/scripts/position_preview.launch.py" variant:=real-clean-original
```
