# Phase 9.4 遮挡恢复目标过渡对照

使用同一段无器械录像、同一虚拟参考姿态和 **0.30 倍**腕部位移映射。临时关节范围、50°/s 的虚拟逐帧变化上限和现有 MoveIt 碰撞模型一致。两段低置信度期间均保持姿态。直接恢复重现 Phase 9.2 的原始关节数组，另外测试 100、200 和 300 ms 三种过渡。

恢复首帧从暂时保持的实际 TCP 出发，过渡曲线权重由 0 平滑增到 1，并逐帧与当前原始目标混合。过渡时长只改变虚拟位置求解所用目标。下表的跟随误差统一使用未经混合的原始 TCP 目标。两次恢复分别发生于录像的 2.833 s 和 5.800 s。

## 结果

| 方案 | 全片 P95 误差（mm） | 全片最大误差（mm） | 两次恢复后首次进入 5 mm（s） | 恢复首帧单轴最大角差（°） | 全片最大单轴帧差（°） | 自碰撞 / 检查点 |
|---|---:|---:|---|---|---:|---:|
| 直接恢复 | **35.26** | **40.80** | **0.667 / 0.933** | 1.65 / 1.65 | 1.70 | 0 / 2,323 |
| 100 ms | 39.82 | 59.04 | 0.700 / 0.967 | 0 / 0 | 1.70 | 0 / 2,325 |
| 200 ms | 42.01 | 59.04 | 0.700 / 0.967 | 0 / 0 | 1.70 | 0 / 2,322 |
| 300 ms | 46.17 | 59.42 | 0.700 / 0.967 | 0 / 0 | 1.70 | 0 / 2,325 |

四组均使用同样的 167 个有效帧。状态有效性检查沿关节分段线性插值完成，时间间隔不超过 10 ms 且单轴增量不超过 0.10°。环境为当前空仿真场景，用既有碰撞体和 ACM。恢复时间以首次进入 5 mm 误差带为准。

直接恢复时，两次恢复首帧的原始目标分别离保持期间的 TCP 59.04 和 51.57 mm。混合令恢复首帧的过渡目标等于保持的 TCP，因此首帧关节保持静止，但实际 TCP 与原始目标之间仍有同样的距离。三种混合方案都没有降低全片最大关节帧差。100 ms 对全段误差的影响最小，但 P95 仍增加 4.56 mm。在本录像和现有虚拟步长约束下，保留**直接恢复**作为位置跟随基线。新录像应单独验证姿态识别恢复时的置信度波动和目标跳变。

## 回放与复测

![左为直接恢复，右为 100 ms 过渡](visualization/recovery_preview/rviz_recovery_comparison.png)

[RViz 并排回放](visualization/recovery_preview/rviz_recovery_comparison.mp4) · [误差、过渡目标偏差与关节帧差曲线](visualization/recovery_preview/recovery_comparison.png) · [统计 JSON](data/recovery_preview/summary.json)

沿用 [Phase 9.2 的隔离 MoveIt 仿真启动命令](position_preview_report.md#复测)，另一个终端加载同一 ROS 域和环境。

```bash
PYTHONPATH="$PWD:$PWD/Phase8_Workspace_Analysis/scripts:$PYTHONPATH" \
  /usr/bin/python3 Phase9_Arm_Retargeting/scripts/compare_recovery_preview.py
```

在隔离的 RViz 域播放已验收的对照数据。可选 `direct`、`100ms`、`200ms` 或 `300ms`。蓝色为原始目标，绿色为实际 TCP，琥珀色为过渡目标。录像和截图上的时间坐标来自各自的回放。

```bash
export ROS_DOMAIN_ID=88 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
ros2 launch "$PWD/Phase9_Arm_Retargeting/scripts/position_preview.launch.py" variant:=100ms
```

现有模型、POE 零位、TCP 和原始 STL 均保留原样。本次结论适用于当前录像及仿真设定。
