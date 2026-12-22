# 真人绕臂录像腕点滤波对照

沿用原 270 帧真人无器械绕臂录像、0.30 倍位移映射、同一参考姿态及 50°/s 虚拟关节变化上限。对躯干坐标下的相对腕部位移施加 3 Hz 一阶因果低通，一帧仅使用当前及过去观测。计算在源录像时钟上完成，原速和半速共享相同的滤波目标，之后分别求解。位移映射是固定的仿射变换，因此对映射后的位移序列做同一低通得到相同的目标。

受控缺失沿用片段 3.60～4.07 s 屏蔽 14 帧腕点。滤波器在失效期间停止，识别恢复时用新观测重置，不跨缺失区间插值。复用原来的直接恢复逻辑。个别有界优化的迭代预算由 35 增至 120，原有关节范围、逐帧角差约束和求解残差定义保持原值。未滤波基线沿用上轮轨迹并重新做 MoveIt 检查。

## 目标跳变与延迟

| 原片相邻有效帧目标位移 | 未滤波 | 3 Hz 低通 |
|---|---:|---:|
| P95 | 25.96 mm | 20.62 mm |
| 最大值 | 76.07 mm | 41.91 mm |
| 超过 30 mm 的帧间位移 | 6 次 | 4 次 |

位移只在相邻且均有效的观测之间统计。受控遮挡后的首帧目标与原始目标一致，跨缺失段约 131.86 mm 的目标位移仍存在。较小的连续帧跳变和恢复首帧处的跳变是两个不同的现象。

在无缺失片段上，将整段输出与平移后的三维原始目标波形对齐，以位置均方误差最小的时移估算延迟。两端各留出 0.75 s。滤波目标自身估计滞后 **38 ms 源录像时间**，等效半速回放的 **76 ms**。原速实际 TCP 的估计滞后从 **24 ms** 增至 **57 ms**，增加 **33 ms**；半速从 **28 ms** 增至 **94 ms**，增加 **66 ms**。这些数字反映波形对齐，无法解释为每一帧的固定延迟或摄像头端到端延迟。

## 跟随误差

按同一未经滤波的目标评分。原片没有低置信度中断，受控遮挡恢复取重新有效后 0.20 s 的源录像窗口，共 7 帧，半速回放中这个窗口对应 0.40 s。

| 片段的 TCP 误差 P95 | 原速未滤波 | 原速滤波 | 半速未滤波 | 半速滤波 |
|---|---:|---:|---:|---:|
| 原片连续跟随 | 51.72 mm | 55.04 mm | 33.78 mm | 38.33 mm |
| 受控遮挡之外的连续跟随 | 56.82 mm | 60.06 mm | 33.99 mm | 38.44 mm |
| 受控遮挡恢复窗口 | 92.65 mm | 93.76 mm | 95.22 mm | 90.37 mm |

受控遮挡恢复首帧误差原速为 99.17→100.28 mm，半速为 103.82→99.87 mm。恢复时误差首次低于 5 mm 的回放时间，原速为 0.267→4.771 s，半速为 0.534→9.542 s。该指标受恢复后的持续动作影响，表示一次阈值穿越，不能理解为静止目标的稳定时间。

统一以 30 Hz 对回放轨迹采样，原速和半速、滤波和未滤波的最大单轴帧差均为 **1.67°**。原片中触到步长上限的观测帧，原速为 242→237，半速为 140→122。四组滤波轨迹共 **21,652** 个加密检查点，原四组基线复查 **22,566** 个加密点，均未检出自碰撞。检查间隔最多 10 ms，任一轴增量最多 0.10°。

本片段用低通换来了较小的目标尖峰和略少的步长饱和，但连续跟随误差和延迟均上升。本轮继续保留未滤波版作为比较基线。POE 零位、TCP、原始 STL、位移缩放及关节约束均保持不变。

## RViz 回放与复测

并排回放左侧为上轮未滤波结果，右侧为本轮滤波结果。蓝色标记原始目标，绿色标记实际 TCP，琥珀色标记滤波目标。两侧各有录像时钟，数值对比按源帧计算。

![原速未滤波与滤波的 RViz 对照](visualization/wrist_filter/rviz_filter_comparison.png)

[原速并排回放](visualization/wrist_filter/rviz_compare_original.mp4) · [半速并排回放](visualization/wrist_filter/rviz_compare_half.mp4) · [位移跳变与误差曲线](visualization/wrist_filter/filter_comparison.png) · [统计 JSON](data/wrist_filter/summary.json) · [未滤波碰撞复查](data/wrist_filter/unfiltered_recheck.json)

沿用 [Phase 9.2 的隔离 MoveIt 仿真](position_preview_report.md#复测)。在另一终端加载同一 ROS 域和环境并执行。

```bash
PYTHONPATH="$PWD:$PWD/Phase8_Workspace_Analysis/scripts:$PYTHONPATH" \
  /usr/bin/python3 Phase9_Arm_Retargeting/scripts/compare_wrist_filter.py
```

在独立的 RViz 域播放已验证结果。四种设置是 `filter-clean-original`、`filter-clean-half`、`filter-masked-original` 和 `filter-masked-half`。

```bash
export ROS_DOMAIN_ID=88 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
ros2 launch "$PWD/Phase9_Arm_Retargeting/scripts/position_preview.launch.py" variant:=filter-clean-original
```
