# 姿态模仿（posture-follow）模式：问题诊断与 80% 相似度达成记录

> 历史归档：本文是 4 关节原型（J1–J4 方向跟随，J5 固定 11.62°）。随后 J5 已接入前臂滚转跟踪并成为默认路径（`--mapping posture`，J1–J5），新结果见 `../report.md`；本文保留为“加 J5 之前”的对照记录。
>
> 对象：`assets/local_validation_01_gate/` 同一段本机录像（41 s、1,229 帧、1,124 有效跟踪帧）。旧位置模式见 `../position_follow/report.md`，本目录只新增当时的姿态模仿结果。

## 1. 为什么旧回放和视频差很多

旧路径是**纯 TCP 位置跟随**：`target = anchor + 0.30 × δwrist`，再用位置 IK 解 3 个约束；起点的 `reference_q_deg=[-10, 5, -25, 25, 15]°` 只按工作空间方便选定。人体关节角（肘屈曲）在 `human_arm.py` 里算了但从未进入映射。在同一 1,124 个有效帧上量化：

| 指标（旧位置模式） | 数值 |
|---|---:|
| 起始姿态与人物中立姿态的上臂 / 前臂方向偏差 | 39.0° / 64.8° |
| 全程上臂方向误差 中位 / P95 | 22.1° / 38.6° |
| 全程前臂方向误差 中位 / P95 | 41.2° / 65.1° |
| 肘屈曲：人体范围 / 机器人范围 | 30.1–88.7° / 5.7–55.9° |
| 肘屈曲相关系数 | 0.032 |
| 位移幅度 | 恒为 0.30× |
| 相似度（见第 3 节定义） | **69.2 %** |

轴映射本身没有符号错误：每段人体位移与映射目标的相关为 R↔X、F↔Y、U↔Z 各 1.00（除方向外完全成比例）。差异来自"不做关节角映射 + 起点不符 + 0.30 倍缩小"。

## 2. 新方案：上臂 / 前臂方向跟随（J1–J4）

`scripts/posture_follow_preview.py`：

1. 人体：在躯干系（right / forward / up = display X / Y / Z）取肩→肘、肘→腕单位向量 `u_h, f_h`（沿用 `pose_gate.py` 的门限与有效帧判定）。
2. 机器人：`ShapeModel.tcp_and_segments(q)` 给出上臂（肩→J3）、前臂（J3→J5）单位方向 `u_r(q), f_r(q)`。
3. 逐帧解 `min_q ‖u_r−u_h‖² + ‖f_r−f_h‖² + 0.002·‖q−q_prev‖²`，带单轴步长窗与关节限位，`least_squares` + 解析雅可比。
4. 标定：前 12 个有效帧的中立方向拟合起始姿态 `q0`（方向残差 3.4e-9，限位最小余量 19.5°）。
5. 限位：使用几何预扫边界减 3°（J1 ±177°、J2 −53.31°…159.00°、J3 ±177°、J4 −130.44°…73.81°、J5 ±177°）；`profile:=simulation` 的临时限位下 72.6% 的帧会被卡住，必须放宽。
6. 虚拟速率上限 400°/s（旧 50°/s 是为 0.30× 位置模式设的；人体上臂方向帧间变化中位 1.13°、最大 22.1°/帧）。
7. J5 保持标定值 11.62°（当前提取没有右手关键点，无法测前臂旋前）。
8. 校验：与位置模式相同的 `densify`（≤10 ms、≤0.1°）+ MoveIt `/check_state_validity`（simulation ACM）。

起始姿态 `q0 = [-14.25, -33.83, -107.67, 6.73, 11.62]°`；全程关节范围 J1 −96.1…1.4°、J2 −36.5…28.4°、J3 −151.1…−12.7°、J4 1.8…60.4°、J5 11.62°。

## 3. 结果对比（同一录像、同一 1,124 有效帧）

相似度定义：对每个有效帧取角度误差 Δ，单分量相似度 `clip(1 − Δ/90°, 0, 1)`；`S = mean(S_upper, S_forearm, S_elbow)`，其中肘用 `|Δflex|`。80% 即 S ≥ 0.80。

| 指标 | 旧位置模式 | posture-follow |
|---|---:|---:|
| 上臂方向误差 中位 / P95 | 22.1° / 38.6° | **0.00001° / 0.00005°** |
| 前臂方向误差 中位 / P95 | 41.2° / 65.1° | **0.000008° / 0.00004°** |
| 肘屈曲平均绝对差 | 20.24° | **0.016°** |
| 肘屈曲相关系数 | 0.032 | **0.9998** |
| 机器人肘范围 | 5.7–55.9° | 30.1–88.7°（= 人体） |
| S_upper / S_forearm / S_elbow | 0.751 / 0.551 / 0.775 | 0.99975 / 0.99998 / 0.99982 |
| **综合相似度 S** | **69.2 %** | **99.985 %** |
| 自碰撞 / 加密检查状态 | 0 / 12,941 | **0 / 31,242** |
| 步长饱和帧 | — | 8（最大单轴帧差 15.2°，400°/s） |

数据：`similarity_vs_position.json`、`preview_summary.json`。

## 4. 边界与限制

- 上表是**虚拟模型**结果；关节限位用几何预扫值，真实机械限位、线束和实机速度未验证。
- 400°/s 只用于离线预览；实机需要按驱动器能力重新定速，必要时把关节角乘以统一增益（<1）以换取更小速度。
- J5（前臂旋前/腕滚转）未模仿：`extract_pose.py` 目前只取左手关键点，若加入右手 index/pinky/thumb 可估计前臂旋前方向。
- 结果基于单段 41 s 录像与 MediaPipe 单目骨架；深度与遮挡误差与位置模式相同。
- 肘部存在上下两条解支（拟合选到 J3≈−108°、J4≈+6.7° 的支）；跨支跳变由步长窗抑制，未做显式分支锁定。

## 5. 复现

```bash
# 终端 A：MoveIt 仿真（隔离域 89）
cd software && source /opt/ros/jazzy/setup.bash && source ros2_ws/install/setup.bash
export ROS_DOMAIN_ID=89 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
ros2 launch arm5dof_moveit_config collision_audit.launch.py profile:=simulation use_rviz:=false

# 终端 B：求解 + 校验（先有 ../preview_summary.json 与 ../local_tcp_preview.npz）
PYTHONPATH="$PWD:$PWD/Phase8_Workspace_Analysis/scripts:$PYTHONPATH" \
  /usr/bin/python3 Phase9_Arm_Retargeting/scripts/posture_follow_preview.py \
  "$PWD/Phase9_Arm_Retargeting/assets/local_validation_01_gate"

# 终端 C：RViz 回放（独立域 88，直立视角）
export ROS_DOMAIN_ID=88
ros2 launch Phase9_Arm_Retargeting/scripts/position_preview.launch.py \
  variant:=local-validation start_delay:=9 \
  session_dir:="$PWD/Phase9_Arm_Retargeting/assets/local_validation_01_gate/posture_follow"
```

## 6. 文件

- `preview_summary.json` — 姿态模式指标（含 `"mapping": "posture_follow"`）
- `local_tcp_preview.npz` — 回放数据（`position_preview_rad` 为新姿态序列；`target_shoulder_m` 沿用旧位置目标以便对照，回放时按姿态模式隐藏蓝点）
- `similarity_vs_position.json` — 两种模式的相似度对比
- `rviz_posture_follow.mp4` / `rviz_posture_follow.png` / `rviz_posture_follow_circles.png` — RViz 回放与截图
