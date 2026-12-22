# 本机录像默认复跑：姿态模仿 J1–J5（2026-12-21 起默认路径）

自 2026-12-21 起，`validate_local_position.py` 的默认映射为姿态模仿（`--mapping posture`）：J1–J4 跟随人体上臂 / 前臂方向，J5 跟随人体前臂滚转（旋前 / 旋后）。本目录是默认路径的产物；两项对照归档：

- `position_follow/` — 旧默认：TCP 位置跟随（0.30 倍腕位移），现在用 `--mapping position` 复现；
- `posture_follow/` — 姿态模仿 4 关节原型（J5 固定 11.62°），J5 接入前的记录。

输入是 `assets/local_validation_01/original.avi`（41 s，1,229 帧，1280×720，标称 30 fps；静止 0–5 / 左右 5–11 / 上下 11–17 / 前后 17–24 / 连续绕臂 24–33 / 短时遮挡 33–41 s）。`original.avi` 与 `capture.json` 是指向原会话的符号链接。

> 公开仓库说明：个人录像原视频及 `original.avi` 符号链接未随仓库分发；`pose_frames.jsonl`、`capture.json`、`preview_summary.json` 与 `local_tcp_preview.npz` 均已包含，可直接用于 MoveIt 状态校验与 RViz 回放。离线默认姿态复算（`validate_local_position.py` / `posture_follow_preview.py`）只需 `capture.json` 中的时间戳、分段与 `image_size`（本归档 `[1280, 720]`）：有原视频时优先读取视频帧尺寸，缺视频时回退到该字段；若视频与 `image_size` 都缺失且关键点含手部提示，程序会报错而不是静默关闭二维遮挡门限。

## 1. 关键点提取（加入右手提示）

```bash
cd software/Phase9_Arm_Retargeting
.venv/bin/python scripts/extract_pose.py \
  --video assets/local_validation_01_gate/original.avi \
  --capture-manifest assets/local_validation_01_gate/capture.json \
  --include-image-xy --include-hand-hints \
  --model assets/pose_landmarker_lite.task \
  --output assets/local_validation_01_gate/pose_frames.jsonl
```

- 1,229 帧，每帧 14 个关键点：8 个躯干 / 手臂点 + 左右手 index / pinky / thumb（17–22）+ `image_xy`。
- 与只含左手提示的上一版逐帧对比：共有部位 `xyz_m` / `visibility` 最大绝对差 **0.0**，时间戳一致；`analyze_validation_session.py` 重跑后 `wrist_xyz.csv` 与复提前逐字节相同（`cmp` 通过），状态计数不变：tracking 1124、torso_low_confidence 37、wrist_overlap 33、calibrating 31、wrist_reacquiring 4。

## 2. 默认映射：J1–J4 方向 + J5 前臂滚转

- **J1–J4**：人体肩→肘、肘→腕单位向量（躯干系 `right/forward/up`）经 display 旋转到 base 系作为目标；解
  `min ‖u_r(q)−u_h‖² + ‖f_r(q)−f_h‖² + 0.002·‖q−q_prev‖²`，解析雅可比，`least_squares`（trf），步长窗 ±400°/s。
- **J5**：`human_arm.measure_forearm_roll` 量测手部滚转 —— 取 `right_index − right_pinky` 在垂直前臂平面内的投影，零位取肘弯平面法向 `u×f`，角度绕前臂方向（右手定则）。仅当肘屈曲 ≥ 20°、手部投影长度 ≥ 前臂长的 4%、各点置信度 ≥ 0.60 时有效。
  - 中立值取首个有效跟踪帧前 12 帧的圆中位：`−93.08°`；每帧目标为 `wrap(φ − φ0)`。
  - 3 Hz 因果一阶低通（丢帧保持），步长窗同 400°/s；`J5 = 0° + s5·Δφ_filtered`，`s5 = +1`（由 FK 数值求导 `dφ_r/dq5 = +1` 得到，不写死）。
  - 883 个跟踪帧更新 J5；手部关键点缺失 / 肘过直的帧保持上一值；`--hold-j5` 可关闭该通道（J5 固定 0°）。
- **起始姿态**：`q0 = [−14.25, −33.83, −107.67, 6.73, 0.00]°`；方向残差 3.4e-9，限位最小余量 19.5°。
- **关节限位**：几何预扫边界减 3°：J1 ±177°、J2 −53.31…159.00°、J3 ±177°、J4 −130.44…73.81°、J5 ±177°。来源为 `software/docs/geometry_limit_prescan.md` 的预扫边界减去 3° 裕量，**硬编码**在 `scripts/posture_follow_preview.py` 的 `GEOMETRIC_LIMITS_DEG`，属于模型派生假设而非实测机械限位（待 B2 收敛为唯一配置源）。
- **校验**：与位置模式相同的 `densify`（≤10 ms、≤0.1°）+ MoveIt `/check_state_validity`（`profile:=simulation`，隔离域 89）。

## 3. 轨迹与碰撞校验

- 1,229 帧全部回放；1,124 有效跟踪帧；求解失败帧 0。
- 加密检查 **33,892** 个状态，**0** 碰撞；步长窗生效：手臂 8 帧、J5 4 帧（达到配置的步长窗上限 400°/s）；最大单轴帧差 15.2°。
- 关节范围：J1 −96.09…1.39°、J2 −36.47…28.42°、J3 −151.06…−12.73°、J4 1.80…60.43°、J5 −29.85…37.52°。
- 前臂滚转：人体增量 −39.3…+43.8°，机器人增量 −29.9…+37.5°；误差中位 0.98° / P95 6.35° / 最大 28.1°（后者为单帧 43° 跳变处的滤波滞后）。

## 4. 相似度（同一 1,124 有效帧；滚转 883 帧）

定义：每帧 `S_c = clip(1 − |误差|/90°, 0, 1)` 取平均；`S_arm = mean(S_upper, S_forearm, S_elbow)`；`S_full = mean(S_upper, S_forearm, S_elbow, S_roll)`。80% 目标按 `S_full` 判定。

| 指标 | 位置跟随 `position_follow/` | 姿态 4 关节 `posture_follow/` | 默认（J1–J5） |
|---|---:|---:|---:|
| 上臂方向误差 中位 / P95 | 22.1° / 38.6° | 1e-5° / 4.6e-5° | 1e-5° / 4.6e-5° |
| 前臂方向误差 中位 / P95 | 41.2° / 65.1° | 7.8e-6° / 4.0e-5° | 7.8e-6° / 4.0e-5° |
| 肘屈曲平均差 / 相关 | 20.24° / 0.032 | 0.016° / 0.9998 | 0.016° / 0.9998 |
| 前臂滚转误差 中位 / P95 | 9.44° / 31.82° | 7.57° / 21.82° | **0.98° / 6.35°** |
| J5 范围 | 3.33…49.49° | 11.62°（固定） | −29.85…37.52° |
| S_upper / S_forearm / S_elbow | 0.751 / 0.551 / 0.775 | 0.99975 / 0.99998 / 0.99982 | 0.99975 / 0.99998 / 0.99982 |
| S_roll | 0.869 | 0.901 | **0.980** |
| **S_arm** | 69.2% | 99.985% | 99.985% |
| **S_full（4 项）** | 73.6% | 97.5% | **99.48%** |
| 碰撞 / 加密状态 | 0 / 12,941 | 0 / 31,242 | 0 / 33,892 |

数据：`similarity_vs_position.json`；各模式逐项汇总在对应目录的 `preview_summary.json`。

## 5. RViz 回放

```bash
# 独立域 88，直立视角
source /opt/ros/jazzy/setup.bash && source ros2_ws/install/setup.bash
export ROS_DOMAIN_ID=88 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
ros2 launch Phase9_Arm_Retargeting/scripts/position_preview.launch.py \
  variant:=local-validation start_delay:=9 \
  session_dir:="$PWD/Phase9_Arm_Retargeting/assets/local_validation_01_gate"
```

`rviz_local_validation.mp4`（806×690，498 帧，12 fps，41.5 s；2026-12-21 补上 J5 读数后重录）。回放只发虚拟关节状态与标记，不驱动实物。画面：标题 `Local recording | TCP + arm shape`，图例 `Green Actual TCP | posture follow (J1-J5)`，字幕 `时间 | posture follow J1-J5 | J5 ±xx.x deg`（实时插值角度），起始提示 `Preview start J1-J5: (-14.25, -33.83, -107.67, 6.73, 0) deg`。

为看清腕部滚转另录了近景（同一回放、同一时钟）：

```bash
ros2 launch Phase9_Arm_Retargeting/scripts/position_preview.launch.py \
  variant:=local-validation session_dir:="$PWD/Phase9_Arm_Retargeting/assets/local_validation_01_gate" \
  rviz_config:="$PWD/Phase9_Arm_Retargeting/config/position_preview_closeup.rviz"
```

- `rviz_forearm_roll_closeup.mp4` — 近景（Distance 1.42，焦距 1.10），标题 / 图例 / J5 字幕 / 起始提示均保留，手臂占屏更大；`rviz_forearm_roll_closeup.png` 为 t=15.53 s（J5 +35.4°）。
- `rviz_forearm_roll_compare.mp4` — 12–21 s 并排对照（左默认视角，右近景，1,612×690，9 s）。

![默认回放 t=11.98 s](rviz_local_validation.png)

![默认视角 t=15.49 s，J5=+36.8°](rviz_forearm_roll.png)

![近景 t=15.53 s，J5=+35.4°](rviz_forearm_roll_closeup.png)

## 6. 复现

```bash
# 1) 关键点（带双手提示）
.venv/bin/python scripts/extract_pose.py --video <take>/original.avi --capture-manifest <take>/capture.json \
  --include-image-xy --include-hand-hints --model assets/pose_landmarker_lite.task --output <take>/pose_frames.jsonl
# 2)（可选，诊断）门限分析 → wrist_xyz.csv / 图 / 骨点对比视频
/usr/bin/python3 scripts/analyze_validation_session.py <take>
# 3) 终端 A：MoveIt 仿真（域 89）
ros2 launch arm5dof_moveit_config collision_audit.launch.py profile:=simulation use_rviz:=false
#    终端 B：默认路径（姿态模仿 J1–J5）+ MoveIt 校验
PYTHONPATH="$PWD:$PWD/Phase8_Workspace_Analysis/scripts:$PYTHONPATH" \
  /usr/bin/python3 Phase9_Arm_Retargeting/scripts/validate_local_position.py "$PWD/<take>"
# 4) 回放（域 88，见第 5 节）
```

- 旧位置模式：`validate_local_position.py <take> --mapping position`（依赖第 2 步的 `wrist_xyz.csv`）。
- 关掉 J5 滚转：`--hold-j5`；单独运行引擎：`posture_follow_preview.py <take> [--out DIR]`。
- 默认姿态模式不读 `wrist_xyz.csv`（内部直接跑 `pose_gate.track_signals`），但需要 `capture.json` 的时间戳与分段。2D 腕点遮挡门限还需要画面尺寸：优先读取 `original.avi` 的帧宽高；原视频不在仓库时回退到 `capture.json` 的 `image_size`（本归档为 `[1280, 720]`），`preview_summary.json` 若记录该字段也会被复用。两者都缺失且关键点含手部提示时会直接报错，不再静默关闭遮挡门限。

## 7. 产物清单

- 根目录：`pose_frames.jsonl`、`diagnostic_summary.json`、`wrist_xyz.csv`、`wrist_xyz.png`、`video_bone_comparison.mp4`（输入与诊断）
- 根目录默认结果：`preview_summary.json`、`local_tcp_preview.npz`、`rviz_local_validation.mp4`、`rviz_local_validation.png`、`rviz_forearm_roll.png`、`rviz_forearm_roll_closeup.mp4`、`rviz_forearm_roll_closeup.png`、`rviz_forearm_roll_compare.mp4`、`similarity_vs_position.json`
- `position_follow/`：旧位置跟随的 `preview_summary.json`、`local_tcp_preview.npz`、`report.md`、回放视频与截图
- `posture_follow/`：4 关节原型的同套文件（`report.md` 为当时的记录）

## 8. 限制

- 全部为**虚拟模型**结果：限位取几何预扫值减 3°，真实机械限位、线束与实机速度未验证；400°/s 只用于离线预览。
- 前臂滚转来自 MediaPipe Pose 的手部指尖点，逐帧抖动明显（原始帧间变化中位 1.5°、P95 9.5°、最大 43°）；3 Hz 低通后误差中位 0.98°，但快速翻转处会滞后（最大 28°）。
- 滚转为**相对量**：机器人起始 J5 = 0°，跟随的是人体相对中立的变化量，不保证拳形手与人体手掌的绝对朝向一致（拳的安装朝向未知）。
- 肘屈曲 < 20° 或手部点缺失时 J5 保持上一值（本录像肘屈曲 30–89°，未触发）。
- 单段 41 s 录像；单目骨架的深度 / 遮挡误差与位置模式相同。
