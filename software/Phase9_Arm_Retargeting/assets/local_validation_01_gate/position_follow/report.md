# 本机录像完整复跑（2026-12-21，门限默认路径 · 位置跟随基线）

> 历史归档：本文记录的是**位置跟随**（0.30 倍腕位移 → TCP）作为默认映射时的完整复跑，对应现在的 `--mapping position`（当前 `validate_local_position.py <take> --mapping position` 会写回会话根目录，复现时请把产物另存）。2026-12-21 起默认路径改为姿态模仿 J1–J5，见 `../report.md`；`position_follow/` 中的 `preview_summary.json` / `local_tcp_preview.npz` 即该基线。

输入是 `assets/local_validation_01/original.avi`（41 s，1,229 帧，标称 30 fps，1280×720），分段为静止 0–5 / 左右 5–11 / 上下 11–17 / 前后 17–24 / 连续绕臂 24–33 / 短时遮挡 33–41 s。本目录是这次完整复跑的产物（视频、关键点为指向原会话的符号链接），原会话目录 `assets/local_validation_01/` 未改动。

本次从**原始视频**重新提取关键点，再依次经过默认门限分析、MoveIt 2 校验和 RViz 回放，没有复用已有关键点或已有关节轨迹。

## 1. 关键点提取

```bash
cd software/Phase9_Arm_Retargeting
.venv/bin/python scripts/extract_pose.py \
  --video assets/local_validation_01_gate/original.avi \
  --capture-manifest assets/local_validation_01_gate/capture.json \
  --include-image-xy --include-hand-hints \
  --model assets/pose_landmarker_lite.task \
  --output assets/local_validation_01_gate/pose_frames.jsonl
```

- 1229 帧，11 个关键点（含左手 index / pinky / thumb 与 `image_xy`），时间戳取自 `capture.json`。
- 与归档的 `hip_recovery/pose_hints.jsonl` 对照：11 个关键点 `xyz_m` 最大绝对差 **0.0**（逐位一致）。

## 2. 默认门限分析

```bash
/usr/bin/python3 scripts/analyze_validation_session.py assets/local_validation_01_gate
```

- 门限：`gate.enabled=true`，`hints="session_frames"`（单次提取已带手部提示，无需 `hip_recovery/` 子目录），`torso_cache_frames=204`。
- 状态计数：tracking **1124**、torso_low_confidence **37**、wrist_overlap **33**、calibrating **31**、wrist_reacquiring **4**。
- 产物：`wrist_xyz.csv`（含 `torso_source` / `wrist_gate` 两列）、`diagnostic_summary.json`、`wrist_xyz.png`、`video_bone_comparison.mp4`。

## 3. MoveIt 2 状态校验（headless 仿真配置）

```bash
# 终端 A
source /opt/ros/jazzy/setup.bash && source ros2_ws/install/setup.bash
export ROS_DOMAIN_ID=89 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
ros2 launch arm5dof_moveit_config collision_audit.launch.py profile:=simulation use_rviz:=false

# 终端 B（同一域）
PYTHONPATH="$PWD:$PWD/Phase8_Workspace_Analysis/scripts:$PYTHONPATH" \
  /usr/bin/python3 Phase9_Arm_Retargeting/scripts/validate_local_position.py \
  "$PWD/Phase9_Arm_Retargeting/assets/local_validation_01_gate"
```

`preview_summary.json`：1,229 帧回放，1,124 有效帧；加密检查 **12,941** 个状态、**0** 碰撞；无求解保持帧；TCP 误差 P50 **0.011 mm** / P95 **15.335 mm** / 最大 **33.036 mm**；分段 P95：静止 0.005 / 左右 13.87 / 上下 13.34 / 前后 6.96 / 绕臂 24.37 / 遮挡 14.77 mm；最大单轴帧差 2.25°（原始采集间隔，30 Hz 重采样为 1.67°），峰值速率 50.0°/s。

与 `assets/local_validation_01/hip_recovery/preview_summary.json` 逐字段相等（仅新增 `torso_cache_frames: 204`）；`wrist_xyz.csv` 与 `hip_recovery/wrist_xyz.csv` 逐行一致。

## 4. RViz 回放

```bash
# 终端 C（独立域 88）
source /opt/ros/jazzy/setup.bash && source ros2_ws/install/setup.bash
export ROS_DOMAIN_ID=88 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
ros2 launch Phase9_Arm_Retargeting/scripts/position_preview.launch.py \
  variant:=local-validation start_delay:=9 \
  session_dir:="$PWD/Phase9_Arm_Retargeting/assets/local_validation_01_gate"
```

回放只向 `/phase9/position_preview/virtual_joint_states` 发布虚拟关节状态、向 `/phase9/position_preview/markers` 发布目标/实际 TCP 标记，不驱动实物。RViz 渲染面板（806×690）录得 `rviz_local_validation.mp4`（41.6 s，12 fps，H.264）。画面核对：

| 回放时间 | 画面文字 | 对应状态 |
|---|---|---|
| 11.98 s | `error 12.8 mm` | tracking（上下段） |
| 27.00 s | `error 0.0 mm` | tracking，`torso_source=torso_cached`（躯干缓存生效） |
| 30.48 s | `low confidence - holding pose` | `torso_low_confidence`（缓存到期，保持） |
| 40.48 s | `wrist overlap - holding pose` | `wrist_overlap`（腕点二维遮挡门限，保持） |

![RViz 回放截图](rviz_local_validation.png)

## 5. 产物清单

- `pose_frames.jsonl`（本次重新提取）
- `diagnostic_summary.json`、`wrist_xyz.csv`、`wrist_xyz.png`、`video_bone_comparison.mp4`
- `preview_summary.json`、`local_tcp_preview.npz`
- `rviz_local_validation.mp4`、`rviz_local_validation.png`（11.98 s）、`rviz_wrist_overlap_hold.png`（40.48 s）

`original.avi`、`capture.json` 为指向 `assets/local_validation_01/` 的符号链接，未复制视频本体。
