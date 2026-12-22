# Phase 9.1 人体手臂感知与虚拟位移预览

使用 MediaPipe Pose Landmarker 从普通 RGB 文件提取双肩、双髋、肩肘腕。根据四个躯干点建立右、前、上的正交坐标系，计算左右手臂相对肩部的腕点位置、前臂轴和肘屈曲角。窗口的绿色点显示腕部相对中立姿势的三维位移。它使用独立的 `phase9_preview` 参考系，供人体运动学调试。ROS 发布内容为人体关键点、诊断和 RViz 标记。

## 默认跟随路径（2026-12-21 起）

默认路径已合并此前验证有效的两项门限，实现集中在 `scripts/pose_gate.py`，由 `analyze_validation_session.py`、`validate_local_position.py` 和 `solve_position_preview.py` 共用：

- **躯干短时缓存**：髋点低于 0.60 而双肩仍有效时，最多沿用 0.30 s 内最后一次有效躯干坐标系；肩轴相对缓存转动超过 15° 或缓存到期即暂停。
- **腕点独立判定**：右腕置信度 + 由对侧腕与指端（index / pinky / thumb）二维凸包构成的遮挡测试，容差为肩宽的 12%；恢复需连续两帧干净。缺少 `image_xy` 或手部关键点时该项自动退回纯置信度判定（等同原路径）。

参数与 `assets/local_validation_01/hip_recovery/` 的对照实验一致。用归档录像复核（位置模式）：`analyze_validation_session.py` → `validate_local_position.py --mapping position` 与 `hip_recovery/` 结果逐项相同（1,124 有效帧、TCP 误差 P95 15.34 mm、12,941 个加密状态 0 碰撞、204 帧使用躯干缓存）。无门限的原版基线仍在会话根目录；复现旧输出时给 `analyze_validation_session.py` 加 `--legacy`。

2026-12-21 已按本流程用本机录像从原始视频完整复跑一次（提取 → 分析 → MoveIt 校验 → RViz 回放录制）：当时的位置跟随产物归档在 `assets/local_validation_01_gate/position_follow/`；同一会话按默认映射（姿态模仿 J1–J5）重跑的产物在 `assets/local_validation_01_gate/` 根目录，说明见其中的 `report.md`，回放视频 `rviz_local_validation.mp4`。

回归测试（共 89 项：门限/尺寸对照 6、前臂滚转/滤波 9、One-Euro 滤波 5、限位配置源 2、门限敏感度 2、流程基准 3、在线安全 5、实时引擎 4、实时节点 5、节拍回放 4、关节动力学 9、延迟补偿 5、健壮性回归 4、渲染延迟 5、RT-11 公共库 8、左臂镜像/正面翻转/J5 零位 5、姿态映射选项端到端 8；本机 source ROS 且本地素材齐全时 89 passed，缺被忽略的 `assets/local_validation_01` 时 88 passed, 1 skipped，未 source ROS（无 rclpy）时 79 passed, 3 skipped）：

```bash
cd software
source /opt/ros/jazzy/setup.bash   # 提供 rclpy（流程基准计时用例）；不 source 时该用例跳过
/usr/bin/python3 -m pytest -q -rs Phase9_Arm_Retargeting/tests
```

## 离线评估脚本与公共库（RT-11）

重复的归档读取、关节限位配置、角度/时移滞后指标、步长窗与安全回放已收进 `scripts/phase9_lib/`（`archive.py`、`limits.py`、`metrics.py`、`safety.py`），离线分析脚本只保留 CLI 与评估入口，原命令、参数与输出文件格式不变；仅 `scan_gate_sensitivity.py` 新增可选 `--roll-filter`（默认 `lowpass` 复现归档 3 Hz 基线，`one_euro` 为当前默认）。公共模块清单、命令迁移表与复跑归档对照记录见 [Phase 9 脚本收拢说明](../docs/phase9_script_consolidation.md)。

## 默认映射：姿态模仿 J1–J5（2026-12-21 起）

`validate_local_position.py <session>` 默认使用姿态模仿（`--mapping posture`；旧的位置跟随改为 `--mapping position`）：

- **J1–J4**：把机器人上臂（肩→J3）/ 前臂（J3→J5）单位方向拟合到人体肩→肘、肘→腕方向（躯干系 `right/forward/up` → display 轴），残差加 `0.002·‖q−q_prev‖²` 先验；步长窗 400°/s；起始姿态由标定窗口内有效帧的中立方向拟合（默认 `neutral_frames=12`，可由 `--neutral-frames` 覆盖；本机录像 `q0=[-14.25,-33.83,-107.67,6.73,0]°`，残差 3.4e-9）。窗口有效样本少于 3 时滚转中立仍按窗口计算，但报告写入 `roll_neutral_low_sample` 与 `roll_neutral_warning`（单帧噪声风险见下）。
- **J5**：`human_arm.measure_forearm_roll` 用右手 `index−pinky`（pinky→index）在垂直前臂平面内的投影、以肘弯平面法向 `u×f` 为零位测有向滚转；标定窗口圆形中位定中立（默认 12 帧，本机 −93.08°）；**2026-12-22 起默认用 One-Euro 自适应滤波**（`min_cutoff 1.5 Hz`、`beta 0.08`、`d_cutoff 1.0 Hz`，`--roll-filter lowpass` 可切回旧的固定 3 Hz 低通）+ 400°/s 步长窗；`s5` 由 FK 数值求导得到（+1）。手部点缺失、肘屈曲 <20° 或 `--hold-j5` 时 J5 保持。按当前默认的对比数据见下文“J5 前臂滚转 One-Euro 滤波（RT-05）”；`assets/local_validation_01_gate/` 的归档报告是旧 3 Hz 低通版本。
- **J5 零位标定（`--calibrate-j5-zero`）**：把 J5 参考角对齐到人体中立手轴与机器人 `tool0 +x` 的有向对齐（mod 360°；两者都是 pinky→index / tool0 +x 有向向量，不能再折叠到 ±90°，否则镜像时会出现 180° 手腕反向）。标定值写入 `j5.reference_deg` / `calibration.j5_reference_deg`（`derive`/`assumption`：按运动学模型计算，非实机标定），并记录 `j5_reference_source`。镜像时人体滚转增量同时取反。
- **限位**：从 `software/config/limits.yaml` 的 `geometric` 配置读取（CAD 几何预扫边界减 3° 工程余量）：J1 ±177°、J2 −53.31…159°、J3 ±177°、J4 −130.44…73.81°、J5 ±177°（`simulation` 配置下 72.6% 的帧会被卡住；这些数值均为未实机标定的派生/假设值）。`--elbow-branch negative|positive` 把 J4 限制在直肘位（`elbow_straight_q4_deg≈−28.214°`）一侧，并在边界排除 0.1° 的共线奇异区；`joint_limits_deg` 与 `effective_j4_limits_deg` 报告裁剪后的有效限位，`joint_limits_profile_deg` 保留原始 profile。
- **校验**：`densify`（≤10 ms、≤0.1°）+ MoveIt `/check_state_validity`。

## 左臂镜像、正面翻转与在线一致性（RT-12）

方向约定：**机器人正面 = 当前运动方向的反方向**。`--mirror` 对躯干系 `(right, forward, up)` 的 right 轴取反，`--front-flip` 对 right 与 forward 轴同时取反；两者都先作用于躯干系、再做 display 逆变换，任意组合都不翻转 up 轴，且可交换。仅 `--mirror` 是 det=−1 反射（右臂→左臂互换），`--front-flip` 是绕垂直轴的 +180° 偏航，与方向约定一致。代码不阻止 `--side left --mirror` 这类双重镜像组合（取决于人体手臂侧与机械臂安装侧，需使用者确认）。

`--side/--mirror/--front-flip/--elbow-branch/--neutral-frames/--calibrate-j5-zero/--no-wrist-gate` 同时存在于离线 `validate_local_position.py` / `posture_follow_preview.py` 与在线 `realtime_engine.PostureEngine` / `realtime_node.py`；在线摘要 JSON 增加 `retargeting` 段。`test_posture_options.py` 在 `mirror+front_flip+elbow_branch=negative+calibrate_j5_zero`、`neutral-frames=1`、`side=left+mirror+no-wrist-gate` 三组参数上验证离线 `solve()` 与 `PostureEngine` 逐帧关节角一致（最大差 0°，状态序列完全一致）。离线与在线只在标定窗口没有有效滚转样本时不同：离线会看整段录像，在线只能用已见帧。`validate_local_position.py --mapping position` 遇到上述 posture-only 参数会直接报错退出（不再静默忽略）。

已知局限与实测（`assets/local_validation_01_gate`，`audit=False`，1,229 帧）：

- **front_flip 限位饱和**：正面翻转在现有几何限位下大部分目标不可达，`S_arm 0.9063 / S_full 0.9254`（基线 0.9999 / 0.9956），J2 全程顶在下限 −53.31°、J4 顶到上限 73.81°，0 求解失败。这是几何限制下的已知饱和结果，不是可用的动作能力；需要更宽限位或实机标定后再评估。
- **小标定窗口风险**：`--neutral-frames 1` 时单帧噪声直接进入方向与滚转中立（归档滚转中立由 −93.077° 变为 −85.531°，J5 参考变为 −154.299°，方向残差 3.4e-9→4.07e-4，限位余量 19.48°→1.48°）；报告会给出 `roll_neutral_low_sample=true` 与警告字段，建议仅在做受控实验时使用。
- **肘直位近奇异敏感性**：`--elbow-branch` 用 0.1° epsilon 排除了共线奇异的数值发散，但 `robot_hand_roll` 在距直肘 0.1° 附近仍约有 6° 的滚转敏感（探针：距直肘 0.1°/1°/5° 时 roll 分别约 −126.40°/−120.65°/−120.13°），属于已知残余风险；不要在该边界上做标定。
- **J5 零位**：`--calibrate-j5-zero` 在镜像会话上给出有向对齐参考（复核探针/全段 mirror+front_flip+negative 口径为 −146.736°，非镜像 27.110°；具体值随标定 q0 略变），仍属模型派生/假设值，需实机标定确认。

完整记录见知识库 `EXP-0010-left-mirror-front-flip-j5.md` 与 `ADR-0003-phase9-direction-mirror-j5-zero.md`（方向约定、镜像、J5 零位决策）。

本机录像（`assets/local_validation_01_gate/`，1,124 有效帧 / 883 滚转帧）结果：上臂 / 前臂方向误差中位 1e-5°，肘屈曲相关 0.9998（平均差 0.016°），前臂滚转误差中位 0.98° / P95 6.35°；相似度（每帧 `clip(1−|误差|/90°,0,1)` 平均；`S_arm` 三项、`S_full` 四项）**S_arm 99.985%、S_full 99.48%**（位置跟随 69.2% / 73.6%，4 关节原型 99.985% / 97.5%）；33,892 个加密状态 0 碰撞；J5 范围 −29.85…37.52°。RViz 回放标题 / 图例 / 字幕切换为 `posture follow (J1-J5)`（`preview_summary.json` 的 `"mapping":"posture_follow"`、`j5.mode="forearm_roll"`）。

完整记录：`assets/local_validation_01_gate/report.md`（默认 J1–J5）、`.../posture_follow/report.md`（4 关节原型）、`.../position_follow/report.md`（位置跟随基线）；对照数据 `assets/local_validation_01_gate/similarity_vs_position.json`。

回放字幕实时显示 J5 角度（`… | posture follow J1-J5 | J5 ±xx.x deg`）；`position_preview.launch.py` 新增 `rviz_config:=` 参数，可传入 `config/position_preview_closeup.rviz` 录近景（`rviz_forearm_roll_closeup.mp4`；12–21 s 并排对照 `rviz_forearm_roll_compare.mp4`）。

## 已验证

| 输入 | 验证结果 |
|---|---|
| MediaPipe 官方测试图片 | Pose Landmarker Lite 检出肩、髋、肘、腕，并生成一个带置信度的 JSONL 帧 |
| 6.87 s 公开上肢动作视频 | 207 帧。右臂 11 帧用于初始标定，167 帧显示虚拟点，29 帧由于低置信度隐藏虚拟点 |
| 三方向合成动作 | 150 帧。独立校验右、前、上三个 120 mm 位移，包含整体转身和平移；跟踪帧误差小于 10⁻¹² m，30 个遮挡帧均隐藏位移 |
| ROS 2 录制与 RViz 回放 | 三个话题共 621 条消息。逐帧核对原始关键点、诊断状态和 Marker 在遮挡时的删除行为 |

视频推理运行在 CPU 上，Pose Landmarker 调用耗时的 P50 与 P95 分别约为 10.6 ms 和 17.2 ms。这组数据是模型推理耗时。实机摄像头采集、ROS 传输以及 RViz 刷新组成的端到端延迟还待实测。单目三维点用于相对位移诊断，合成数据上的检查只验证坐标计算。中立参考默认取首批连续的高置信度帧，录制自有样本时先保持手臂静止。当前置信度门限为 0.6。

[RViz 截图](visualization/rviz_human_arm.png) · [RViz 回放视频](visualization/rviz_human_arm.mp4) · [验证结果](data/verification_summary.json) · [Phase 9 架构](../docs/phase9_arm_retargeting_architecture.md)

## 回放已录制的数据

在 `software` 目录，两个终端使用同一独立的 ROS 域。

```bash
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=86 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
rviz2 -d Phase9_Arm_Retargeting/config/human_arm_preview.rviz
```

第二个终端加载相同环境与 ROS 域后回放或核对已保存的 bag。

```bash
ros2 bag play Phase9_Arm_Retargeting/data/upper_limb_preview_bag --loop
/usr/bin/python3 Phase9_Arm_Retargeting/scripts/verify_preview.py
```

## 处理自己的录制素材

MediaPipe 在独立的 Python 环境中运行。ROS 部分沿用 Ubuntu 上的系统 Python。两者通过有版本号的 JSONL 数据衔接。

```bash
phase9=Phase9_Arm_Retargeting
/usr/bin/python3 -m venv "$phase9/.venv"
"$phase9/.venv/bin/pip" install -r "$phase9/requirements-vision.txt"
mkdir -p "$phase9/assets"
curl --fail --location \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task \
  -o "$phase9/assets/pose_landmarker_lite.task"
"$phase9/.venv/bin/python" "$phase9/scripts/extract_pose.py" \
  --model "$phase9/assets/pose_landmarker_lite.task" \
  --include-image-xy --include-hand-hints \
  --video /path/to/recording.mp4 --output /tmp/arm_landmarks.jsonl
```

提取器也支持 `--image` 和显式的 `--camera-index` 输入。带输出路径时保留已存在的文件，写入请指定新的文件名。摄像头输入目前借由顺序推理采集关键点；ROS 预览以录制文件为输入。

已加载 ROS 2 且设置独立域时，打开上面的 RViz 配置。在另一个终端运行发布器。需要留存时，先启动 rosbag2 录制三个话题，再启动发布器。

```bash
ros2 bag record -s mcap -o /tmp/phase9_capture \
  --topics /phase9/human_pose /phase9/diagnostics /phase9/markers
```

```bash
/usr/bin/python3 Phase9_Arm_Retargeting/scripts/preview_recording.py /tmp/arm_landmarks.jsonl \
  --side right --neutral-frames 12 --confidence 0.60
```

## 素材来源

- 视频为 FitnessScape 的公开片段，采用 CC BY 3.0。这里保留提取后的关键点和 RViz 渲染，未把源视频加入工程。 [Wikimedia Commons 素材页](https://commons.wikimedia.org/wiki/File:Shoulder_press_-_exercise_demonstration_video.webm) · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)
- 静态图片为 MediaPipe Pose Landmarker 基准测试用图。 [MediaPipe 基准代码](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/python/benchmark/vision/pose_landmarker/pose_landmarker_benchmark.py)

## Phase 9.2 录像位置跟随

已将右腕位移接入现有五轴数字模型，完成只跟随 TCP 位置的离线检查，并在 RViz 同屏显示目标和实际 TCP。[结果、视频和复测命令](position_preview_report.md)

## Phase 9.3 误差诊断

对既有录像跟随轨迹做静态摆位、同一步长和遮挡恢复对照。[诊断报告与逐帧曲线](position_diagnostics_report.md)

## Phase 9.4 遮挡恢复对照

比较直接恢复与 100、200、300 ms 目标过渡，统一使用原始 TCP 目标评估误差。[对照报告、曲线与 RViz 回放](recovery_preview_report.md)

## 连续大幅度动作

用无掉帧的两圈合成腕点比较相同大幅度目标在 6 s 与 12 s 下的跟随性能。[对照报告和 RViz 回放](continuous_preview_report.md)

## 真人连续绕臂

用同一真人录像关键点分别完成原速、半速及受控腕点遮挡对照。[报告与 RViz 回放](real_arm_circle_report.md)

## 真人绕臂腕点滤波

对同一批腕点做 3 Hz 因果低通，分原速、半速以及受控遮挡恢复对照原始目标跳变、延迟、跟随误差与自碰撞。[滤波报告与 RViz 并排回放](wrist_filter_report.md)

## 轻量可视化与渲染延迟解耦（RT-10）

`lightweight_preview.py` 是独立的 Tkinter 预览进程（480×320，五个关节角柱状图 + 数值），默认从 stdin 读 JSON 行，也可 `--ros` 订阅 `/phase9/realtime/joint_states`；只保留最新消息不排队，`--stats-json` 输出收到→绘制耗时。`bench_render_latency.py`（配 `config/render_bench.rviz`）用 ffmpeg x11grab 60 fps 抓屏，在同一桌面分别测 RViz 与轻量预览的发布→可见延迟：10 次切换下 RViz 中位/P95 为 71.3/78.0 ms，轻量 Tk 预览外部可见 41.8/56.6 ms（内部接收→绘制 2.45/3.90 ms），RViz 多出约 30 ms（1.70×）；抓屏间隔 16.7 ms，读数偏保守上限。结论：现有 RViz 流程与配置未动，保留做完整三维验证；低延迟观测可选 Tk 预览；`realtime_node.py` 的延迟口径不含任何渲染，渲染在独立进程与独立基准里测量。完整说明见 [data/render_latency/README.md](data/render_latency/README.md)。

## 健壮性素材与最坏情况回归（RT-09）

`build_robustness_materials.py` 从训练视频派生 7 个 4.5 s/112 帧变体并只归档脱敏关键点（`data/robustness/*/pose_frames.jsonl` + `meta.json`，原视频及派生视频不入库）：正常、暗光 0.42×、侧身水平压缩 0.58、2× 快速、0.9–2.4 s 中央长遮挡、滑动裁剪相机移动、换片段。`evaluate_robustness.py` 回放默认引擎并输出延迟 P50/P95、跟踪连续性、恢复时间与 S_full：正常/换片段/相机移动/2× 快速标定后全程跟踪（tracking 90.2%，含 11 帧标定）S_full 0.985–0.996；长遮挡 58.0% 跟踪、4 次恢复最长 1.24 s、S_full 0.956；侧身压缩 69.6% 跟踪、首次标定 1.36 s、S_full 0.941；暗光 27.7% 跟踪且 roll 缺失。完整基线表、回归门槛与合成素材的局限见 [data/robustness/README.md](data/robustness/README.md)。

## 预测/延迟补偿实验（RT-07，默认关闭）

`PostureEngine` 新增 `predict_s`（默认 0.0 = 关闭）、`predict_damping`（0.5）、`predict_tau_s`（0.05 s）、`predict_max_lead_deg`（8°）：在解算结果上加 `lead = predict_s · damping · ṽ`，其中 ṽ 为关节角速度的指数滑动平均；前馈后仍受位置限位与 400°/s 步长窗约束，`predict_s=0` 时与旧输出逐位一致。`realtime_node.py` 新增 `--predict-s/--predict-damping/--predict-tau/--predict-max-lead-deg`，摘要 JSON 记录 `compensation` 段。`evaluate_latency_compensation.py` 在 1,124 个 tracking 帧上以模拟固定管线延迟（24/33.5/50 ms）评估：最佳保守档 `predict_s=0.025, damping=0.5` 的延迟跟踪 RMSE 降约 5%（24 ms：1.74→1.64°；33.5 ms：2.35→2.24°），时移滞后读数 0→−5 ms；代价是步长抖动 P95 5.17→5.46°、加速度 RMS +4%、411 个快速反向窗口峰值误差均值 1.91°/最大 4.61°。更激进档（≥0.05 s 或 damping=1.0）在反转处过冲，24 ms 档误差反而变差 5.7–73%。结论：收益只有约 5%，建议保持默认关闭；实机确认端到端延迟稳定后再按需加 `--predict-s 0.025 --predict-damping 0.5`（偏保守可用 0.015/0.5）。所有候选经 `SafetyChecker` 0 拦截、最小净空 103–105 mm。完整表与复现见 [data/latency_compensation/README.md](data/latency_compensation/README.md)。

## 关节速度/加速度限与跟踪仿真（RT-06）

`software/config/joint_dynamics.yaml` 由 `arm5dof.dynamics` 读取：J1/J3 为 DM-J4340P-2EC（手册 V1.1 p6：空载 56 rpm → 硬限 336°/s，额定 36 rpm → 连续 216°/s，加速度假设 1500°/s²）、J2/J4 为 DM-J4340-2EC（手册 V1.0 p8：空载 52 rpm → 硬限 312°/s，连续 216°/s，加速度假设 1500°/s²），J5 为 DM-J4310-2EC（手册 V1.2 p4：空载 200 rpm → 1200°/s，连续 720°/s，加速度假设 3000°/s²）。随仓库的三份 PDF 只有外形尺寸图；性能值来自厂家公开说明书（URL 与页码写入 YAML 的 `source_ref`/`source_url` 并被单测校验），电机实例→型号映射由 CAD 导入文件名/高度推断（`mapping_source: cad_inferred`），均待铭牌与实机核对。`simulate_joint_limits.py` 用这些限值对 1,229 帧归档姿态轨迹离线仿真：直接限速 RMSE 3.59°、P95 7.48°、最大 35.69°、误差中位 0°、速度饱和 6 帧/加速度饱和 821 帧，峰值严格在限内；1 帧前视 P95/最大略低（3.60°/7.15°/31.40°）但 RMSE 不降，≥2 帧过冲变差；加速度假设减半到 750/1500°/s² 时直接限速 RMSE 升到 14.24°（H1 16.16°），说明加速度而非速度是主导项且必须实测。结论：未触发阈值（速度饱和 >5%、P95 >10° 或滞后 ≥33 ms），现阶段直接限速够用，不做预测补偿。完整表与复现见 [data/joint_dynamics/README.md](data/joint_dynamics/README.md)。

## J5 前臂滚转 One-Euro 滤波（RT-05）

2026-12-22 起 `posture_follow_preview.solve` 与 `realtime_engine.PostureEngine` 默认使用 `OneEuroRollFilter`（`min_cutoff_hz=1.5`、`beta=0.08`、`d_cutoff_hz=1.0`），旧的固定 3 Hz 一阶低通保留为 `--roll-filter lowpass`。同一 41 s 本机会话的 883 个滚转帧对比（`evaluate_roll_filter.py` 生成 `data/wrist_filter/one_euro_summary.json`，J5 均经过 400°/s 步长窗，指标口径与归档报告一致）：

| 指标 | 3 Hz 低通（旧） | One-Euro（默认） |
|---|---:|---:|
| 滚转误差中位 / P95 / 最大 | 1.00° / 6.36° / 28.03° | **0.95° / 4.60° / 27.06°** |
| J5 帧间步长抖动 中位 / P95 / 最大 | 0.38° / 4.61° / 14.80° | 0.32° / 5.30° / 17.60° |
| 时移滞后（5 ms 网格） | 25 ms | **20 ms** |
| S_roll → S_full | 0.97958 → 0.99478 | **0.98300 → 0.99564** |
| J5 范围 | −29.85…37.52° | −33.19…42.56° |

误差中位/P95、最大误差、时移滞后和 S_full 均改善，中位抖动略降；代价是快速翻转段的 P95/最大帧间步长升高（仍受 400°/s 步长窗约束；新 J5 轨迹经 `online_safety.SafetyChecker` 1229 帧检查 0 违规、最小净空 105 mm）。方向拟合 J1–J4 与归档逐帧一致。`evaluate_roll_filter.py --sweep` 可复现 min_cutoff/beta 的 9 组参数对照。

## 本机摄像头六组动作验证

录制器按静止、左右、上下、前后、连续绕臂、短时遮挡提示采集，并保存视频无音频版和实际采集时间戳。使用独立的虚拟预览节点对经过 MoveIt 检查的关节序列做 RViz 回放。

```bash
phase9=Phase9_Arm_Retargeting
take="$phase9/assets/local_validation_02"
/usr/bin/python3 "$phase9/scripts/capture_validation_session.py" --output "$take"
"$phase9/.venv/bin/python" "$phase9/scripts/extract_pose.py" \
  --video "$take/original.avi" --capture-manifest "$take/capture.json" --include-image-xy --include-hand-hints \
  --model "$phase9/assets/pose_landmarker_lite.task" --output "$take/pose_frames.jsonl"
/usr/bin/python3 "$phase9/scripts/analyze_validation_session.py" "$take"
```

在隔离的 MoveIt 仿真环境中做离线验证，并在另一 ROS 域回放归档结果。`validate_local_position.py` 自 2026-12-21 起默认姿态模仿（J1–J5）；位置跟随需加 `--mapping position`（依赖上一步的 `wrist_xyz.csv`）。使用 [Phase 9.2 的仿真启动说明](position_preview_report.md#复测)。

```bash
PYTHONPATH="$PWD:$PWD/Phase8_Workspace_Analysis/scripts:$PYTHONPATH" \
  /usr/bin/python3 "$phase9/scripts/validate_local_position.py" "$take"
export ROS_DOMAIN_ID=88 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
ros2 launch "$PWD/$phase9/scripts/position_preview.launch.py" \
  variant:=local-validation session_dir:="$PWD/$take"
```

### 短时髋点掉线与腕点遮挡对照

以下为合并前的 A/B 对照记录（2026-12-21 起该门限已是默认路径，见上文“默认跟随路径”）。`compare_local_pose_gate.py` 与默认路径共用 `pose_gate.py` 的同一实现；本节的 `hip_recovery/` 目录保留为对照证据。同一录像的对照工具位于 `scripts/compare_local_pose_gate.py`。先在素材目录中创建 `hip_recovery` 子目录，用原视频与采集清单重新提取关键点，启用 `--include-image-xy --include-hand-hints` 并输出到 `hip_recovery/pose_hints.jsonl`。原关键点和原回放继续放在会话根目录。

```bash
/usr/bin/python3 "$phase9/scripts/compare_local_pose_gate.py" "$take"
PYTHONPATH="$PWD:$PWD/Phase8_Workspace_Analysis/scripts:$PYTHONPATH" \
  /usr/bin/python3 "$phase9/scripts/validate_local_position.py" "$take/hip_recovery"
```

人工标注的遮挡核心帧用于 `local_validation_01` 这段原录像。复测其他录像时，需要在原画面中重新确认遮挡帧范围后另行评估。RViz 回放以新版 `hip_recovery` 路径作为 `session_dir`。

### 人体中立姿态对齐

录制回放可在 TCP 位置目标上加入上臂和前臂方向偏好。离线比较固定起步姿态、中立方向优先和平衡设置，并分别检查位置误差、方向误差和自碰撞。使用 `scripts/align_recorded_posture.py`，输入是已完成髋点缓存对照的本机会话。回放时指定生成的 `posture_balanced` 或 `posture_alignment` 目录。

## 在线实时链路（RT-03）

`scripts/vision_stream.py`（Phase 9 `.venv`，依赖 `mediapipe` + `opencv`）负责采集与 MediaPipe LIVE_STREAM 推理；`scripts/latest_mailbox.py` 是只保留最新帧的单槽队列；`scripts/realtime_node.py`（系统 Python，可选 ROS 2）把姿态帧送入 `realtime_engine.PostureEngine`，在 `/phase9/realtime/*` 发布 `JointState` 与状态 `MarkerArray`，并输出在线摘要 JSON。采集线程覆盖旧帧而不是排队，推理或标定变慢时延迟不累积。

```bash
# 无 ROS：直接把视频喂进在线链路，输出摘要 JSON
/usr/bin/python3 Phase9_Arm_Retargeting/scripts/realtime_node.py --no-ros \
  --spawn-video <clip.mp4> --vision-max-frames 300

# 摄像头 + RViz（隔离域）
export ROS_DOMAIN_ID=88 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
ros2 launch Phase9_Arm_Retargeting/scripts/realtime_preview.launch.py camera_index:=0
```

也可以分进程运行：`vision_stream.py --video <clip> | realtime_node.py --no-ros`，或用 `realtime_node.py --poses <pose_frames.jsonl> --pace 1.0` 回放归档关键点。`--spawn-*` 默认使用 `Phase9_Arm_Retargeting/.venv/bin/python`，可用 `--vision-python` 覆盖。本机实测（训练视频 300 帧 / 25 fps）：推理中位 16.9 ms / P95 23.3 ms，端到端帧龄中位 24.0 ms / P95 33.5 ms，引擎单帧 4.6 / 9.2 ms；启动标定单帧 1.43 s，期间最新帧队列丢弃 34 帧过期帧，队列等待保持 < 32 ms。完整数据见 `data/realtime_online/README.md` 与 `summary_training_video.json`。

`realtime_node.py` 默认对每个已标定帧执行 `online_safety.SafetyChecker`（RT-04）：关节限位、±400°/s 步长窗、link4/link5 对 base_link 的净空（默认 4 mm 裕量）、5 维任务雅可比条件数，以及 Phase 8 工作空间体素诊断；违规时保持上一安全位姿并计数，MoveIt `/check_state_validity` 只保留在离线审计。同一 300 帧运行中 255 次检查 0 拦截、最小净空 102 mm；离线审计对 33,892 个加密状态与归档 MoveIt 的 0 碰撞一致，单帧检查 0.35 ms 中位 / 0.38 ms P95，Sobol 100k 碰撞样本 100% 召回（详见 `data/safety/README.md`）。
