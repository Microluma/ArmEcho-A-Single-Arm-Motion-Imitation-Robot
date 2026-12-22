# Phase 9 实时低延迟模仿优化清单

> 建立日期：2026-12-22。目标：普通摄像头实时画面 → 尽可能低延迟的机械臂姿态模仿。
> 设计指标（`phase9_arm_retargeting_architecture.md` 第 5 节）：**≥ 20 Hz 输出、端到端 P95 延迟 ≤ 150 ms**，当前仍是待实测目标。
> 进度（2026-12-22）：RT-01 至 RT-07、RT-09 至 RT-11 的完成情况见文末进度记录；RT-08 等待相机选型。本机验证测试前先 `source /opt/ros/jazzy/setup.bash`（提供 `rclpy` 供流程基准计时用例，否则该用例跳过）；测试计数与公共库见 `software/docs/phase9_script_consolidation.md`。

## 现状与已测基线

- 全链路离线批处理：`extract_pose.py`（即使 `--camera-index` 也是 `VIDEO` 模式逐帧同步读）→ 整段 `pose_gate.track_signals` / `posture_follow_preview.solve` → MoveIt 逐状态审计 → `.npz` → `replay_position_preview.py` 按 40 Hz 定时器插值回放。**没有在线路径，没有端到端时间戳/延迟记录。**
- 姿态映射精度（`assets/local_validation_01_gate/report.md`）：J1–J4 上臂/前臂方向误差中位 1e-5°、肘屈曲相关 0.9998；J5 前臂滚转误差中位 0.98° / P95 6.35° / 最大 28.1°（快速翻转处 3 Hz 因果低通滞后）；S_arm 99.985%、S_full 99.48%。
- 原始前臂滚转观测抖动：帧间变化中位 1.5°、P95 9.5°、最大 43°。
- MediaPipe Pose Landmarker Lite（CPU）推理：P50 10.6 ms、P95 17.2 ms（README 记录，只含模型调用）。
- 离线姿态求解（含门限、标定、rollout、评估，`audit=False`）：2026-12-22 本机实测 1,229 帧 5.94 s，约 **4.84 ms/帧**。
- MoveIt 审计：`collision_filter.live_collisions` 对 33,892 个加密状态逐状态同步调用 `/check_state_validity`，只适合离线。
- 轨迹步长窗 400°/s 是离线预览值；URDF 的 `1 rad/s`（约 57°/s）是占位限速，实机速度/加速度未建模。

## 优先级与验收口径

P0 为实时低延迟主干，必须先做；P1 为动作质量与延迟优化；P2 为工程与可视化收尾。每项完成后在本文末尾“进度记录”追加一行，并提交对应的回归测试或可复现报告。所有数值均为模型/离线结果，不宣称实机性能。

## P0 · 实时主干

### RT-01 增量重定向引擎（状态化，可单帧推进）

- 现状：门限、标定、求解、滤波都写成整段数组批处理，无法在线调用。
- 内容：把 `pose_gate` 门限（躯干 0.30 s 缓存、腕部遮挡门限、恢复需连续两帧）、前 12 个有效帧的中立标定（方向中位与滚转圆中位）、J1–J4 方向拟合（先验 0.002、±400°/s 步长窗、几何限位减 3°）、J5 3 Hz 因果低通 + 步长窗，改成可逐帧推进的状态机；输入与输出沿用现有帧记录格式，不依赖 ROS。
- 验收：在 `assets/local_validation_01_gate` 上逐帧输出与离线 `posture_follow_preview.solve` 一致（关节角差 ≤ 1e-6° 或明确列出差异帧与原因）；状态序列（tracking / torso_low_confidence / wrist_overlap / calibrating / wrist_reacquiring）逐帧一致；新增单测进 `Phase9_Arm_Retargeting/tests`。

### RT-02 实时回放台架与延迟观测

- 现状：没有任何端到端延迟或帧龄数据；相似度指标不含时间滞后。
- 内容：按 `pose_frames.jsonl` 的原始时间戳实时节拍驱动 RT-01（可注入帧抖动、丢帧、乱序），每帧记录处理各段耗时、排队等待、帧龄、输出时刻；产出 `latency_summary.json`（P50/P95/最大值、有效输出 Hz、主动丢帧率）。同时给评估报告加时间滞后指标（时移最优滞后与零滞后误差对比），把延迟纳入相似度验收。
- 验收：无需相机即可对 `local_validation_01_gate` 生成延迟基线报告并归档；给出对照 20 Hz / 150 ms 目标的差距结论；延迟与滞后指标进入测试。

### RT-03 在线采集与 MediaPipe 推理线程

- 现状：`extract_pose.py` 摄像头路径用 `RunningMode.VIDEO` 同步逐帧读，推理慢于采集时延迟累积；没有“只留最新帧”的队列。
- 内容：采集线程独立读帧并带时间戳（相机缓冲=1、MJPG 等参数可配），只保留最新帧、过期帧丢弃；MediaPipe 用 `LIVE_STREAM`（回调）或异步线程调用；接入 RT-01 引擎；ROS 2 节点沿用现有话题发布虚拟 `JointState` / `MarkerArray`（或新命名空间明确隔离）；离线回放与在线摄像头走同一引擎。
- 验收：30 fps 源下稳态输出 ≥ 20 Hz（目标 ≥ 25 Hz），主动丢帧策略可观测；`LIVE_STREAM` 与离线 `VIDEO` 的映射结果差异有对比记录；断流/遮挡恢复行为与离线门限一致。

### RT-04 在线安全检查替换

- 现状：MoveIt `/check_state_validity` 每状态一次同步服务调用，只能离线跑 33,892 个状态。
- 内容：在线使用便宜的关节限位 + 步长窗检查 + Phase 8 工作空间体素/奇异指标做前置过滤；MoveIt 降为异步低频抽检或仅离线审计；保留审计结果可追溯。
- 验收：对同一批加密状态与 MoveIt 离线审计结论一致（0 碰撞；任何差异有白名单与原因）；单帧检查本机实测 < 1 ms；不引入 ROS 依赖的纯函数版本可单测。

## P1 · 动作质量与低延迟

### RT-05 J5 前臂滚转稳定化

- 现状：滚转来自 Pose 手部指尖点，原始抖动大；固定 3 Hz 低通把 P95 压到 6.35°，但快速翻转滞后最大 28.1°。
- 内容：评估对腕部 ROI 单独跑手部关键点模型（MediaPipe Hand Landmarker）或在 Pose 上取手部点的替代；用 One-Euro 等自适应滤波替代固定 3 Hz，调参看精度-滞后曲线；手部缺失/肘屈曲 < 20° 的保持逻辑沿用。
- 验收：同一会话上滚转误差中位/P95 与最大滞后不差于现基线且有改善项，S_full 不降低；新增单测；报告记录参数与对照。

### RT-06 机器人速度/加速度限建模与跟踪仿真

- 现状：400°/s 只是预览窗，URDF 1 rad/s 是占位；实机能否跟上、带来多少滞后未量化。
- 内容：按达妙电机数据表（`references/motor_datasheets/`）或明确假设设定各轴速度/加速度限，对现有姿态轨迹离线仿真限速后的跟踪误差与时间滞后；比较“直接限速”与“预测补偿”策略，给出是否需要补偿的结论。
- 验收：生成对比报告与数值表；结论写入文档；仿真代码可复现、可单测。

### RT-07 预测/延迟补偿实验

- 现状：无任何延迟补偿；视觉与滤波带来数十毫秒级相位滞后。
- 内容：基于 RT-02 实测的管线延迟与关节角速度，尝试短时外推/速度前馈（带阻尼、限幅），在实时回放台架上离线评估收益与抖动代价（含快速反向动作）。
- 验收：时移滞后与抖动指标双报告；给出是否默认启用的建议；保留关闭开关。

### RT-08 感知输入延迟-精度选型

- 现状：只验证过 Lite 模型 + 1280×720 视频；相机采集参数、模型档位、ROI 裁剪、GPU delegate 未系统对比。
- 内容：实测 lite/full/heavy、输入分辨率、ROI、采集参数（MJPG/缓冲/曝光）的延迟-精度矩阵；记录推荐配置与理由。
- 验收：选型报告；推荐配置写入在线入口默认值或文档。
- 状态（2026-12-22）：**等待相机分辨率/型号确定**。采集参数（MJPG/缓冲/曝光）与最终推荐默认值推迟到相机选定后；相机确定前仅可做不依赖硬件的离线模型档位/输入缩放敏感性作为选型输入，不写死默认值。

### RT-09 健壮性素材与最坏情况回归

- 现状：只验证过一段 41 s 单人录像（正面、光照正常、短时遮挡）。
- 内容：补充脱敏的最坏情况素材（暗光、侧身/转身、快速动作、长时间遮挡、换人/相机移动），做自动评估：延迟 P50/P95、跟踪连续性、S_full、恢复时间。
- 验收：素材与评估脚本入库（个人视频按 .gitignore 规则不入库，仅存关键点/结果）；形成回归基线。

## P2 · 工程与可视化

### RT-10 轻量可视化与渲染延迟解耦

- 现状：RViz 回放是 40 Hz 定时插值，RViz 自身渲染延迟未测；低延迟观测容易被渲染掩盖。
- 内容：测量 RViz 从发布到显示的延迟；评估轻量预览（网页/OpenGL）作为可选查看器；把渲染从延迟指标路径中分离。
- 验收：渲染延迟数据与方案结论；不影响现有 RViz 验证流程。

### RT-11 脚本收拢与文档同步

- 现状：Phase 9 有二十余个独立脚本，存在重复逻辑；README/架构文档部分状态过期。
- 内容：公共核心抽为库，离线分析脚本只做评估入口；更新 `Phase9_Arm_Retargeting/README.md`、`software/README.md`、架构文档中已过期的描述。
- 验收：旧命令保持可用或给出迁移表；两套 pytest 通过。

### RT-12 左臂镜像、正面翻转与 J5 零位标定（离线/在线一致）

- 现状：`feat/phase9-whip-left-mirror`（b230c86）把 `--mirror/--front-flip/--elbow-branch/--calibrate-j5-zero/--no-wrist-gate` 与 roll 小窗口规则只加在离线脚本，J5 零位用 mod 180 折叠导致 mirror 时 180° 手腕反向；ROG-14 复核不通过（P1 两项、P2 八项）。
- 内容：J5 零位改为有向轴 mod 360° 对齐（pinky→index 与 tool0 +x，弯平面法向为零位）；把全部选项、中性窗口规则与 `wrist_gate` 移植到 `PostureEngine` / `realtime_node`；J4 分支边界排除 0.1° 共线奇异并从 `limits.yaml` 推导直肘搜索区间；报告改报实际 `j5.reference_deg`、有效 J4 区间与低样本滚转警告；`validate_local_position --mapping position` 拒绝 posture-only 参数；补离线-在线一致性、front_flip 饱和与默认参数回归测试；更新两处 README 计数、EXP-0010 与 ADR-0003。
- 验收：`mirror/front_flip/elbow_branch/neutral_frames=1/wrist_gate=False` 等参数组合下离线 `solve()` 与在线引擎逐帧一致；P1/P2 逐条闭合；`software/tests` 与 Phase 9 测试全绿（仅保留已知素材跳过项）；方向与 J5 零位继续标注 derived/assumption。

## 进度记录

| 日期 | 条目 | 分支/提交 | 结果 |
|---|---|---|---|
| 2026-12-22 | RT-01 增量重定向引擎 | feat/phase9-realtime-engine · 2e9fb24 | 完成。`realtime_engine.py` 逐帧状态机（无 ROS）：`local_validation_01_gate` 1229 帧状态全部一致、首个 tracking 帧后关节角最大差 0°；本机 3.64 ms/帧；新增 3 项测试（归档逐帧对照、标定前不输出、增量门限与批量一致）。 |
| 2026-12-22 | RT-02 实时回放台架与延迟观测 | feat/phase9-realtime-bench | 完成。`realtime_bench.py` 按原始时间戳节拍回放 RT-01，支持抖动/丢帧注入，输出 `latency_summary.json` 与 `tracking_lag`；基线：29.99 Hz、帧龄中位 9.13 / P95 13.58 ms、归档一致；新增 4 项测试；归档基线见 `Phase9_Arm_Retargeting/data/realtime_bench/`。已发现并记录启动标定 1.33 s 的阻塞（留给 RT-03 最新帧队列处理）。 |
| 2026-12-22 | RT-03 在线采集与 MediaPipe 推理线程 | feat/phase9-online-stream | 完成。`vision_stream.py`（LIVE_STREAM + 采集线程 + 最新帧覆盖）、`latest_mailbox.py`、`realtime_node.py`（stdin/文件/spawn 三种输入，可选 `/phase9/realtime/*` JointState + MarkerArray 发布），`realtime_preview.launch.py` + `realtime_preview.rviz`。训练视频 300 帧验证：268 处理 / 32 队列丢弃（标定 1.34 s 期间），端到端帧龄中位 21.8 / P95 30.1 ms，推理 16.9 / 20.7 ms，引擎 4.2 / 8.4 ms；ROS 话题与摄像头路径均已实测；新增 5 项测试；归档见 `Phase9_Arm_Retargeting/data/realtime_online/`。 |
| 2026-12-22 | RT-04 在线安全检查替换 | feat/phase9-online-safety | 完成。`online_safety.SafetyChecker`（纯 Python/无 ROS：限位、±400°/s 步长窗、link4/5↔base_link 净空代理、5 维任务雅可比条件数、Phase 8 工作空间体素诊断）；资产 `data/safety/collision_proxy.npz` 由 `build_safety_assets.py` 从 URDF/碰撞网格生成并带 sha256 校验。验证：33,892 个加密状态 0 碰撞且与归档 MoveIt 一致，单帧 0.35 ms 中位 / 0.38 ms P95（节点内并发 0.80 / 1.08 ms）；Sobol 100k 520 碰撞全召回、20k 负样本误报 7；几何范围 262k 样本碰撞 1,686 全召回、20k 负样本误报 10。已接入 `realtime_node.py`（违规保持上一安全位，`--no-safety` 可关）；新增 5 项测试 + 归档审计 `data/safety/validation.json`。 |
| 2026-12-22 | RT-05 J5 前臂滚转稳定化 | feat/phase9-roll-filter | 完成。新增 `OneEuroRollFilter`（min_cutoff 1.5 Hz、beta 0.08、d_cutoff 1.0 Hz）并设为 `solve` / `PostureEngine` 默认，旧固定 3 Hz 低通保留为 `mode="lowpass"`。同一会话 883 滚转帧：误差中位/P95/最大 1.00/6.36/28.03° → 0.95/4.60/27.06°，时移滞后 25 → 20 ms，S_roll 0.97958 → 0.98300、S_full 0.99478 → 0.99564；代价是 J5 帧间步长 P95 4.61 → 5.30°、最大 14.80 → 17.60°（仍受 400°/s 约束，新轨迹安全层 1229 帧 0 违规、最小净空 105 mm）。新增 5 项滤波单测 + 引擎/批量一致性测试；评估脚本 `evaluate_roll_filter.py` 与归档 `data/wrist_filter/one_euro_summary.json`。 |
| 2026-12-22 | RT-06 速度/加速度限建模与跟踪仿真 | feat/phase9-rate-limits（初版 feat/phase9-joint-dynamics · c2bca79/f0b9ba8） | 完成。新增 `software/config/joint_dynamics.yaml` + `arm5dof.dynamics`（含来源字段与校验）：J1/J3 DM-J4340P-2EC（手册 V1.1 p6：36/56 rpm → 连续 216、硬限 336°/s，额定/峰值扭矩 14/40 N·m，加速度假设 1500°/s²）、J2/J4 DM-J4340-2EC（手册 V1.0 p8：36/52 rpm → 连续 216、硬限 312°/s，9/27 N·m，加速度假设 1500°/s²）、J5 DM-J4310-2EC（手册 V1.2 p4：120/200 rpm → 720/1200°/s，3.5/12.5 N·m，加速度 3000°/s²；三份仓库 PDF 仅外形图，实例→型号为 CAD 推断）。`simulate_joint_limits.py` 在 1,229 帧归档轨迹上对比直接限速 vs 前视 H 帧预测：直接限速 RMSE 3.59°、中位 0°、P95 7.48°、最大 35.69°（速度饱和 6 帧、加速度饱和 821 帧，峰值全在限内）；H1 3.60°/7.15°/31.40°，H≥2 过冲变差；加速度假设 0.5× 时 direct RMSE 14.24°（H1 16.16°），说明加速度为主导项且需实测。阈值判定（速度饱和 >5%、P95 >10° 或滞后 ≥33 ms）未触发，结论：暂不需要预测补偿，直接限速够用。归档 `data/joint_dynamics/{summary.json,summary_continuous.json,README.md}`，测试 9 项。 |
| 2026-12-22 | RT-07 预测/延迟补偿实验 | feat/phase9-latency-compensation | 完成。`PostureEngine` 新增 `predict_s`（默认 0.0 关闭）、`predict_damping`（0.5）、`predict_tau_s`（0.05）、`predict_max_lead_deg`（8°）：解算结果加 `lead = predict_s·damping·ṽ`（EMA 关节角速度），继续受位置限位与 400°/s 步长窗约束；`predict_s=0` 与旧输出一致。`realtime_node.py` 新增 `--predict-s/--predict-damping/--predict-tau/--predict-max-lead-deg` 与摘要 `compensation` 段。`evaluate_latency_compensation.py` 用模拟固定管线延迟（24/33.5/50 ms）评估：最佳保守档 0.025 s/damp 0.5 的延迟跟踪 RMSE 降约 5%（1.74→1.64°、2.35→2.24°），滞后读数 0→−5 ms；抖动 P95 5.17→5.46°、加速度 RMS +4%、411 个快速反向窗口峰值误差均值 1.91°/最大 4.61°；更激进档过冲、24 ms 档误差变差 5.7–73%。结论：收益仅约 5%，建议默认关闭，实机确认延迟后再按需启用 `--predict-s 0.025 --predict-damping 0.5`；安全层全候选 0 拦截。归档 `data/latency_compensation/{summary.json,README.md}`，新增 5 项单测。 |
| 2026-12-22 | RT-09 健壮性素材与最坏情况回归 | feat/phase9-robustness | 完成。`build_robustness_materials.py` 从训练视频派生 7 个 4.5 s/112 帧变体（正常、暗光 0.42×、侧身水平压缩 0.58、2× 快速、0.9–2.4 s 长遮挡、滑动裁剪相机移动、换片段），只归档脱敏关键点（`data/robustness/*/pose_frames.jsonl` + `meta.json`，共约 2.2 MB；视频不入库），每段含抽取推理耗时。`evaluate_robustness.py` 自动输出延迟 P50/P95、跟踪连续性、恢复时间、S_full：正常/换片段/相机移动/2× 快速标定后全程跟踪（90.2% 含 11 帧标定）S_full 0.985–0.996；长遮挡 58.0% 跟踪、4 次恢复最长 1.24 s、S_full 0.956；侧身压缩 69.6% 跟踪、首次标定 1.36 s、S_full 0.941；暗光 27.7% 跟踪且 roll 缺失。延迟中位 9.1–13.4 ms（推理 7.6–8.9 + 引擎 0.1–3.7 合成估计）。已归档基线 `data/robustness/{README.md,summary.json}`，新增 4 项回归测试。 |
| 2026-12-22 | RT-10 轻量可视化与渲染延迟解耦 | feat/phase9-render-latency | 完成。新增 `lightweight_preview.py`（Tkinter 关节柱状图，独立进程，支持 stdin JSON 或 `--ros` 订阅 `/phase9/realtime/joint_states`，只保留最新消息，输出 `--stats-json` 内部耗时）、`bench_render_latency.py` + `config/render_bench.rviz`（ffmpeg x11grab 60 fps 抓屏测发布→可见延迟）。本机 Xorg :1（4096×2560，GNOME/Mutter，RViz OpenGL 4.6）10 次切换：RViz Marker 立方体可见延迟中位/P95/最大 71.3/78.0/78.0 ms，抓屏间隔 16.7 ms；轻量 Tk 预览外部可见延迟 41.8/56.6/57.3 ms，内部接收→绘制 2.45/3.90 ms（绘制 0.62 ms），快约 29.4 ms（RViz 1.70×）。结论：RViz 多约 30 ms 可见延迟，低延迟观测用可选 Tk 预览、RViz 保留完整验证流程且其配置未改；节点延迟口径仍只含采集帧龄/队列/引擎+安全，渲染不进入指标路径。归档 `data/render_latency/{README.md,summary.json}`，新增 5 项单测。 |
| 2026-12-22 | RT-11 脚本收拢与文档同步 | feat/phase9-script-consolidation | 完成。新增 `scripts/phase9_lib/`（`archive.py`/`limits.py`/`metrics.py`/`safety.py`），收拢归档读写、图像尺寸解析、限位配置、角度/相似度/误差/时移滞后统计、J5 步长窗与 `SafetyChecker` 回放；`evaluate_*`、`simulate_joint_limits.py`、`validate_online_safety.py`、`compare_*`、`analyze_*` 等保留原 CLI 与输出文件名，作为薄评估入口；`scan_gate_sensitivity.py` 新增可选 `--roll-filter`（默认 `lowpass` 复现归档 3 Hz 基线）。抽样复跑归档对照：`evaluate_roll_filter --sweep`、`evaluate_latency_compensation`、`simulate_joint_limits` 与归档 JSON 一致，`validate_online_safety` 确定性字段一致。同步 `Phase9_Arm_Retargeting/README.md`、`software/README.md`、架构文档与本清单的测试计数、RT 状态与 `source /opt/ros/jazzy/setup.bash` 前置说明；`test_benchmark_pipeline.py` 归档对照显式使用 `roll_filter="lowpass"` 修复 main 上加载 rclpy 时的既有失败。新增 `tests/test_phase9_lib.py` 8 项，与 RT-06 更正及 RT-10 集成后 Phase 9 共 76 项。测试环境和跳过原因见下文链接。归档数据未改写，未引入新依赖。说明与迁移表见 `software/docs/phase9_script_consolidation.md`。 |
| 2026-12-22 | RT-12 左臂镜像/正面翻转/J5 零位与在线一致性（ROG-15 P1 整改） | fix/phase9-whip-left-mirror-p1 | 完成。J5 零位由 mod 180 改为有向轴 mod 360（归档 mirror=True 由 j5_ref 33.264°/有向误差 −180° 改为 −146.736°/0.000°；非镜像保持 27.110°，近 ±90° 连续无 180° 跳变）；`mirror/front_flip/elbow_branch/calibrate_j5_zero/neutral_frames/wrist_gate` 全部接入 `PostureEngine` 与 `realtime_node`（摘要新增 `retargeting` 段），共享 `roll_neutral_deg` 并输出低样本警告字段，离线/在线在 mirror+front_flip、neutral_frames=1、side=left+mirror+no_wrist_gate 上关节角最大差 0°、状态序列一致；J4 分支边界排除 0.1° 共线区，直肘搜索区间改由 limits.yaml J4 推导，报告新增 `effective_j4_limits_deg`、`j5.reference_deg` 改为实际参考值；`--mapping position` 拒绝 posture-only 参数；front_flip 饱和（S_arm 0.9063、J2 顶下限 −53.31°）写入限制与 EXP；测试并入集成分支后 Phase 9 共 89 项（本机 source ROS 且缺 local_validation_01 时 88 passed, 1 skipped）；更新两份 README、EXP-0010、ADR-0003。`test_posture_options.py` 增加模块级 rclpy 跳过保护以保持无 ROS CI 可用。 |
