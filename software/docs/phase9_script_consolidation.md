# Phase 9 脚本收拢与公共库（RT-11）

> 2026-12-22，原分支 `feat/phase9-script-consolidation`，集成基线为含 RT-10 的 main（`8ff1ecd`）。对应 backlog 的 RT-11：把 Phase 9 离线分析脚本里复制粘贴的逻辑收进 `phase9_lib`，脚本只保留评估入口和 CLI；同时同步已过期的 README、架构文档与测试计数。

## 1. 盘点：重构前的重复逻辑

| 重复逻辑 | 原位置 | 收拢后 |
|---|---|---|
| 读归档 `pose_frames.jsonl` 与时间戳 | `evaluate_roll_filter.py`、`evaluate_latency_compensation.py`、`simulate_joint_limits.py`、`realtime_bench.py`、`validate_online_safety.py` | `phase9_lib.archive.load_pose_frames` / `load_pose_times` |
| 读 `local_tcp_preview.npz` | `simulate_joint_limits.py`、`validate_online_safety.py`、`realtime_bench.py` | `phase9_lib.archive.load_preview_archive` |
| 会话读取与手部提示选择（`read_session` / `find_hints`） | `analyze_validation_session.py` | `phase9_lib.archive.read_session` / `find_hints`（旧模块保留同名导入别名） |
| 捕获图像尺寸（`original.avi` → `capture.json` / `preview_summary.json` 回退、缺尺寸报错） | `analyze_validation_session.image_scale`、`realtime_bench._resolve_image_scale`、`evaluate_latency_compensation._image_scale`、`scan_gate_sensitivity.capture_scale` | `phase9_lib.archive.resolve_image_scale` / `image_scale_with_info` / `archived_image_size` |
| 关节限位配置读取（`geometric` 配置源、`simulation` 边界减安全余量） | `posture_follow_preview.solve`、`validate_local_position.py`、`solve_position_preview.py`、`compare_continuous_preview.py`、`compare_recovery_preview.py`、`diagnose_position_preview.py`、`align_recorded_posture.py` | `phase9_lib.limits.geometric_limits_deg` / `joint_limits_rad` / `simulation_limits_rad` |
| 角度回绕、分量相似度、S_arm/S_full 汇总 | `posture_follow_preview.py`、`evaluate_roll_filter.py`（内联公式） | `phase9_lib.metrics.wrap_deg` / `component_similarity` / `similarity_summary`（`posture_follow_preview` 保留同名导出） |
| 时移滞后（正/负方向、均值/中位数、5 ms 网格） | `evaluate_roll_filter.time_shift_lag`、`evaluate_latency_compensation._signed_lag_ms`、`simulate_joint_limits._time_shift_lag_ms` | `phase9_lib.metrics.time_shift_lag_ms`（旧函数保留为薄封装） |
| 400°/s 步长窗（J5 离线模拟） | `evaluate_roll_filter.simulate_j5` | `phase9_lib.metrics.step_window_deg` |
| 毫秒统计（n/median/P95/max，可选 mean/min/p99） | `realtime_bench.summarize_ms`、`validate_online_safety.summarize_ms`、`benchmark_pipeline.summarize_ms` / `across_runs_ms` | `phase9_lib.metrics.summarize_ms` |
| 误差统计（RMSE/median/P95/max） | `evaluate_latency_compensation._error_stats` | `phase9_lib.metrics.error_stats_deg` |
| `SafetyChecker` 轨迹回放与计数 | `validate_online_safety.audit`、`evaluate_latency_compensation._safety` | `phase9_lib.safety.replay_safety` |

未收拢但已确认单一来源的部分：门限参数集中在 `pose_gate.py`（`CONFIDENCE`、`MAX_CACHE_S` 等），`scan_gate_sensitivity.DEFAULTS` 只是引用；逐帧核心在 `realtime_engine.py`（RT-01），在线安全在 `online_safety.py`（RT-04）；关节动力学限在 `arm5dof.dynamics`（RT-06）。`phase9_lib` 只依赖标准库与 `numpy`（以及既有 `arm5dof`、`human_arm`、`pose_gate`），不引入新依赖，也不改变 `arm5dof` 包的职责。

## 2. 公共模块清单

位于 `software/Phase9_Arm_Retargeting/scripts/phase9_lib/`：

- `archive.py`：归档会话/轨迹读取、图像尺寸解析；
- `limits.py`：`config/limits.yaml` 的两个限位配置档（geometric / simulation）；
- `metrics.py`：角度回绕、相似度、毫秒/误差统计、时移滞后、步长窗；
- `safety.py`：批量回放 `SafetyChecker`（限位、步长窗、碰撞、奇异、工作空间）。

保留的脚本入口仍是 `scripts/` 下的 38 个 Python 脚本（含 RT-10 新增的两个可视化工具）；离线评估脚本（`evaluate_*`、`simulate_joint_limits.py`、`validate_online_safety.py`、`compare_*`、`analyze_*` 等）保留原有 CLI、参数名与输出文件名，内部改为调用 `phase9_lib`。

## 3. 命令迁移表

| 旧命令 | 新命令 | 变化 |
|---|---|---|
| `/usr/bin/python3 Phase9_Arm_Retargeting/scripts/evaluate_roll_filter.py [session] [--out ...] [--sweep]` | 同左 | 无变化，含 `--sweep` |
| `/usr/bin/python3 Phase9_Arm_Retargeting/scripts/evaluate_latency_compensation.py [session] [--out ...] [--no-safety]` | 同左 | 无变化 |
| `/usr/bin/python3 Phase9_Arm_Retargeting/scripts/simulate_joint_limits.py [session] [--out ...] [--velocity-mode hard|continuous] [--no-sensitivity]` | 同左 | 无变化 |
| `/usr/bin/python3 Phase9_Arm_Retargeting/scripts/validate_online_safety.py [session] [--labels ...] [--negative-limit N] [--out ...]` | 同左 | 无变化 |
| `scan_gate_sensitivity.py <session> --out <dir>` | 同左，新增可选 `--roll-filter lowpass|one_euro` | 默认 `lowpass` 保持与归档 `preview_summary.json`（3 Hz 低通基线）对照；`one_euro` 为当前默认滤波 |
| `analyze_validation_session.py`、`validate_local_position.py`、`posture_follow_preview.py`、`compare_*.py`、`diagnose_position_preview.py`、`align_recorded_posture.py`、`realtime_bench.py`、`benchmark_pipeline.py` | 同左 | 无变化 |
| `lightweight_preview.py`、`bench_render_latency.py` | 同左 | RT-10 复现命令见 [渲染延迟归档](../Phase9_Arm_Retargeting/data/render_latency/README.md) |
| `/usr/bin/python3 -m pytest -q -rs Phase9_Arm_Retargeting/tests` | 先 `source /opt/ros/jazzy/setup.bash` 再执行 | ROS 提供的 `rclpy` 用于流程基准计时用例；不 source 时该用例自动 skip |

## 4. 兼容性与行为说明

- 逐帧归档一致性未改：`realtime_engine.PostureEngine` 与批量 `posture_follow_preview.solve` 的默认映射、门限、限位与 One-Euro 参数保持原样，`local_validation_01_gate` 1229 帧状态与关节角对照测试仍通过。
- 归档数据未改写：`data/` 与 `assets/` 下的归档 JSON/NPZ/视频均未修改。
- `test_benchmark_pipeline.test_solve_timing_reproduces_archived_metrics` 在归档对照时显式使用 `roll_filter="lowpass"`，因为归档 `preview_summary.json` 是 RT-05 之前的 3 Hz 低通基线；当前默认 One-Euro 由 `test_roll_filter.py` 与 `test_realtime_engine.py` 覆盖。RT-10 已在 main 修正归档测试的滤波模式，RT-11 增加断言以防该模式回归。
- `scan_gate_sensitivity.py` 新增 `--roll-filter`，默认 `lowpass` 复现归档基线。姿态解算的图像尺寸回调接收会话和手部提示两个参数。保持原有 ROS 与 `PYTHONPATH` 配置，已复跑旧命令和显式 `lowpass` 的基线，二者均匹配归档。显式 `one_euro` 的手臂形状相似度与归档一致，含滚转的完整相似度随滤波模式变化。

## 5. 验证结果

以下四条旧命令在集成分支复跑，均通过归档对照。输出写入临时目录。对照时忽略工作树绝对路径（`session`、`checker.proxy_path`、`dense_trajectory.source`）和随运行变化的 `dense_trajectory.check_timing_ms` 计时字段。

| 复跑命令 | 对照归档 |
|---|---|
| `evaluate_roll_filter.py --sweep` | `data/wrist_filter/one_euro_summary.json` |
| `evaluate_latency_compensation.py` | `data/latency_compensation/summary.json` |
| `simulate_joint_limits.py` | `data/joint_dynamics/summary.json` |
| `validate_online_safety.py` | `data/safety/validation.json` |

pytest（系统 Python；`Phase9_Arm_Retargeting/tests` 新增 `test_phase9_lib.py` 8 项，与 RT-06 更正及 RT-10 集成后 Phase 9 共 76 项）：

| 条件 | 核心 `tests/` | Phase 9 `tests/` | 合并结果 |
|---|---|---|---|
| 已 `source /opt/ros/jazzy/setup.bash` + 本地忽略素材齐全 | 33 passed | 76 passed | 109 passed |
| 已 source + 干净检出（无 `local_validation_01`） | 33 passed | 75 passed, 1 skipped | 108 passed, 1 skipped |
| 未 source + 本地素材齐全 | 27 passed, 1 skipped | 75 passed, 1 skipped | 102 passed, 2 skipped |
| 未 source + 干净检出 | 27 passed, 1 skipped | 74 passed, 2 skipped | 101 passed, 3 skipped |

skip 原因：`tests/test_urdf.py` 缺 `urdf_parser_py`、`test_benchmark_pipeline.py` 缺 `rclpy`、`test_pose_gate.py` 缺本机 `assets/local_validation_01` 忽略素材，均与重构前基线一致。
