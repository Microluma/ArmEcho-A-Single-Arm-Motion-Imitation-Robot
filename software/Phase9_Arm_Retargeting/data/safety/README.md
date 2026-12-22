# 在线安全层资产与审计（RT-04）

`collision_proxy.npz` 与 `summary.json` 由 `scripts/build_safety_assets.py` 从 URDF 与 `meshes/collision/*.STL` 生成，固定随机种子；`summary.json` 记录 URDF / 三个碰撞网格 / proxy 自身的 sha256，`online_safety.SafetyChecker` 启动时校验，URDF 或资产变动会直接报错要求重新生成。

原理：用 MoveIt 批处理工具在几何限位范围采样 262,144 个 Sobol 姿态（1,686 个自碰撞），加上 Phase 8 的 100k 样本（520 个自碰撞），所有自碰撞的接触对只有 `base_link/link5`（1,389 次）和 `base_link/link4`（840 次），其余 8 个非相邻连杆对从未碰撞。因此在线自碰撞检查只做这两对：base_link 碰撞网格转为 3 mm 距离栅格（uint8 mm，250 表示远于约 250 mm），link4/link5 碰撞网格各抽稀为 5 mm 表面点集（3,316 / 2,628 点），运行时经 URDF 关节链变换到 base 坐标系后查表，净空低于裕量（默认 4 mm）即判为需避让。

`SafetyChecker.check(q, q_prev, dt)` 同时给出：关节限位（几何 profile）、步长窗（默认 ±400°/s）、自碰撞布尔值与最小净空、5 维任务雅可比最小奇异值/条件数/数值秩/近奇异标记（与 Phase 8 `task_jacobian_metrics.npz` 一致）、以及 TCP 是否落在 Phase 8 无碰撞工作空间体素内（仅诊断）。`ok` 只由限位、步长、自碰撞决定；近奇异与工作空间无支撑只记录不拦截（零位本身条件数约 117，按 Phase 8 定义属于近奇异但合法）。

离线审计结果（`validate_online_safety.py`，归档在 `validation.json`）：

- `local_validation_01_gate` 加密轨迹 33,892 个状态（与 MoveIt 审计同一批）：自碰撞 0、限位违规 0、步长违规 0，与归档 MoveIt 的 0 碰撞一致；最小净空 105 mm，最小条件数 44.0；近奇异标记 18,636 帧、工作空间体素无支撑 367 帧（均为诊断项）。单状态检查耗时中位 0.35 ms、P95 0.38 ms、最大 0.92 ms（要求 < 1 ms）。
- Phase 8 Sobol 100k（520 个 MoveIt 碰撞标签）：全部召回（520/520），20,000 个随机负样本中保守误报 7 个（FPR 0.035%），精确率 98.7%。
- 几何范围 262,144 样本（1,686 个 MoveIt 碰撞标签，外部审计集）：全部召回，20,000 个负样本误报 10 个（FPR 0.05%），精确率 99.4%。误报均为净空小于 4 mm 裕量的近接触合法姿态，属保守裕量。

在线集成：`realtime_node.py` 默认对每个已标定帧执行安全层；`ok` 为假时保持上一安全位姿（不发布新位姿）并计数，摘要 JSON 的 `safety` 字段记录检查次数、拦截帧数、分类违规数、最小净空/条件数、近奇异与工作空间无支撑帧数、检查耗时。`--no-safety` 可关闭，`--clearance-margin-mm` 可覆盖裕量。MoveIt `/check_state_validity` 不再出现在实时路径中，保留为离线审计参考。

```bash
cd software
/usr/bin/python3 Phase9_Arm_Retargeting/scripts/build_safety_assets.py
/usr/bin/python3 Phase9_Arm_Retargeting/scripts/validate_online_safety.py
```
