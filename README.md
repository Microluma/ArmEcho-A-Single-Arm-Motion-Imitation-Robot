# ArmEcho · 五轴单臂动作模仿机器人

**面向击剑陪练自制的五自由度机械臂**：从 SolidWorks CAD 到 POE 运动学、URDF、ROS 2 Jazzy / MoveIt 2 离线规划，再到普通摄像头视频驱动的关节级姿态模仿。

[![tests](https://github.com/Microluma/ArmEcho-A-Single-Arm-Motion-Imitation-Robot/actions/workflows/ci.yml/badge.svg)](https://github.com/Microluma/ArmEcho-A-Single-Arm-Motion-Imitation-Robot/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> 当前阶段：**模型与软件链路已打通，实物尚未制造**。本仓库的所有数值均为模型/仿真结果（限位、方向符号与编码器零位待实机标定）。

## 这是什么

ArmEcho 是一台自制的五轴旋转关节机械臂（5 台达妙盘式电机，规划用于击剑陪练）。工程从 SolidWorks 最终装配体出发，提取五条关节轴线并建立 POE（指数积）运动学，再逐层得到：

1. **运动学**：`robot_geometry.yaml` 唯一数据源 → `Slist` / `M` → POE 正运动学与空间雅可比 → 带边界的虎口 TCP 逆解；
2. **机器人描述**：URDF（`base_link → link1…link5 → tool0 → tcp`）+ 六个 CAD 导出网格 + 六个简化碰撞网格；
3. **ROS 2 / MoveIt 2**：RViz 可视化、自碰撞诊断（`audit`）、离线规划（`simulation`，轨迹执行关闭）、离线提示手势与 TCP 逆解规划；
4. **Phase 8**：10 万样本工作空间、奇异位形、可操作度、抓取候选区域、抓取路径与零位转场仿真；
5. **Phase 9**：摄像头 / 录像中的人体手臂（MediaPipe Pose）→ 五轴**姿态模仿**（J1–J4 跟踪上臂/前臂方向，J5 跟踪前臂滚转）→ MoveIt 状态校验 → RViz 回放。

## 结果一览

| 环节 | 已验证的结果（模型内） |
|---|---|
| 几何 / POE | `Slist` 与 `M` 由 `robot_geometry.yaml` 程序重算（与 V1.0 档案差 ≤ 5e-7）；URDF 与 POE 在 20 组随机关节角下一致（1e-9） |
| 网格 | 视觉 STL 约 180 万三角面；简化碰撞网格 23,994 面（1.33%）；腕部修正网格绕 J5 旋转 −3.233685°，开口中心到 TCP 残差 0.0045 mm |
| RViz | 全零位 + J1–J5 各 +25° 六个姿态验证；每轴只有输出刚体及下游随动，TCP 与 POE 一致 |
| 碰撞 | 高细节网格 / 简化网格 / MoveIt 的 26 个姿态均只报五对相邻关节接口；`audit` 下零位会被判碰撞，`simulation` 只放行这五对 |
| MoveIt 离线规划 | OMPL RRTConnect 规划 `home → reach_demo`、`bent_demo → reach_demo` 成功；`column_collision` 按设计失败 |
| TCP 逆解 | 三组 FK 目标最终位置误差 0.058–0.101 mm、工具轴误差 0.007–0.014°；不可达目标返回无解 |
| 工作空间（Phase 8） | 100,000 样本：99,480 无自碰撞 / 520 碰撞；46,749 个无自碰撞近奇异样本；抓取候选体素 21（垂直向下）/ 86（水平 +Y） |
| 姿态模仿（Phase 9） | 本机 41 s 录像 1,229 帧 / 1,124 有效帧：**S_arm 99.985%、S_full 99.48%**；前臂滚转误差中位 0.98°、P95 6.35°；33,892 个加密状态 **0 碰撞** |
| 回归测试 | 核心 33 项（`software/tests`，缺 `urdf_parser_py` 时 27 passed + 1 skipped）+ Phase 9 68 项（`Phase9_Arm_Retargeting/tests`，本机 source ROS 且本地素材齐全 68 passed；干净检出 67 passed + 1 skipped） |

![RViz 六姿态验证](software/docs/images/rviz_cad_joint_validation.png)

![MoveIt 2 离线规划预览](software/docs/images/rviz_moveit_offline_planning.png)

![Phase 9 视频驱动姿态模仿的 RViz 回放](software/Phase9_Arm_Retargeting/assets/local_validation_01_gate/rviz_local_validation.png)

## 仓库结构

```text
.
├─ README.md / LICENSE / CONTRIBUTING.md
├─ software/                          Python 运动学 + ROS 2 + MoveIt 2 + Phase 8/9
│  ├─ robot_geometry.yaml             V1.0 原始运动学数据（唯一数据源）
│  ├─ arm5dof/                        POE、SE(3)、IK、URDF 生成、CLI
│  ├─ tests/                          33 个核心回归测试
│  ├─ tools/                          generate_urdf.py / generate_collision_meshes.py
│  ├─ config/link_partition.yaml      CAD 组件 → Link 划分（30 个顶层实例）
│  ├─ docs/                           说明、核对记录、限位预扫、截图
│  ├─ ros2_ws/src/arm5dof_description/     URDF、launch、RViz 配置
│  ├─ ros2_ws/src/arm5dof_moveit_config/   SRDF、仿真限位、ACM、诊断与规划脚本
│  ├─ Phase8_Workspace_Analysis/      工作空间 / 奇异性 / 抓取路径仿真与报告
│  └─ Phase9_Arm_Retargeting/         视频 → J1–J5 姿态模仿、MoveIt 校验、RViz 回放
├─ meshes/                            六个视觉网格（米制、肩部零位系）、派生腕部网格、碰撞网格
├─ records/                           总记录 v1.5 / v1.4（docx）、文件迁移清单、原工程目录说明
├─ references/                        达妙电机外形 PDF、CAD 分析报告（2026-12-16）
└─ hardware/print_stl/                3D 打印用大臂 STL（较早导出件）
```

未随本仓库分发：SolidWorks 原生 CAD（`01_CAD/`）、整理前归档（`04_归档/`）、个人录像原视频及骨骼对比视频、`.venv` 与 ROS 构建产物（见 `.gitignore`）。文中出现的 `01_CAD/`、`03_参考资料/` 等路径属于本机工程记录；本仓库内对应内容位于 `references/` 与 `records/`。

## 快速开始

**Python 侧**（Python ≥ 3.10）

```bash
cd software
python3 -m pip install -e ".[test]"
python3 -m pytest -q -rs                       # 33 passed（缺 urdf_parser_py 时 27 passed, 1 skipped）
python3 -m arm5dof inspect                     # 打印 Slist / M / 各轴到原点距离
python3 -m arm5dof fk --deg 10 -20 30 -40 50   # 任意关节角正运动学
```

**ROS 2 Jazzy + MoveIt 2**（Ubuntu 24.04）

```bash
source /opt/ros/jazzy/setup.bash
cd software/ros2_ws
colcon build --symlink-install --packages-up-to arm5dof_moveit_config
source install/setup.bash

ros2 launch arm5dof_description display.launch.py                 # RViz + 关节滑块
ros2 launch arm5dof_moveit_config collision_audit.launch.py       # 自碰撞诊断（audit）
ros2 launch arm5dof_moveit_config collision_audit.launch.py profile:=simulation use_rviz:=true
ros2 run arm5dof_moveit_config plan_simulation --cue left         # 离线提示规划预览
```

**Phase 9 回放**（使用仓库内的验证归档；不含原始录像）

```bash
cd software
source /opt/ros/jazzy/setup.bash && source ros2_ws/install/setup.bash
export ROS_DOMAIN_ID=88 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
ros2 launch Phase9_Arm_Retargeting/scripts/position_preview.launch.py \
  variant:=local-validation start_delay:=9 \
  session_dir:="$PWD/Phase9_Arm_Retargeting/assets/local_validation_01_gate"
```

Phase 9 的完整流程（MediaPipe 提取 → 门限分析 → MoveIt 校验 → RViz 回放）见
[`software/Phase9_Arm_Retargeting/README.md`](software/Phase9_Arm_Retargeting/README.md)。

## 文档与记录

| 内容 | 位置 |
|---|---|
| 软件工程说明（命令、坐标约定、已知限制） | [`software/README.md`](software/README.md) |
| 工程数据与进度总记录 v1.5 | [`records/五轴机械臂_工程数据与进度总记录_v1.5.docx`](records/五轴机械臂_工程数据与进度总记录_v1.5.docx) |
| Phase 8 总报告（工作空间 / 奇异 / 抓取路径） | [`software/Phase8_Workspace_Analysis/report/Phase8_Analysis_Report.md`](software/Phase8_Workspace_Analysis/report/Phase8_Analysis_Report.md) |
| Phase 9 架构与结果 | [`software/Phase9_Arm_Retargeting/README.md`](software/Phase9_Arm_Retargeting/README.md) |
| 五轴机械限位数字预扫 | [`software/docs/geometry_limit_prescan.md`](software/docs/geometry_limit_prescan.md) |
| 本机录像默认复跑记录 | [`software/Phase9_Arm_Retargeting/assets/local_validation_01_gate/report.md`](software/Phase9_Arm_Retargeting/assets/local_validation_01_gate/report.md) |
| CAD 侧分析报告 | [`references/cad_analysis/机械臂自制_分析报告.md`](references/cad_analysis/机械臂自制_分析报告.md) |
| 整理前工程目录说明（CAD 元数据与依赖核对） | [`records/工程目录说明_2026-12-16.md`](records/工程目录说明_2026-12-16.md) |
| 贡献与 Git 工作流 | [`CONTRIBUTING.md`](CONTRIBUTING.md) |

## 当前限制

- **未实机**：`joint_direction_sign` 全为 +1，方向、零位偏移、减速比、机械限位、速度与力矩均待实测；URDF 的 `±π`、`10 N·m`、`1 rad/s` 是占位值，无惯性参数。
- 相邻关节接口在所有测试姿态都存在几何相交（五对），是真实配合还是网格细节待实物核对。
- 虎口 `tcp` 姿态沿用腕部 `tool0`，尚未结合拳头几何标定。
- 无 Gazebo 物理场景、无 `ros2_control`、无实机固件与通信协议；轨迹执行保持关闭。
- Phase 8/9 的数值基于临时限位（预扫 −3°）与采样假设，标定后需要重算；Phase 9 只验证了一段 41 s 的单人录像。

## 许可证与致谢

- 本项目代码与文档采用 [MIT License](LICENSE)。
- Phase 9 使用 MediaPipe Pose Landmarker（Google，Apache-2.0）；`assets/pose_landmarker_lite.task` 为官方发布的 Lite 模型。
- `references/motor_datasheets/` 为达妙（Damiao）电机厂家外形尺寸图，版权归原厂所有。
- Phase 9 公开示例数据的素材来源与署名见 `software/Phase9_Arm_Retargeting/README.md`（FitnessScape 视频 CC BY 3.0；MediaPipe 基准图片）。
