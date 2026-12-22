# software · 五自由度机械臂运动学工程

本目录把 2026-12-18 的 **V1.0 运动学建模数据档案** 落成了可执行工程：

- `robot_geometry.yaml`：唯一的原始数据源（由 CAD 测量得到的关节轴点、方向点、末端坐标系）
- `arm5dof/`：Python POE 正运动学、SE(3) 运算、TCP 逆解和 URDF 生成器
- `ros2_ws/src/arm5dof_description/`：ROS 2 Jazzy 兼容的描述包、URDF、RViz 配置和启动文件
- `ros2_ws/src/arm5dof_moveit_config/`：MoveIt 2 离线配置（`audit` / `simulation` 两套 ACM）
- `ros2_ws/src/arm5dof_control/`：ros2_control 模拟硬件与控制链路（JointTrajectory / ForwardPosition，无 Gazebo）
- `tests/`：对 V1.0 档案数值、POE 公式与 URDF 等价性的回归测试
- `Phase8_Workspace_Analysis/`、`Phase9_Arm_Retargeting/`：工作空间/奇异性/抓取路径，以及摄像头人体手臂 → 五轴姿态模仿 J1–J5 与实时链路

> **文档状态（2026-12-22）：** 当前权威记录是 `records/五轴机械臂_工程数据与进度总记录_v1.5.docx`（v1.4 为历史原档）。`docs/link_partition.md` 与 `docs/path_planning_readiness.md` 已标注为**历史文档**——其中“暂停导出 Link STL / 尚不能做 MoveIt2 规划”的描述已被后续工作取代，其 Link 划分与缺口清单仍可参考。核心测试数为 **33 项**（见下文“测试”，2026-12-22 加入关节限位配置源后）；Phase 9 另有 **68 项**回归测试（含 RT-01…RT-07、RT-09 健壮性回归与 RT-11 公共库）。

## 目录结构

```text
software/
├─ robot_geometry.yaml               V1.0 原始运动学数据（唯一数据源）
├─ pyproject.toml                    依赖与 test extra
├─ config/limits.yaml                关节限位/速度/力矩/几何边界唯一配置源（含来源标注）
├─ config/link_partition.yaml        CAD 组件 → Link 的划分表
├─ docs/link_partition.md            Link 划分说明（历史文档，已过期）
├─ docs/poe_model_appendix.md        补录 Slist/M 与 CS_TOOL 定义（已并入 v1.5 第 2 节）
├─ docs/master_record_reconciliation.md  总记录 v1.1 与工程状态对照（历史）
├─ docs/step_export_review.md        整机 STEP 导出核对（历史）
├─ docs/path_planning_readiness.md   MoveIt2 就绪情况（历史文档，已过期）
├─ docs/geometry_limit_prescan.md    五轴机械限位数字预扫
├─ docs/phase9_arm_retargeting_architecture.md  Phase 9 架构
├─ docs/images/                      RViz / 碰撞 / 预扫截图
├─ docs/reference/                   用户提供的 v1.1 总记录原文件
├─ arm5dof/
│  ├─ model.py                       读取 YAML、生成 Slist/M
│  ├─ se3.py                         SO(3)/SE(3) 指数映射、RPY
│  ├─ poe.py                         正运动学与空间雅可比
│  ├─ ik.py                          带边界的 TCP 位置 + 工具轴逆解
│  ├─ urdf.py                        URDF 生成
│  └─ cli.py                         python -m arm5dof 命令
├─ tools/generate_urdf.py            YAML → URDF
├─ tools/generate_collision_meshes.py  简化碰撞网格（需要 VTK）
├─ tests/                            核心 33 个回归测试（见“测试”）
├─ Phase8_Workspace_Analysis/        工作空间、奇异性、抓取路径仿真
├─ Phase9_Arm_Retargeting/           摄像头人体手臂 → 五轴姿态模仿 J1–J5 / 实时链路
└─ ros2_ws/
   └─ src/
      ├─ arm5dof_description/
      │  ├─ urdf/arm_5dof.urdf       已生成的运动学 URDF
      │  ├─ launch/display.launch.py robot_state_publisher + RViz2
      │  └─ rviz/display.rviz
      └─ arm5dof_moveit_config/      SRDF、离线限位、ACM、诊断与规划脚本
```

网格资源在仓库根目录的 `meshes/`（六个视觉网格、`derived/link_5_poe_zero.STL`、`collision/` 六个简化碰撞网格）。

## 数据校验结果

本次没有手工重抄 `Slist` 和 `M`：程序直接读取 `robot_geometry.yaml` 的原始 `q_mm` 与 `direction_point_mm`，按 V1.0 公式重新计算：

- 计算值与档案公布的 `Slist` 最大绝对差异约 **4.8e-7**（档案表格为 6 位小数舍入）
- 计算值与档案公布的 `M` 最大绝对差异约 **4.2e-10**
- 末端旋转矩阵行列式 `1.0000000000000004`，正交性最大误差约 `2.2e-16`
- 原始 X 参考方向与 Z 轴的夹角为 **90.0130809°**；按 `preserve_z_project_x` 将 X 投影到 Z 轴法平面后得到 `R_0`，与档案一致
- 各轴到基座原点的最短距离（由 `v` 的范数计算）：`[0, 0, 0.0005003, 0.2450038, 0.1157720] m`
- 与之前从 `机械装配体3.SLDASM` 独立提取的电机轴线对照：方向差异小于 0.02°，轴线位置差异在约 0.5 mm 以内（原 CAD 提取值经过舍入）；本档案的**正向**与当时按电机局部 +Y 定义的方向相反，属于方向约定差异，不是几何冲突。当前代码以本档案的 `direction_point_mm` 为准。

## 坐标系和符号约定

- Base Frame：`CS_SHOULDER_J1`。按原始数据，其 **Z 轴沿 J1**、**X 轴沿 J2**、**Y = Z × X**；原点位于肩部轴线交点附近。
- Tool Frame：`CS_TOOL`，原点 `Q5_POINT`，Z 轴沿 J5，X 轴由 `TOOL_X_POINT` 投影得到，Y = Z × X。
- 关节正方向：由 YAML 的 `direction_point_mm - q_mm` 定义。5 个轴的当前方向见 `Slist` 前三行。
- 电机方向：`joint_direction_sign` 当前全为 `+1`，对应

  ```text
  theta_model = joint_direction_sign[i] * theta_motor
  ```

  这一项只负责“实物/编码器正方向 → 模型正方向”的映射，**不改变几何轴线**。实机接线校准后如果某轴反向，只改这一项；若要在 URDF/MoveIt 中使用，通过驱动层做符号映射。
- 零位：当前 CAD 装配姿态，`home_configuration.joint_angles = [0,0,0,0,0]`。
- 运动学方法：POE，`T(θ) = exp([S1]θ1) ... exp([S5]θ5) M`。

## Python 使用

```bash
cd software

# 查看 Slist、M 和各轴到原点距离
python3 -m arm5dof inspect

# 零位（当前 CAD 姿态）正运动学
python3 -m arm5dof fk 0 0 0 0 0

# 任意关节角，单位为 rad
python3 -m arm5dof fk 0.1 -0.2 0.3 -0.4 0.5

# 以 degrees 输入
python3 -m arm5dof fk --deg 10 -20 30 -40 50
```

### Python API

```python
from arm5dof import load_robot_model, forward_kinematics

model = load_robot_model()
T = forward_kinematics(model, [0.1, -0.2, 0.3, -0.4, 0.5])
```

可用 API：

- `load_robot_model(path=None)`：读取 YAML，返回 `RobotModel`
- `model.slist`（6×5）、`model.M`（4×4）
- `forward_kinematics(model, q)`：POE 正运动学
- `space_jacobian(model, q)`：6×5 空间雅可比
- `arm5dof.ik.solve_tcp_ik(...)`：TCP 位置 + 工具轴逆解（需要 SciPy）
- `generate_urdf(model, placeholders=True)`：返回 URDF XML 字符串

## URDF

生成命令：

```bash
cd software
python3 tools/generate_urdf.py
```

生成结果：

```text
ros2_ws/src/arm5dof_description/urdf/arm_5dof.urdf
```

### 坐标系和关节放置

URDF 的拓扑为：

```text
base_link --J1--> link1 --J2--> link2 --J3--> link3 --J4--> link4 --J5--> link5 --fixed--> tool0 --fixed--> tcp
```

`base_link` 与 POE 的 `CS_SHOULDER_J1` 同帧，`tool0` 与 `CS_TOOL` 同帧；`tool0` 是无实体的固定子坐标系。URDF 采用用户规划中的 `base_link / link1..link5 / tool0` 命名，POE 数学模型仍使用 `CS_SHOULDER_J1 / CS_TOOL` 作为基座坐标系和工具坐标系。

为了得到干净的串联链，URDF 的关节原点放在由轴线导出的运动学中心，而不是原始 `q_i` 测量点（任何位于轴线上的点定义的螺旋轴相同，因此不影响 POE 运动学）：

- J1、J2：肩部中心（Base 原点）
- J3：J3 轴线上靠近肘部的点
- J4：J4 轴线上靠近肘部的点（原始数据下 J3/J4 两轴最近距离约 2 µm，因此 J3 和 J4 使用各自轴线上最近的点）
- J5：`Q5_POINT`/`CS_TOOL` 原点，即腕部工具原点；子 Link 为 `link5`，再通过固定关节连接 `tool0`

`urdf_frames()` 中的 `P1...P5` 是各关节零位框架；测试验证了 URDF 正运动学与 POE 正运动学在 20 组随机关节角下的一致性（容差 1e-9）。

### CAD 网格、碰撞体和虎口 TCP

- 默认生成六个 visual STL。网格顶点以米表示，采用零位的肩部坐标系。URDF 对每个网格设置该连杆零位坐标变换的逆，使六个网格在全零位复现原坐标拼装。
- 描述包从项目根目录的 `meshes/` 安装网格资源。腕部使用 `meshes/derived/link_5_poe_zero.STL`，已在肩部坐标中绕 J5 旋转约 −3.233685°。这项变换已烘焙到派生网格里。原始 STL 和 POE 零位保持原样。
- `tool0` 位于 Q5。固定子帧 `tcp` 对应 v1.5 总记录的虎口中心，肩部零位坐标为 `(152.06, 358.47, 272.59) mm`。姿态沿用 `tool0`，RViz 以黄色小球显示该点。
- 六个简化碰撞网格位于 `meshes/collision/`，用 `python3 tools/generate_collision_meshes.py` 可重新生成（需要 VTK）。它们与对应视觉网格共享单位和零位坐标。质量、质心和惯性仍待补充。±π rad、10 N·m、1 rad/s 是可视化占位参数。实机方向和编码器零位尚未校准。

## Link 划分

CAD 侧的 Link 划分（最终装配 30 个顶层组件实例 → `base_link`、`link1`～`link5`、`tool0`）及其依据、约定和 STL 导出坐标系说明见：

- `docs/link_partition.md`（**历史文档**：划分依据仍有效，“暂停导出 STL”等状态描述已过期）
- `config/link_partition.yaml`

当前第一版约定把每个厂家电机子装配整体归入其父 Link（定子侧）；后续如果需要在视觉上区分输出法兰/转子，可在不改变五轴运动学的条件下拆分。

组件划分文档和 YAML 保留 v1.1 审核记录。当前 URDF 采用 2026-12-20 核对过的六个实际导出网格（v1.5 总记录第 3 节）。历史整机 STEP 的导出姿态偏差见 [STEP 核对记录](docs/step_export_review.md)。

## ROS 2 Jazzy 使用

环境已验证：ROS 2 Jazzy，`robot_state_publisher`、`joint_state_publisher`、`joint_state_publisher_gui`、`rviz2` 均可用。

```bash
source /opt/ros/jazzy/setup.bash
cd software/ros2_ws
colcon build --symlink-install
source install/setup.bash
ros2 launch arm5dof_description display.launch.py
```

无 GUI 环境可以这样验证：

```bash
ros2 launch arm5dof_description display.launch.py use_gui:=false use_rviz:=false
```

RViz 固定帧为 `display_world`，其 XY 平面与 CAD 底座安装面重合，Z 向上。启动文件只在运行 RViz 时发布 `display_world → base_link`，肩部坐标下的 POE、URDF 和 TCP 保持原样。RobotModel 从 `/robot_description` 加载。滑块全部归零时检查整机拼装与黄色 TCP 标记。逐轴检查时只移动一个滑块，确认该轴的输出刚体及其下游随动，然后把滑块归零再检查下一轴。

Jazzy 本机已复核全零位及 J1～J5 各自 +25° 的六个姿态。RViz 中整机加载成功，TF 确认每次只有对应输出刚体及其下游随动。全零位 TCP 为 `(152.06, 358.47, 272.59) mm`，六个姿态的腕部与 TCP 均和 POE 计算一致。[RViz 验证截图](docs/images/rviz_cad_joint_validation.png)。

在直立视角中，使用 `Collision Overlay` 显示简化网格，可分别切换它和 `RobotModel`。模型共 23,994 个碰撞三角面，约为视觉模型的 1.3%。本机再次验证了每一轴从零位转到 +25° 再回零。FCL 对高细节网格和简化网格各检查了 26 个姿态（零位及每轴 +5°、+10°、+15°、+20°、+25°），两组均只报告五对相邻刚体的接口相交。J4 的 `link3/link4` 交线最集中，关节内部实际间隙和配合关系仍待核实。三角面相交结果不能区分接触与穿入深度，也未覆盖组合运动或全行程。[直立叠加截图](docs/images/rviz_upright_collision_sweep.png)。


## ros2_control 模拟硬件链路（无 Gazebo）

`ros2_ws/src/arm5dof_control` 用 Jazzy 自带的 `mock_components/GenericSystem` 建了可运行的位置控制闭环：`controller_manager` 加载模拟硬件与 `joint_state_broadcaster`，默认再激活 `arm_controller`（`JointTrajectoryController`），可选择 `position_controller`（`ForwardCommandController`）。URDF 由 `arm5dof_description` 的生成 URDF 经 xacro 追加 `<ros2_control>` 块，不改原生成结果；关节限位仍是占位值。

```bash
source /opt/ros/jazzy/setup.bash
cd software/ros2_ws
colcon build --symlink-install
source install/setup.bash
ROS_DOMAIN_ID=173 ros2 launch arm5dof_control mock_control.launch.py
ROS_DOMAIN_ID=173 ros2 control list_controllers -c /controller_manager
```

验证脚本（静态目标与 Phase 9 归档轨迹回放、误差 JSON）、测试命令与实机接口差距清单见 `ros2_ws/src/arm5dof_control/README.md`。`colcon test --packages-select arm5dof_control` 会运行隔离域内的端到端用例。


## MoveIt 2 自碰撞诊断

`ros2_ws/src/arm5dof_moveit_config` 直接使用描述包的 URDF 和六个碰撞网格。SRDF 的 `arm` 规划组从 `base_link` 到 `tcp`，`home` 是五轴全零位。当前 SRDF 保留相邻连杆的碰撞检查，`move_group` 的轨迹执行已关闭。现有 URDF 中的关节限位仍是占位数据。

在 `software/ros2_ws` 中构建并启动诊断节点：

```bash
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-up-to arm5dof_moveit_config
source install/setup.bash
ros2 launch arm5dof_moveit_config collision_audit.launch.py
```

在另一个终端进入同一个工作空间并执行：

```bash
source /opt/ros/jazzy/setup.bash
source install/setup.bash
ros2 run arm5dof_moveit_config check_self_collisions
```

脚本通过 MoveIt 的 `check_state_validity` 服务请求 26 个状态，包括全零位和每轴单独 +5°、+10°、+15°、+20°、+25°。它直接传入关节角供规划场景验证。Jazzy 本机的 26 个状态均报告相同的五对相邻接口 `base_link/link1`、`link1/link2`、`link2/link3`、`link3/link4`、`link4/link5`。因此全零位在当前 ACM 下仍会被判为碰撞。实际机械限位、完整行程和组合姿态尚未验证。要并排查看现有直立 RViz 和关节滑块，启动时可以加 `use_rviz:=true`。

## MoveIt 2 离线规划

实物完成前可使用 `simulation` 配置验证关节空间规划。临时角度范围由数字预扫确定，单位以现有 POE 零位为基准。J2 和 J4 的范围留在单轴预扫的首个新增干涉以内。J1、J3 和 J5 先采用 ±90° 作为离线测试范围。

| 关节 | 离线最小角度 | 离线最大角度 |
|---|---:|---:|
| J1 | −90° | +90° |
| J2 | −50° | +90° |
| J3 | −90° | +90° |
| J4 | −75° | +60° |
| J5 | −90° | +90° |

限位存放在 `ros2_ws/src/arm5dof_moveit_config/config/joint_limits_simulation.yaml`，加载到 MoveIt 参数 `robot_description_planning`。速度和加速度分别限制为 0.25 rad/s、0.50 rad/s，用于生成离线轨迹的时间戳。该配置仅在规划场景里放行五对零位已有接触的相邻连杆，继续检查非相邻干涉。规划服务器关闭了轨迹执行。

使用与碰撞诊断相同的构建步骤，在工作空间中启动：

```bash
source /opt/ros/jazzy/setup.bash
source install/setup.bash
ros2 launch arm5dof_moveit_config collision_audit.launch.py profile:=simulation
```

启动命令可加 `use_rviz:=true`，进入直立视角的 **MotionPlanning** 面板。规划组为 `arm`。Start State 和 Goal State 可选择 `home`、`reach_demo`、`bent_demo` 或 `column_collision`。点 **Plan** 可看预览。`home → reach_demo` 和 `bent_demo → reach_demo` 为正常示例，`column_collision` 用于检查机械手与立柱干涉导致的规划失败。 [RViz 规划预览截图](docs/images/rviz_moveit_offline_planning.png)。

另开终端加载同一工作空间，再请求全零位起步的轨迹：

```bash
ros2 run arm5dof_moveit_config plan_simulation
ros2 run arm5dof_moveit_config plan_simulation --goal-deg -25 -25 20 -35 30
```

演示命令先读取运行中的 MoveIt 限位并检查目标。直接调用 MoveIt 规划服务时，OMPL 可能把越界目标夹到边界。实物装好后，用实测零位、机械行程和线束余量复核限位及相邻接触，再准备实机配置。

### TCP 位置与工具轴方向

五轴逆解使用 POE 模型和 URDF 中的 `tool0 → tcp` 固定变换。目标为肩部坐标系 `base_link` 下的 TCP XYZ（毫米）和 TCP +Z 方向。逆解保持工具轴绕自身的旋转自由，并使用当前离线关节限位。候选解先通过 MoveIt 状态碰撞检查，再规划和预览。工具轴与位置分别以 1° 和 1 mm 为验收阈值。

```bash
ros2 run arm5dof_moveit_config plan_simulation \
  --tcp-mm 129.49315 301.39448 277.08896 \
  --tool-z 0.60804570 0.66647483 0.43138350
```

如需从弯臂姿态起步，可加 `--start-deg -25 -25 20 -35 30`。TCP 逆解从终端提交，成功的轨迹会在同一 ROS 域的 RViz 里预览。MotionPlanning 面板的命名关节姿态可以直接用，六维末端拖拽仍未接入五轴逆解。

本机复核了三组由现有 FK 生成的 TCP 目标，最终位置误差约 0.06～0.10 mm，工具轴误差约 0.007～0.014°。另测了肩部参考系下的 `(1200, 100, 100) mm`，在当前临时限位和误差阈值下返回无解。这些结果描述模型内误差。


### 无剑离线陪练提示

`ready` 让前臂进入准备姿态，`left` 和 `right` 用相反方向的腕部滚转作视觉提示，`reset` 从准备姿态回零。每项使用预设起止位独立规划。提示轨迹限制在起止关节角附近，供无剑、无人场景的 RViz 预览。

```bash
ros2 run arm5dof_moveit_config plan_simulation --cue ready
ros2 run arm5dof_moveit_config plan_simulation --cue left
ros2 run arm5dof_moveit_config plan_simulation --cue right
ros2 run arm5dof_moveit_config plan_simulation --cue reset
```

启动 `profile:=simulation use_rviz:=true` 后，MotionPlanning 面板也可以选择 `cue_ready`、`cue_left`、`cue_right` 和 `home`。上面的终端命令会用预设起点和较慢的时间参数生成对应预览，轨迹执行继续关闭。

## Phase 8 / Phase 9

- `Phase8_Workspace_Analysis/`：工作空间、无自碰撞空间、工具方向、奇异位形、可操作度、抓取路径与零位转场。报告在 `Phase8_Workspace_Analysis/report/`（总报告 `Phase8_Analysis_Report.md`）。
- `Phase9_Arm_Retargeting/`：MediaPipe 人体手臂关键点 → 默认**姿态模仿 J1–J5**（J1–J4 跟随上臂 / 前臂方向，J5 跟随前臂滚转；`validate_local_position.py --mapping posture`）→ MoveIt 状态检查 → RViz 回放；旧的位置跟随（0.30 倍腕位移 → TCP）用 `--mapping position`。跟踪层含躯干短时缓存（0.30 s / 15°）与腕点遮挡门限（`scripts/pose_gate.py`）。本机会话相似度 S_arm 99.985% / S_full 99.48%（`assets/local_validation_01_gate/report.md`，旧基线在 `position_follow/`、4 关节原型在 `posture_follow/`）。入口见 `Phase9_Arm_Retargeting/README.md` 与各 `*_report.md`。
- Phase 9 实时优化进度（`docs/phase9_realtime_optimization_backlog.md`）：RT-01 增量引擎、RT-02 节拍台架、RT-03 在线采集/推理线程、RT-04 在线安全检查、RT-05 J5 One-Euro 默认（旧 3 Hz 低通保留为 `--roll-filter lowpass`）、RT-06 关节动力学限与跟踪仿真（`config/joint_dynamics.yaml`）、RT-07 延迟补偿默认关闭（`--predict-s`）均已完成；RT-11 脚本收拢与文档同步已完成，公共库在 `scripts/phase9_lib/`，说明与迁移表见 `docs/phase9_script_consolidation.md`；RT-08（感知输入选型）、RT-09（最坏情况素材回归）、RT-10（轻量可视化与渲染延迟）待做。

## 后续软件工程路线

1. **补全 URDF 物理模型**：复核相邻关节的碰撞几何，补充惯性、真实关节限位、effort/velocity。
2. **MoveIt2 实机配置**：核对实际机械限位和全行程邻接接触，再审定 SRDF 的允许碰撞矩阵和执行配置（离线 `simulation` 配置已完成）。
3. **标定层**：确认每个电机的正方向、零位偏移和减速比；将映射与偏置放在驱动层，而不是改几何 YAML。
4. **安装基准**：在 Gazebo 中定义 world 到肩部 `base_link` 的固定变换和重力方向。
5. **实机控制**：加入通信协议、轨迹插值和限位保护；当前目录仍没有实机固件代码。

## 测试

```bash
cd software
# 核心测试需要 urdf_parser_py：加载 ROS 2 Jazzy，或先执行 pip install -e ".[test]"
# 两套测试都建议先 source ROS：Phase 9 的流程基准计时用例需要 rclpy，不 source 时自动跳过
source /opt/ros/jazzy/setup.bash
/usr/bin/python3 -m pytest -q -rs          # 33 passed
```

未加载 ROS 时的等价路径：`cd software && python3 -m pip install -e ".[test]" && python3 -m pytest -q -rs`（CI 即走 PyPI 的 `test` extra，预期同为 `33 passed`）。如果既未加载 ROS 也未安装 `urdf_parser_py`，结果为 `27 passed, 1 skipped`（详见下方依赖说明）。

共 **33 个测试函数**，分布在 6 个文件：

| 文件 | 用例数 | 额外依赖 |
|---|---:|---|
| `tests/test_model.py` | 7 | — |
| `tests/test_poe.py` | 6 | — |
| `tests/test_urdf.py` | 6 | `urdf_parser_py` |
| `tests/test_link_partition.py` | 3 | PyYAML |
| `tests/test_ik.py` | 3 | `scipy` |
| `tests/test_limits.py` | 8 | PyYAML |

依赖说明：

- 基础运行依赖：`numpy`、`PyYAML`（`pyproject.toml` 的 `dependencies`）；`arm5dof.ik` 在模块级导入 `scipy`，用到 `solve_tcp_ik` 时才需要。
- 测试依赖在 `pyproject.toml` 的 `test` extra：`pytest>=7`、`scipy>=1.10`、`urdf_parser_py`。安装：`pip install -e ".[test]"`。
- `tests/test_urdf.py` 在模块级执行 `pytest.importorskip("urdf_parser_py")`：**缺该包时整个文件计为 1 个 skip**，不会报错。因此未安装 `urdf_parser_py` 时结果应为 `27 passed, 1 skipped`；加载 ROS 2 Jazzy（`urdf_parser_py` 随 `PYTHONPATH` 可用）或 `pip install -e ".[test]"` 安装齐全后为 `33 passed`。
- 2026-12-22 本机（系统 Python，缺 `urdf_parser_py`）复核：`27 passed, 1 skipped`；在已 `source /opt/ros/jazzy/setup.bash` 的终端里，`urdf_parser_py` 会随 ROS 进入 `PYTHONPATH`，此时为 `33 passed`。
- Phase 9 的回归测试单列，不计入上面的 33 项：`/usr/bin/python3 -m pytest -q -rs Phase9_Arm_Retargeting/tests`，共 68 项（公共库 8 + 门限对照 6 + 前臂滚转/滤波 14 + 限位配置 2 + 门限敏感度 2 + 流程基准 3 + 在线安全 5 + 实时引擎 4 + 实时节点 5 + 节拍回放 4 + 关节动力学 6 + 延迟补偿 5 + 健壮性回归 4）。已 `source /opt/ros/jazzy/setup.bash` 且本地忽略素材齐全时 68 passed；不 source 时缺 `rclpy`，为 67 passed, 1 skipped；干净检出无 `local_validation_01` 忽略素材时再跳过 1 项门限对照（已 source 为 67 passed, 1 skipped；未 source 为 66 passed, 2 skipped）。两套合并的本机实测：已 source + 素材齐全 101 passed（33 + 68）；未 source + 素材齐全 94 passed, 2 skipped。详见 `docs/phase9_script_consolidation.md` 第 5 节。

测试覆盖：

- V1.0 档案的 `Slist`、`M`、工具坐标轴一致性
- 零位 `T(0)=M`
- 随机关节角下的 SE(3) 合法性
- 空间雅可比与有限差分的一致性
- SE(3) 指数映射
- 生成 URDF 的结构、零位姿态和与 POE 的随机位姿一致性（需 `urdf_parser_py`）
- CAD 组件 → Link 划分表：30 个顶层实例全部且仅归属一次，关节父子链合法
- 每个 Link/Joint frame 原点位于对应 POE 轴线上、局部 +Z 对齐 `omega_i`（含 J2 原点核对）
- TCP 逆解：由 FK 生成的 TCP 位置与工具轴在临时限位内收敛到 1 mm / 1° 以内；超出可达位置时返回无解
- 约束配置源（`config/limits.yaml`）：每个量标注来源类别（cad_measured / derived / assumption）；URDF 占位值、仿真规划限位与几何预扫减余量限位一致；MoveIt 配置与 Phase 8 Sobol 样本边界同步；URDF 生成与 IK 默认边界共同读取该配置

## 已知限制（务必留意）

- `joint_direction_sign` 全为 `+1` 只是暂定值，不能当作实机方向已经正确。
- `joint_direction_sign`、零位偏移、限位、速度、力矩等都需要在实机组装后校准。
- 虎口 `tcp` 姿态沿用腕部 `tool0`，尚未结合拳头几何单独标定。
- 简化碰撞网格用于早期几何检查。正式规划前仍需核对相邻关节接口与真实机械限位。
- Phase 8/9 的数值前提需区分两条路径：旧位置跟随（`--mapping position`）使用 0.30 倍腕位移缩放、50°/s 单步上限与 MoveIt simulation 临时限位（`config/limits.yaml` 的 `simulation` 档减安全余量）；默认姿态模仿（J1–J5）使用 `config/limits.yaml` 的 `geometric` 档（CAD 几何预扫边界减 3° 工程余量，源自 `docs/geometry_limit_prescan.md`，非实测）与 400°/s 步长窗上限。均属模型/离线假设，实物标定后需要重新确定。
