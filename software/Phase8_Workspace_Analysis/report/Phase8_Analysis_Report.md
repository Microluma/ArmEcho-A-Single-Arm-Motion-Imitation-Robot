# Phase 8 五轴机械臂工作空间与奇异位形分析

分析基于现有无剑机械臂、虎口 TCP 和 v1.5 临时数字限位。沿用 SolidWorks 几何记录、POE、URDF 和 ROS 2 Jazzy 下的 MoveIt 2 仿真模型。各点代表关节姿态的运动学结果，碰撞状态按当前六个简化碰撞体和仿真 Allowed Collision Matrix 判定。原模型文件在本次分析中保持原样。

## 8.1 模型核验

核验涉及 J1～J5 五个旋转关节、父子链、轴线点、带符号的轴方向、虎口 TCP 以及 MoveIt 当前的限位参数。计算参考系为 `CS_SHOULDER_J1`，对应 ROS TF 的 `base_link`。对五组角度，POE 和独立 `robot_state_publisher` 的 TCP 最大位置误差为 **3.499×10⁻¹² m**，工具 +Z 方向的最大角误差为 **9.396×10⁻¹² rad**。两项验收阈值均为 10⁻⁸，各组均通过。[模型核验详情](8.1_模型核验.md) · [关节限位快照](../config/joint_limits.yaml)

## 8.2–8.3 理论工作空间

采用固定种子 8 的扰动 Sobol 序列，取 131,072 点序列的前 **100,000** 个，映射到五轴临时限位。用现有逐点 POE FK 对批处理 FK 抽查 24 组姿态，比较精度达到 10⁻¹²。肩部坐标下的采样边界如下。

| 指标 | 采样范围或最大值 |
|---|---:|
| X | −499.7～+499.7 mm |
| Y | −400.2～+499.9 mm |
| Z | −309.1～+500.2 mm |
| 到肩部原点的最大三维距离 | 500.2 mm |
| 肩部 XY 最大半径 | 500.2 mm |
| 直立 RViz 显示坐标下的 TCP 高度 | 0.740～1.638 m |

直立高度使用已有 `display_world → base_link` 变换，平移的 Z 为 1.24 m。该变换用于解释图和抓取方向，分析数据仍以肩部参考系保存。25 mm 体素在前 50,000 个样本中占据 11,516 格，100,000 个样本中占据 13,707 格。占据数仍随采样增加。[三维点云与三个投影](../visualization/workspace_3d/theoretical_workspace.png) · [边界数据](../data/workspace/theoretical_summary.json)

## 8.4 无自碰撞工作空间

用与运行中 MoveIt 仿真相同的 URDF、SRDF 和 `PlanningScene` 对整个机械臂做离线自碰撞检查。批处理与在线 `/check_state_validity` 在 15 组姿态上全部一致，覆盖零位、两组既有机械手碰立柱参考姿态以及 12 个 Sobol 样本。零位通过，两组参考姿态均命中自碰撞。

| 指标 | 结果 |
|---|---:|
| 通过自碰撞检查的采样姿态 | 99,480 |
| 自碰撞采样姿态 | 520 |
| 理论采样占据体素 | 13,707 |
| 有至少一个无自碰撞样本的体素 | 13,516 |
| 只观测到碰撞样本的体素 | 191 |

同一体素可以含有不同关节构型。191 格表示本轮在这些格子里只找到碰撞构型，进一步的采样或 IK 仍可能找到可用解。百分比描述关节样本，无法直接换算成空间中碰撞区域的体积比例。桌面、地面、夹具和待抓物体未加入碰撞场景。[自碰撞和方向对照图](../visualization/collision_free/collision_and_orientation.png) · [碰撞数据](../data/workspace/collision_summary.json)

## 8.5 带工具方向的工作空间

以 TCP +Z 表示工具轴，比较直立视图下的垂直向下（世界 −Z）和水平（世界 +Y）。筛选半锥角取 10°，工具绕自身轴的转角保持自由。对于每种方向，从较密集且分散的体素中选了 6 个中心，使用现有带限位 IK 解算。中心点由网格坐标给出，独立于 FK 样本位置。先核验指定的中心方向，再尝试同一方向锥内的候选方向。IK 容差为 1 mm 和 1°，所有合格解均再交给在线 MoveIt 碰撞检查。

| 工具方向 | 锥内无自碰撞姿态 | 占据体素 | 严格方向核验 | 10° 锥内核验 |
|---|---:|---:|---:|---:|
| 垂直向下 | 1,016 | 522 | 0/6 | 3/6 |
| 水平 +Y | 3,854 | 694 | 1/6 | 3/6 |

两类方向都有独立中心点通过核验。严格向下的 6 个目标未找到满足本次容差的解，结论仅适用于这 6 个中心及数值求解设置。[目标坐标、误差和通过的 IK 解](../data/workspace/orientation_summary.json)

## 8.6 奇异位形

对空间螺旋 Jacobian 的第 i 列，TCP 位置导数为 `vᵢ + ωᵢ × p`，工具轴导数为 `ωᵢ × a`。将轴导数投影到工具轴的正交切平面，乘以 **0.10 m** 的特征长度，并与三个平移分量组成 5×5 任务 Jacobian。0.10 m 与现有 IK 的方向权重一致。用零位及 8 个分散姿态做中心差分，矩阵元素的最大对照误差为 **9.64×10⁻¹¹ m/rad**。

定义 σₘᵢₙ/σₘₐₓ ≤ 0.01 为本报告的近奇异筛选条件，数值秩判定另用 10⁻⁸ 的相对阈值。全样本有 46,898 组接近该任务的奇异位形。无自碰撞样本中有 **46,749 组近奇异**、**2 组数值秩低于 5**。若把条件数阈值调到 50、100、200，分别选出 77,783、46,749、29,273 个无自碰撞姿态。阈值和尺度都会影响筛选结果。

零位的数值秩为 5，最小奇异值为 0.00450 m/rad，条件数约 117，落入本报告的近奇异区。下面是靠近秩亏的无自碰撞样本，位置使用肩部坐标。

| 样本 ID | J1～J5（°） | TCP（mm） | 最小奇异值（m/rad） |
|---:|---|---|---:|
| 15 | 60.22, 68.35, 73.94, −28.32, 13.85 | 80.4, −55.1, 489.2 | 2.41×10⁻⁹ |
| 27801 | −41.24, 59.11, −35.37, −28.42, −7.62 | −21.8, −75.9, 492.6 | 4.48×10⁻⁹ |
| 28219 | 0.96, 65.15, −48.17, −28.11, −47.39 | 9.7, −142.8, 477.8 | 5.80×10⁻⁹ |

[最小奇异值、条件数与空间分布](../visualization/singularity_map/singularity_distribution.png) · [数值统计与示例](../data/singularities/singularity_summary.json)

## 8.7 可操作度和关节影响

以五个奇异值的乘积计算尺度归一后的可操作度，等价于五维任务 Jacobian 的 `√det(J Jᵀ)`。无自碰撞样本的第 5、50、95 百分位分别为 **8.86×10⁻⁹、1.39×10⁻⁶、1.31×10⁻⁵**。热力图以每个体素内无自碰撞姿态的中位数着色。

下表每一项是单独转动对应关节时 TCP 线速度或工具轴变化率相对于关节速度的比值，列出所有无自碰撞样本的中位数。

| 关节 | TCP 位置增益（mm/rad） | 工具轴方向增益（rad/rad） |
|---|---:|---:|
| J1 | 296.6 | 0.781 |
| J2 | 468.5 | 0.957 |
| J3 | 143.2 | 0.554 |
| J4 | 253.8 | 1.000 |
| J5 | 37.8 | ≈0 |

J2 的典型位置影响最大。J4 以接近 1:1 的比例改变工具轴。J5 绕工具轴旋转，虎口 TCP 相对该轴约偏心 37.8 mm，因此 J5 会改变 TCP 位置。各列响应反映单关节作用，组合运动仍应看整个 Jacobian 的奇异值。[可操作度热力图及各轴百分位](../visualization/manipulability_map/manipulability_and_joint_influence.png)

### 抓取候选区域

候选体素要求至少 3 个同方向锥内的样本。这些样本均通过自碰撞检查、满足条件数小于 100，并且各轴离临时限位至少 3°。垂直向下有 **21 格**，水平 +Y 有 **86 格**。候选格附有实际通过筛选的样本 ID，取该格最小奇异值最大的一组作为代表。这里评估的是静态 TCP 构型。物体尺寸、夹具、进退路径、连续无碰撞轨迹和实物限位需要结合抓取任务另行验证。[抓取区域图](../visualization/manipulability_map/grasp_regions.png) · [逐轴统计和候选样本](../data/workspace/manipulability_summary.json)

## 8.8 复测与数据

计算脚本和数据按阶段保存。各 NPZ 通过 `sample_id` 对齐，体素坐标按肩部位置除以格长后逐轴向下取整。已有 URDF、POE YAML、MoveIt 限位文件的哈希记录在 8.1。8.4 与 8.5 使用相同的在线 URDF/SRDF 哈希。限位是实物测量前的数字值，结果只描述本次采样和模型条件。

在 `software` 目录启动隔离的仿真节点。

```bash
source /opt/ros/jazzy/setup.bash
source ros2_ws/install/setup.bash
export ROS_DOMAIN_ID=82 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
ros2 launch arm5dof_moveit_config collision_audit.launch.py profile:=simulation
```

另一个终端加载相同环境和 ROS 域。当前 Ubuntu 主机上，系统 MoveIt 与 FCL 使用 OctoMap 1.9，编译本地批处理时显式选用同一版本，避免同时链接 ROS 前缀下的 1.10。

```bash
export PYTHONPATH="$PWD:$PYTHONPATH"
phase8_scripts=Phase8_Workspace_Analysis/scripts
phase8_build=/tmp/arm5_phase8_batch
cmake -S "$phase8_scripts/moveit_batch" -B "$phase8_build" \
  -DCMAKE_BUILD_TYPE=Release -Doctomap_DIR=/usr/share/octomap
cmake --build "$phase8_build" -j4
/usr/bin/python3 "$phase8_scripts/verify_models.py"
/usr/bin/python3 "$phase8_scripts/generate_samples.py"
/usr/bin/python3 "$phase8_scripts/calculate_workspace.py"
/usr/bin/python3 "$phase8_scripts/collision_filter.py" --batch-executable "$phase8_build/phase8_collision_filter"
/usr/bin/python3 "$phase8_scripts/orientation_analysis.py"
/usr/bin/python3 "$phase8_scripts/singularity_analysis.py"
/usr/bin/python3 "$phase8_scripts/manipulability_analysis.py"
```

## 后续抓取仿真

对本阶段筛出的垂直向下和水平候选区域，各选一组代表姿态，完成 MoveIt 2 接近、到达和撤离规划。两条路径的加密样本均通过自碰撞与近奇异检查。[完整抓取路径、数值结果和 RViz 回放](8.9_抓取路径仿真.md)

## 零位往返

既有抓取路径已补上从零位到预备位及撤离后的回零转场。四条转场的加密样本均通过自碰撞检查，记录了离开和重新进入近奇异区的时刻及位姿。[完整流程与 RViz 回放](8.10_零位转场仿真.md)
