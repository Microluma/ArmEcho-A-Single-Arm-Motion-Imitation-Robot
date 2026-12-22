# 路径规划就绪情况（2026-12-18）

> **历史文档（已过期，仅作当时的缺口清单留档）。** 下文“目前不能进行有工程意义的 ROS 2 / MoveIt2 路径规划”的结论只对 2026-12-18 当天成立。此后已完成：六个 CAD 网格 + 简化碰撞网格接入 URDF、`arm5dof_moveit_config`（`audit` / `simulation` 两套 ACM）、关节空间与 TCP 位置/工具轴的离线规划、无剑视觉提示与轨迹回放（见 v1.5 总记录第 5～6 节与 `software/README.md`）。仍然缺的是：实物机械限位、质量/质心/惯性、Gazebo 物理场景与 ros2_control（见 v1.5 总记录第 7 节）。

## 当前 RViz

- 已启动 `arm5dof_description/display.launch.py`，`use_gui:=true use_rviz:=true`。
- 当前显示的是**运动学原型 URDF**：`base_link → link1…link5 → tool0`，RobotModel 使用占位圆柱和关节标记，不是 CAD 网格。
- Fixed Frame：`base_link`；TF、RobotModel、Grid 状态正常。
- 关节状态由 `joint_state_publisher_gui` 提供，可在该窗口拖动 J1～J5 检查零位和 TF 联动。
- 这不是 MoveIt2 的规划界面；RViz 配置里没有 MotionPlanning 显示插件。

## 结论

**目前不能进行有工程意义的 ROS 2 / MoveIt2 路径规划。**  
MoveIt2 的 ROS 包已经安装（`moveit`, `moveit_ros_move_group`, `moveit_planners_ompl` 等），但本工程还没有 MoveIt 配置和规划所需的数据。目前能做的是：FK、TF、手动关节运动、空间雅可比计算。

## 缺失项清单

| 项目 | 当前状态 | 对路径规划的影响 |
|---|---|---|
| MoveIt2 配置包 | 无 | 没有 `move_group` 的 SRDF、规划组、运动学插件和 OMPL 参数 |
| SRDF / planning group | 无 | 无法定义 `arm` 规划组和 base/tip |
| 关节限位 | URDF 中为占位值 ±π rad | 规划范围不是真机机械限位 |
| 速度 / effort | 占位值 1 rad/s、10 N·m | 不能按真实驱动器约束规划 |
| collision 几何 | URDF 中 0 个 `<collision>` | MoveIt 无法检测机械臂自碰撞或环境碰撞 |
| 惯性参数 | URDF 中 0 个 `<inertial>` | 动力学/时间参数化不可信 |
| Visual 网格 | 占位圆柱 | 当前 RViz 不是最终 CAD 外观 |
| 控制器 / ros2_control | 无 | 没有可执行轨迹的控制器 |
| TCP / 夹爪 | 只用 Q5_POINT（Point5）作为末端参考 | 无法定义完整 6D 工具目标；5 轴本身也存在姿态约束 |
| Link 网格与零位 | 待确认 | STEP 的姿态与 V1.0 零位不一致，电机视觉拆分未定 |

## 距离“能规划”还差什么

### 最小原型（只验证 MoveIt 流程，不能用于真机）

1. 建立 MoveIt 配置包：SRDF、规划组 `arm`、`base_link`/`tool0`、KDL 或 OMPL 参数。
2. 临时给 J1～J5 设置可规划范围和速度；用简化碰撞几何（例如圆柱/包围盒）代替空 collision。
3. 启动 `move_group`、`robot_state_publisher`、`joint_state_publisher`，在 RViz 打开 MotionPlanning 插件。
4. 先做**关节空间目标**的 free-space 规划，确认 OMPL 能出轨迹；不要用这个结果驱动真机。

### 可用于实机的规划

1. 确定真实机械限位、最大速度、effort/减速比和方向符号。
2. 冻结 Link 划分，导出并核对 visual/collision 网格；确保零位与 POE 一致。
3. 补充质量、质心、惯性张量。
4. 明确夹爪/TCP 与允许的任务约束（5 轴通常不能任意 6D 位姿）。
5. 增加 ros2_control 或真实控制器接口，完成 Gazebo/真机验证，再启用 MoveIt 执行。

## 建议

先确认以下两件事，再决定是否做 MoveIt 原型：

- 是否先做一个**仅验证流程**的 MoveIt2 free-space 原型（会使用占位限位和简化碰撞）；
- 还是按项目主记录先完成真实限位、Link 网格、碰撞体和动力学参数，再做正式 MoveIt2 配置。

当前推荐：先用简化碰撞体做原型规划验证，但明确标注“仅流程验证”，不同时宣称可用于真机。
