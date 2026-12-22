# arm5dof_control · ros2_control 模拟硬件链路（无 Gazebo）

给五自由度机械臂提供可运行的 ros2_control 闭环：位置指令 → `controller_manager` →
模拟硬件状态 → `/joint_states` + `/robot_description`。不依赖 Gazebo / ros_gz，只用已安装的
ros2_control 4.45.2 与 ros2_controllers 4.40.1。

## 方案

- 硬件接口复用 Jazzy 自带的 `mock_components/GenericSystem`（`ros-jazzy-hardware-interface`，
  插件库 `libmock_components.so` 已在本机）。`calculate_dynamics=false`，状态 `position`
  直接镜像位置指令，`velocity` 恒为 0。没有写自定义 SystemInterface：mock 只用于验证控制器/
  话题/参数链路，动力学仿真（惯量、摩擦、限幅）留给后续实机接口或 Gazebo 任务。
- URDF：`urdf/arm_5dof.ros2_control.urdf.xacro` 用 `<xacro:include>` 引入描述包生成的
  `arm_5dof.urdf`（不改生成器与共享 URDF），再追加 `<ros2_control>` 块，声明 J1–J5 的
  `position` 命令接口和 `position`/`velocity` 状态接口。
- 关节顺序沿用描述：`J1, J2, J3, J4, J5`；初始位置 0 rad（URDF 零位）。
- 限位/effort/velocity 仍读取 URDF 占位值（±π rad、10 N·m、1 rad/s），不是实测值。
- 控制器两套，默认 `jtrajectory`：
  - `config/controllers.yaml`：`joint_state_broadcaster` +
    `joint_trajectory_controller/JointTrajectoryController`（实例名 `arm_controller`）。
    接收带时间戳的多点轨迹（spline 插值），并发布 `controller_state` 供逐周期误差统计。
    选择它是因为 Phase 9 输出的是一段带时间戳的连续关节序列，MoveIt 也只按轨迹接口下发。
  - `config/position_controllers.yaml`：`joint_state_broadcaster` +
    `forward_command_controller/ForwardCommandController`（实例名 `position_controller`，
    话题 `/position_controller/commands`，Float64MultiArray）。适合单点静态目标和调试。

## 启动

```bash
source /opt/ros/jazzy/setup.bash
cd software/ros2_ws
colcon build --symlink-install
source install/setup.bash

# 默认 JointTrajectoryController（/arm_controller）
ROS_DOMAIN_ID=173 ros2 launch arm5dof_control mock_control.launch.py

# 或 ForwardCommandController（/position_controller）
ROS_DOMAIN_ID=173 ros2 launch arm5dof_control mock_control.launch.py controller:=forward_position

# 可选 RViz
ROS_DOMAIN_ID=173 ros2 launch arm5dof_control mock_control.launch.py use_rviz:=true
```

检查状态：

```bash
ROS_DOMAIN_ID=173 ros2 control list_controllers -c /controller_manager
ROS_DOMAIN_ID=173 ros2 control list_hardware_components
ROS_DOMAIN_ID=173 ros2 topic echo /joint_states --once
ROS_DOMAIN_ID=173 ros2 topic hz /joint_states
```

## 发送位置指令并量测误差

`scripts/replay_trajectory.py` 同时是验证工具，输出 JSON（含逐关节最大/平均误差）：

```bash
# 静态目标（ForwardCommandController）
ROS_DOMAIN_ID=174 ros2 run arm5dof_control replay_trajectory.py \
  --controller forward_position --static 0.2,-0.1,0.3,-0.2,0.05 \
  --out /tmp/mock_static.json

# 归档轨迹（JointTrajectoryController）
ROS_DOMAIN_ID=173 ros2 run arm5dof_control replay_trajectory.py \
  --controller jtrajectory \
  --archive $(ros2 pkg prefix arm5dof_control)/share/arm5dof_control/data/replay_video_pose.jsonl \
  --speed 1.0 --approach-s 0.5 --out /tmp/mock_replay.json
```

归档 `data/replay_video_pose.jsonl` 由 Phase 9 归档姿态
`Phase9_Arm_Retargeting/data/sample_video_pose.jsonl`（207 帧）经 Phase 9
`PostureEngine` 计算得到（标定前 11 帧丢弃，196 个点，30 Hz，格式
`arm5dof.joint_trajectory.v1`）。重新生成：

```bash
cd software
/usr/bin/python3 ros2_ws/src/arm5dof_control/scripts/export_trajectory_archive.py \
  Phase9_Arm_Retargeting/data/sample_video_pose.jsonl \
  --out ros2_ws/src/arm5dof_control/data/replay_video_pose.jsonl
```

注意：该归档的关节正方向/零位沿用 Phase 9 模型约定，不是实机标定值；样本中 J5 恒为 0。

## 测试

```bash
source /opt/ros/jazzy/setup.bash
cd software/ros2_ws
colcon build --symlink-install
source install/setup.bash

colcon test --packages-select arm5dof_control
colcon test-result --verbose

# 或直接
/usr/bin/python3 -m pytest -q -rs src/arm5dof_control/test/test_mock_control_loop.py
```

测试自行设置隔离 `ROS_DOMAIN_ID`（160–219），启动 launch、等待控制器 active、验证
`/robot_description` 中的 ros2_control 块与 5 个关节、发静态目标与归档轨迹并断言误差阈值。

## 与实机硬件接口的差距

1. 方向符号：URDF/Phase 9 的关节正方向来自 CAD 定义，`joint_direction_sign` 全为 +1 只是占位，
   实机编码器方向未校准，驱动层必须做符号映射（`theta_model = sign * theta_motor`）。
2. 零位：当前零位是 CAD 装配姿态，缺少每轴编码器零位偏置和上电回零流程。
3. 减速比与单位：模型角度为关节输出端弧度，实机需要电机编码器计数 → 减速比 → 关节角的换算
   及传动间隙/背隙补偿。
4. 速度/力矩：URDF 的 1 rad/s、10 N·m 是占位值；mock 不模拟惯量、摩擦、重力、伺服滞后和
   力矩限幅，`velocity` 状态恒为 0，无法验证动态跟踪误差。
5. 安全停机：无急停、看门狗、通信超时、位置/速度/力矩越界保护与故障状态迁移；实机接口需
   在 hardware `on_error`/lifecycle 和独立安全层实现。
6. 反馈质量：mock 只提供 position/velocity，无 effort、电流、温度；JointState 无噪声/延时/丢帧。
7. 限位来源：当前读 URDF 占位值，待 ROG-4 合并后的 `software/config/limits.yaml` 作为唯一限位源。
