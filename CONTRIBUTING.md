# 贡献与 Git 工作流

本项目（以及后续由 Hermes 执行的修改）一律遵守以下常规 Git 流程。

## 分支

- `main` 始终保持可发布、可运行；**不直接在 `main` 上开发**。
- 每项改动从最新 `main` 切出短生命周期分支：

| 前缀 | 用途 | 示例 |
|---|---|---|
| `feat/` | 新功能 / 新分析 | `feat/phase9-forearm-roll` |
| `fix/` | 缺陷修复 | `fix/ik-boundary-check` |
| `docs/` | 文档、报告、记录 | `docs/timeline-record` |
| `refactor/` | 不改变行为的重构 | `refactor/poe-module` |
| `chore/` | 构建、工具、依赖、仓库维护 | `chore/ci-add-pytest` |

## 提交信息（Conventional Commits）

```
<type>(<scope>): <简短说明>

<正文：为什么改、改了什么、如何验证>
```

- `type`：`feat` / `fix` / `docs` / `test` / `refactor` / `chore` / `perf`
- `scope` 常用：`software`、`arm5dof`、`phase8`、`phase9`、`urdf`、`meshes`、`docs`、`ci`
- 一个提交只做一件事；改动的 URDF 或网格请同时提交生成结果和差异说明。

## 提交前检查

```bash
cd software
# urdf_parser_py 由 ROS 2 Jazzy 提供，或改用 pip install -e ".[test]"（CI 路径）
source /opt/ros/jazzy/setup.bash
/usr/bin/python3 -m pytest -q -rs                   # 核心 33 passed（未装 urdf_parser_py 时 27 passed, 1 skipped）
/usr/bin/python3 -m pytest -q -rs Phase9_Arm_Retargeting/tests
# Phase 9 共 71 项：已 source 且本地素材齐全 71 passed；未 source 时缺 rclpy 跳过流程基准计时用例（70 passed, 1 skipped）；
# 干净检出无 local_validation_01 忽略素材时再跳过 1 项门限对照（已 source 70 passed, 1 skipped；未 source 69 passed, 2 skipped）
```

- 不加载 ROS 时也可用 `python3 -m pip install -e ".[test]"` 安装 `urdf_parser_py` 等测试依赖；两者都未提供时核心测试为 `27 passed, 1 skipped`。

- 改了 `robot_geometry.yaml` 或 `arm5dof/urdf.py`：重新运行 `python3 tools/generate_urdf.py` 并检查 diff。
- 改了 `software/ros2_ws/src`：`colcon build --symlink-install --packages-up-to arm5dof_moveit_config` 后确认启动正常。
- CI（`.github/workflows/ci.yml`）在 push / PR 时自动运行两套 pytest。

## 合并流程

1. `git switch main && git pull --ff-only`
2. `git switch -c feat/<name>`
3. 小步提交并推送：`git push -u origin feat/<name>`
4. 发起 Pull Request（`gh pr create` 或网页），描述变更与验证结果；
5. 等 CI `tests` 通过后 **Squash merge**，删除分支；
6. 里程碑合并后打 annotated tag（`git tag -a vX.Y.Z -m "..."`）并推送。

## 纪律

- 不 force-push `main`；不在 `main` 上直接提交（初始导入除外）。
- 不提交 `.venv/`、`build/`、`install/`、`log/`、`__pycache__/`、`.pytest_cache/`、个人录像原视频、`01_CAD/` 等本机资料；`.gitignore` 已覆盖。
- 新增大二进制（>20 MB）先讨论：优先放 GitHub Release 或 Git LFS，不直接进普通 git 对象。
- 个人/敏感数据不得进入公开仓库；Phase 9 只提交脱敏关键点与结果。
