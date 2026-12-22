# RT-09 健壮性素材与最坏情况回归基线

本目录是从训练视频派生出的一组**脱敏关键点**素材（`pose_frames.jsonl` + `meta.json`，每个变体 112 帧 ≈ 4.5 s @25 fps）及自动评估结果 `summary.json`。原始视频、变换后的视频都不入库（只保留关键点、置信度、`image_xy`、推理耗时），符合“个人/第三方视频不入库”的约束。

## 素材构造（`build_robustness_materials.py`）

源片段：`3.实战姿势与直刺` 前 4.5 s（848×478，25 fps）；换片段变体取 `5.直刺进攻` 前 4.5 s。在 vision venv 里用 OpenCV 做帧级退化后写入临时 mp4，再跑 `extract_pose.py --include-image-xy --include-hand-hints`（Pose Landmarker Lite），临时视频随即删除。各变体：

| 变体 | 构造方式 | 说明 |
|---|---|---|
| `normal_fencing` | 原样 | 正常光照正面片段，基线 |
| `dark` | 亮度 ×0.42 | 暗光近似（非真实低照度传感器噪声） |
| `turn_foreshortened` | 水平压缩 0.58 绕中心 | 侧身/转身的透视缩短近似 |
| `fast_2x` | 跳帧 2× 变速（112 帧覆盖 9 s 源动作） | 快速动作 |
| `long_occlusion` | 0.9–2.4 s 中央区域整块遮挡（x 20–82%，y 10–94%） | 长时间遮挡 |
| `camera_move` | 滑动的 76%×84% 裁剪再放大 | 相机移动/构图变化 |
| `alt_clip` | 另一段训练视频 | 换片段/场景 |

局限：这些是合成退化（暗光、遮挡、侧身、运动速度都是用现有清晰视频变换近似），不是真实暗光相机、真实转身或换人素材；素材含的是第三人称教学视频关键点。相机与真实场景确定后仍需补真实最坏情况录像（按 `.gitignore` 只存关键点/结果）。

## 自动评估（`evaluate_robustness.py`）

每个会话回放关键点到默认 `PostureEngine`（One-Euro 滚转、默认 400°/s 步长窗、无预测补偿、不启用安全层），计算：

- 延迟：抽取时记录的 MediaPipe 推理耗时、引擎单帧耗时，以及两者逐帧相加的合成估计（median / P95 / max）；
- 跟踪连续性：tracking 帧数/占比、tracking 段数、最长连续跟踪时长、状态计数；
- 恢复时间：tracking → 非 tracking → 再次 tracking 的间隔（从最后一个 tracking 帧到重新跟踪帧），报告次数与中位/P95/最大；
- 姿态相似度：与 41 s 主会话同一公式（`S_upper/forearm/elbow/roll/full`），只在 tracking 帧上算。

## 当前基线（`summary.json`，2026-12-22）

| 变体 | 跟踪帧/占比 | 首次 tracking | 段数 | 恢复次数/最长间隙 | S_full | 推理 P50/P95 ms | 引擎 P50/P95 ms | 合成延迟 P50/P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| normal_fencing | 101 / 90.2% | 0.44 s | 1 | 0 / 0 | 0.9960 | 7.6 / 15.8 | 3.07 / 3.61 | 10.6 / 18.2 |
| dark | 31 / 27.7% | 1.84 s | 1 | 0 / 0 | 0.9940（仅 31 帧，无 roll） | 8.6 / 16.6 | 0.12 / 4.50 | 9.1 / 18.1 |
| turn_foreshortened | 78 / 69.6% | 1.36 s | 1 | 0 / 0 | 0.9413 | 8.6 / 20.1 | 3.68 / 6.87 | 13.4 / 25.0 |
| fast_2x | 101 / 90.2% | 0.44 s | 1 | 0 / 0 | 0.9846 | 8.9 / 18.1 | 3.01 / 4.43 | 11.7 / 21.0 |
| long_occlusion | 65 / 58.0% | 0.44 s | 5 | 4 / 1.24 s（中位 0.12 s，P95 1.07 s） | 0.9558 | 7.6 / 17.3 | 2.54 / 4.13 | 10.7 / 18.6 |
| camera_move | 101 / 90.2% | 0.44 s | 1 | 0 / 0 | 0.9882 | 7.6 / 14.8 | 3.04 / 8.94 | 10.8 / 21.5 |
| alt_clip | 101 / 90.2% | 0.44 s | 1 | 0 / 0 | 0.9960 | 7.6 / 15.8 | 3.06 / 3.61 | 10.6 / 18.4 |

正常/换片段/相机移动/快速 2× 的 90.2% 都是 11 帧标定窗口（`calibrating`）被扣掉，标定后全程跟踪；主会话相同的 `S_upper/forearm/elbow` 中位误差为 0°（只在 tracking 帧上算）。暗光片段只在 1.84 s 后出现 31 个 tracking 帧（27.7%，`arm_low_confidence` 23、`wrist_low_confidence` 35），滚转完全缺失；侧身压缩后 `arm_low_confidence` 11、`no_pose` 12，S_full 降到 0.9413（roll 误差中位 3.4°）；长时间遮挡产生 4 次恢复（含 wrist 重新捕获的 6 帧 `wrist_reacquiring`），最长间隙 1.24 s，S_full 0.9558。

这些是回归门槛的参考基线：干净正常片段 tracking ≥ 85%、S_full ≥ 0.97；相机移动/快速 ≥ 85%、S_full ≥ 0.97；长时间遮挡至少能恢复且 S_full ≥ 0.90；侧身压缩 tracking ≥ 60%、S_full ≥ 0.90；暗光只要求可检测时段 S_full ≥ 0.95 且不误跟踪。`tests/test_robustness.py` 会用入库的 7 个会话重跑并对连续性/相似度做回归断言（延迟不设硬阈值，机器相关）。

## 复现

```bash
cd software
/usr/bin/python3 -m pytest -q -rs Phase9_Arm_Retargeting/tests/test_robustness.py
/usr/bin/python3 Phase9_Arm_Retargeting/scripts/evaluate_robustness.py
```

重建素材（需要本机训练视频与 vision venv，生成的关键点覆盖 `data/robustness/*/pose_frames.jsonl`）：

```bash
software/Phase9_Arm_Retargeting/.venv/bin/python \
  software/Phase9_Arm_Retargeting/scripts/build_robustness_materials.py \
  --video "/home/rog/视频/视频训练/3.实战姿势与直刺_哔哩哔哩_bilibili.mp4" \
  --alt-video "/home/rog/视频/视频训练/5.直刺进攻_哔哩哔哩_bilibili.mp4"
```

延迟合成估计是抽取时（VIDEO 模式）的推理耗时 + 引擎耗时，不能直接与 RT-03 在线 LIVE_STREAM 的 16.9 ms 中位推理对比；它用于同一批素材之间的相对比较。

## 结论与后续

- 正常、换片段、相机移动、2× 快速动作四类都能稳定跟踪（标定后 100% tracking），方向相似度 98.5–99.6%；主要风险在暗光（tracking 掉到 27.7%、roll 缺失）和长时间遮挡（恢复最长 1.24 s、S_full 0.956）。
- 侧身压缩主要丢在前 1.36 s 才开始标定且 roll 误差偏大（3.4°），真实转身素材需要补测。
- 后续等相机定了补真实暗光/侧身/换人素材；评估脚本与基线已就位，可作为 RT-08 选型和门限调整的回归依据。
