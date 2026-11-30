# Train2655 / Val885 · 声呐教师 T 与 CMOLD 学生 C

2026-11-29 00:15（北京时间），两组在同一 RTX 5090 D v2 上并行启动。双预检通过，检查时 T 已完成 120 步、C 已完成 100 步，两训练进程同时存在。C 日志中有实际 objectness 和分类 KD 损失。 [并行启动核验](concurrent-start.json) · [预登记](../../experiment/plans/sonar-teacher-cmold-2655.md)

| 组 | 模型 | 训练监督 | 用途 |
|---|---|---|---|
| T | 声呐 YOLOX-M | 声呐检测标注 | 后续普通同模态 KD 的教师 |
| C | 声呐 YOLOX-S | 声呐检测标注与冻结相机 M 的 CMOLD 多候选蒸馏 | 相机到声呐的候选方法 |

两组固定 Train2655 / Val885、640、batch 8、FP32、seed 0、50 轮共 16,600 步，每十轮记录原坐标 Val885。主权重为第 50 轮 actual raw。预检的两臂 PyTorch 峰值保留显存为 7,284 / 4,830 MiB，均按既定 batch 8 进入训练。

运行目录为 5090 WSL `/root/wzl/sonar-teacher-cmold-2655`。日志为 `t/train.log`、`c/train.log`，每臂状态保存在对应的 `train/status.json`。本地执行 `python -B tools/maintenance/deploy_sonar_teacher_cmold_2655.py status` 可更新运行快照。 [部署清单](deployment.json) · [部署和状态入口](../../tools/maintenance/deploy_sonar_teacher_cmold_2655.py)

## 当前跨录音验证

迫击炮 `110049` 的 54 对冻结为开发留出。相机教师和三种同卡声呐学生均使用排除该录音的新 Train2601。 [录音留出运行与测评](recording-holdout-110049/README.md)

## 完训结果

T 于 01:19、C 于 01:23 完成（北京时间）。两臂均完成 50 轮、16,600 步，启动器正常退出。每臂的 Val885 五个评分节点均覆盖 885 张与 885 个真值。末轮完整 checkpoint、actual raw 和 EMA 均已保存在 5090，并复算 SHA-256。checkpoint 与 actual raw 的哈希和训练状态记录一致。 [完成快照](launch-status.json) · [逐轮、逐类、逐录音指标与权重哈希](completion-verification.json)

| 组 | 第 50 轮 actual raw mAP@[.5:.95] | AP50 | AP75 | AR@1 | AR@10 | AR@100 |
|---|---:|---:|---:|---:|---:|---:|
| T · 纯声呐教师 | 59.12% | 93.29% | 66.98% | 67.80% | 67.88% | 67.88% |
| C · CMOLD 学生 | 54.70% | 89.72% | 61.66% | 61.54% | 61.64% | 61.64% |

T 组冻结权重为 `t/train/raw_epoch_50.pth`，供 B 组使用。C 的蒸馏增益由同卡声呐 YOLOX-S 的 C−A 衡量。 [训练看板]（历史看板）

## 首轮学生对照与 Test885

T 和 C 已在原冻结声呐 Test885 上测得 49.84% 和 50.28% mAP。A 为同卡纯声呐 S，B 为同卡普通声呐 M→S KD。A/B 使用独立运行目录 `/root/wzl/sonar-students-2655`，共用 T/C 的冻结 Train2655/Val885。训练结束由同一启动器安排 Test885。 [预登记](../../experiment/plans/sonar-students-2655-test885.md) · [Test885 结果](test885/README.md) · [A/B 部署](students-deployment.json)

A/B 两组已在 5090 并行更新。两次预检分别发现配置中的步幅字段与运行时边框编码器字段检查不适用于实际 YOLOXHead。修正为核对运行时 head 类型与 prior generator 步幅后，双臂通过预检。首轮采样指纹及两种批大小的 GT 检测损失一致。B 的三项 KD 反传、教师冻结和实际训练日志均已核验。 [并行开训与预检](students-concurrent-start.json) · [预检记录一](students-preflight-7e22d9f4.json) · [预检记录二](students-preflight-bc88cf31.json)

A 在 02:56:58、B 在 02:58:45 完训（北京时间），各 50 轮、16,600 步。末轮 actual raw 的 Val885 mAP 为 A 58.88%、B 60.80%。同一原冻结声呐 Test885 已评完，A 为 50.11%，B 为 50.72%，C 为 50.28%。A/B 完整 checkpoint、actual raw 和 EMA 已保存于 5090，哈希已核验。 [训练与复算核验](students-completion-verification.json) · [四组 Test885](test885/README.md)

在既有 Train/Val 上补充了相机多视图、声呐镜像和双端分数后融合的小诊断。 [三项结果](followup-diagnostics/README.md)

九个新增学生和融合教师进入同卡队列。A/B/C 的固定双端融合已复算。 [组合实验](combinations/README.md)
