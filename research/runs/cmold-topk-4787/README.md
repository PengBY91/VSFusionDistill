# CMOLD 多候选蒸馏 · Train4787 / Val445

## 2026-11-28 Test608 · CMOLD 表 5 指标

同卡 A/B 固定第 50 轮 actual raw，复跑 Val445 的 pooled 指标与存档逐项一致，再对冻结工作流 Test608 的 608 张纯声呐图各推理一次。历史三组已按同一数据指纹和预测、指标文件哈希复核。表内读数为百分比，差值为百分点，按未舍入值计算。

| Test608 | mAP@[.5:.95] | AP50 | AP75 | AR@1 | AR@10 | AR@100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A · 同卡纯声呐 | 79.23 | 99.65 | 95.52 | 82.87 | 82.87 | 82.87 |
| B · CMOLD 多候选 | 79.35 | 99.57 | 94.07 | 82.84 | 82.84 | 82.84 |
| B − A | +0.12 | −0.08 | −1.45 | −0.03 | −0.03 | −0.03 |
| 历史纯声呐 | 79.05 | 99.65 | 96.74 | 82.29 | 82.29 | 82.29 |
| 历史清晰相机 Top-1 KD | 78.90 | 99.59 | 95.00 | 82.14 | 82.14 | 82.14 |
| 历史清晰 Top-1 − 历史纯声呐 | −0.15 | −0.06 | −1.75 | −0.15 | −0.15 | −0.15 |
| 历史模糊相机 Top-1 KD | 72.98 | 99.61 | 81.51 | 77.80 | 77.80 | 77.80 |

同卡 A/B 在 Val445 的 +2.25 点缩到 Test608 的 +0.12 点，AP75 降 1.45 点。末轮 Test608 的炸弹/迫击炮/燃烧弹 AP 差为 +0.07 / −2.17 / +2.46 点。历史清晰 Top-1 与历史纯声呐用了不同 GPU。表 5 的常规 KD 是纯声呐教师到纯声呐学生，历史清晰 Top-1 用相机教师。Test608 为本地有开发使用史的留出，部分录音与 Train 共 GoPro 母片。 [A 核验](a-sonar/test608/completion-verification.json) · [B 核验](b-cmold/test608/completion-verification.json) · [历史评测](../kd-camera-blur/test608/README.md) · [看板]（历史看板）

## 2026-11-28 同卡 A/B 结果

两组已在 RTX 5060 Ti 完成 50 轮、各 29,950 步。第 50 轮 Val445 actual raw 的 A/B pooled mAP 为 42.78% / 45.03%，**+2.25 个百分点**，达到本轮 +2.0 点目标。AP50 为 70.36% / 75.53%（+5.18 点），AP75 为 43.92% / 49.30%（+5.38 点），AR@100 为 56.23% / 56.50%（+0.26 点）。

第 10/20/30/40/50 轮的 mAP 差分别为 +5.94 / +3.40 / +6.05 / +3.70 / +2.25 点。末轮逐类 AP 差为炸弹 −5.21、迫击炮 +8.07、燃烧弹 +3.89 点。结论限于本次单种子 Val445，实验未评价 Test608。历史纯声呐 33.57% 来自另一张 GPU；同卡增益按本轮 A 计算。两臂完成状态、末轮指标和登记的检查点哈希已核对。 [逐轮、逐类与逐录音](comparison.json)

2026-11-28 02:00，B 完成 50 轮、29,950 步。Val445 actual raw 第 10/20/30/40/50 轮 mAP 为 39.45% / 45.45% / 46.89% / 45.91% / 45.03%。第 50 轮 AP50 75.53%、AP75 49.30%。 [末轮](b-cmold/train/monitor_val_actual_raw_epoch050/metrics.json)

A 首次启动时指纹核对失败，优化器尚未更新。两份实际配置仅工作目录不同。两次检查之间工具目录新增每录音框标定和尺寸标定脚本，基线入口对整个目录的 Python 文件取指纹。保留首次失败配置和日志后重新预检，以 B 已完成训练的配置重新核对 A，再由 WSL 用户服务 `cmold-topk-4787-control.service` 运行 A 和结果汇总。 [失败日志](../../ARTIFACTS.md#workflow-local-artifacts) · [A 状态](a-sonar/train/status.json)

沿用 4,787 对训练及 445 对验证的冻结划分。camera-only YOLOX-M 使用 seed 0 第 50 轮 actual raw，Val445 mAP 为 96.57%。A 为纯声呐 YOLOX-S，B 在相同训练上加入 CMOLD 算法 1 的变长 K 蒸馏。 [协议](../../experiment/plans/cmold-topk-4787.md) · [数据划分](../../ARTIFACTS.md#workflow-local-artifacts)

北京时间 2026-11-27 23:45 开跑。两臂通过 RTX 5060 Ti 预检，配置核对确认学生、初始化、训练采样、优化器及学习率日程匹配。B 第 1 轮第 20 步日志中的平均 K 为 5.25，87.5% 的配对有至少一个蒸馏候选，两项损失及学生梯度范数有限。WSL 用户服务 `cmold-topk-4787-run.service` 先跑 B，完成后在同卡跑 A。两臂各 50 轮、29,950 步。 [B 预检](b-cmold/preflight/status.json) · [多候选预检](b-cmold/preflight/cmold-checks.json) · [A 预检](a-sonar/preflight/status.json) · [B 实时状态](b-cmold/train/status.json) · [B 日志](../../ARTIFACTS.md#workflow-local-artifacts)

首次调度在两臂预检完成后，读取配置比较时尝试导入项目模块失败，尚未启动优化器。改为静态读取配置，沿用原预检，通过两臂配置对照后启动。首次记录保留在 WSL 用户服务 `cmold-topk-4787.service` 日志。 [调度入口](../../tools/baselines/run_cmold_topk_4787.sh)

第 10/20/30/40/50 轮各保存纯声呐 Val445 actual raw 读数。两臂完成后本目录生成 `comparison.json`，包含总体、逐类及逐录音 mAP 差值和两端原始指标。第 50 轮差值为主结果。早期固定 Top-1 的 Val445 增益为 +5.08 个百分点，历史 Test608 为 −0.15 个百分点，来自不同 GPU 的训练。 [历史对照](../kd-clear/README.md)
