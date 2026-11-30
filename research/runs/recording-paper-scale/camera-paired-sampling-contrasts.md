# 相机先验收的配对数据对照

2026-11-27。每组 Train1800 / Val600，三类各 600/200 对。Train 和 Val 两端共用配对清单，相机沿用 UXO 原发布框。相机 YOLOX-M 从同一 COCO 初始化，640 输入、batch 8、seed 0，训练 11,250 步。固定第 10、20、50 轮报告 actual raw。整录音候选在自己的固定 Val600 验收，CMOLD 的 95.80% 作数值目标，各类最低 90%，换种子确认后再开始声呐 A/B。CMOLD 的教师评测成员缺少公开清单。 [预登记](../../experiment/plans/camera-paired-sampling-contrasts.md) · [首轮验收协议](../../experiment/plans/camera-first-paired-distribution.md)

| 组别 | 训练与留出 | 运行 |
| --- | --- | --- |
| 原 Train 内整录音 | 15 条 Train、6 条 Val，4/6 条 Val 有同场景、同名义位置及姿态支持 | [5090 D v2 已完成](camera-first-paired-1800/README.md) |
| 同录音分时段 | 17 条录音 Train 和 Val 分居前后时段，最短 ARIS 2.000101 秒、GoPro SD 60 帧 | [本地 5060 Ti 已完成](camera-first-paired-temporal/README.md) |
| 最大条件支持 | 复用原 Train 和部分原开发 Val，整录音留出，支持增至 5/6 | [5090 D v2 已完成](camera-first-paired-matched/README.md) |
| 同录音换帧 | 从最大条件支持组逐录音等量换入 300 对，原固定 Val600 逐字节一致 | [5090 D v2 已完成](camera-first-paired-reextracted/README.md) |

最大条件支持组的 Train 和首轮 Train 重叠 1,290 对，两份 Val 重叠 500 对。共同 Val 以最大条件支持组的 600 对为准，已确认与首轮 Train 在录音、样本和双端像素层均隔离。两个末轮权重已在这份共同 Val 上同卡评分。最大条件支持组的候选 Train 从旧 Val1045 纳入四条录音，新权重只在新 Val600 上比较。全部运行没有使用冻结 Test。 [最大条件支持清单](../../ARTIFACTS.md#workflow-local-artifacts)

原 Train 条件下，21 条录音有 11,245 个原发布相机框与 ARIS 帧和 SD 索引可关联。重解码核查 68 对，63 对通过，其中 5 对精确复用已审核的 sonar 框。再以当前 Train 隐去短间隔中间框，12 ARIS 帧、0.8 秒以内的两端框线性插值对已有声呐标注达到 IoU≥.75 的比例为炸弹 98.47%、迫击炮 95.01%、燃烧弹 99.85%。这项结果量化在原有标注之间补帧的可行性。新换帧组 300 对经过源视频、PGM、相机原框与双端像素去重校验。声呐插值框供后续训练评估，验证仍用既有声呐框。 [抽帧及短间隔核验](../../ARTIFACTS.md#workflow-local-artifacts) · [300 对血缘](../../ARTIFACTS.md#workflow-local-artifacts)

先前同一 Train1800 规模在旧 Val1045 上的最佳 mAP 是 84.33%。更早的大样本 4,787/445 组，YOLOX-M 达到 96.57%。其 Val 成员不同，含现冻结 Test 录音，历史结果仅用于说明相机模型在该历史协议下达到过这个量级。 [历史小清单](camera-report.md) · [历史大清单](../../ARTIFACTS.md#workflow-local-artifacts)

## 已完成节点

原 Train 内整录音组第 10/20 轮 mAP 为 78.87/76.69%。第 20 轮燃烧弹的 121539 和 123500 分别是 42.08% 和 93.88%。121539 的 100 帧中 55 帧最高分错类，同一帧内合并所有预测类别仍没有 IoU≥.95 的候选。其它五条录音最高分类都正确，其中四条从第 10 轮到第 20 轮达到 IoU≥.95 的预测变少。 [原 Train 内整录音节点](camera-first-paired-1800/README.md)

首轮第 50 轮完成 11,250 步。固定 Val600 上总体 mAP 82.66%，炸弹、迫击炮和燃烧弹 86.04%、89.82%、72.11%。AP50/AP75/AP90/AP95 为 95.99/90.90/62.57/26.51%。燃烧弹的 121539 和 123500 分别是 44.61% 和 100.00%，且前者 47/100 帧最高分分类错误。现有成绩把差距定位到高 IoU 框及特定录音的分类混淆。 [首轮末轮原读数](camera-first-paired-1800/monitor_val_actual_raw_epoch050/metrics.json)

同录音分时段组第 10 轮 mAP 65.36%，AP50 100.00%，AP90 3.20%，AP95 0.17%。600 帧中有 55 帧能找到 IoU≥.90 的同类预测框，IoU≥.95 只有一帧。17 条前后段录音中，有两条的标注框纵向中心中位数相差 66.0、113.5 像素。这个阶段的主要损失集中在框的几何位置与尺度。该组与整录音组使用不同验证成员和 GPU，不能从数值顺序归因哪个划分更容易。 [分时段节点](camera-first-paired-temporal/README.md)

## 第 50 轮验收

四组相机训练均完成 11,250 步，以下为 seed 0 的 actual raw 末轮成绩，指标单位为 %。

| 权重 | 验证清单 | mAP | 炸弹 AP | 迫击炮 AP | 燃烧弹 AP | AP50 | AP75 | AP90 | AP95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 整录音留出 | 原 Val600 | 82.66 | 86.04 | 89.82 | 72.11 | 95.99 | 90.90 | 62.57 | 26.51 |
| 同录音分时段 | 分时段 Val600 | 73.37 | 81.79 | 58.58 | 79.74 | 99.98 | 89.28 | 24.16 | 1.30 |
| 整录音留出 | 共同 Val600 | 89.22 | 86.04 | 89.82 | 91.80 | 99.98 | 99.55 | 70.07 | 26.67 |
| 最大条件支持 | 共同 Val600 | 93.44 | 89.87 | 92.33 | 98.12 | 100.00 | 100.00 | 90.56 | 44.83 |
| 换入 300 对新帧 | 共同 Val600 | 93.28 | 89.23 | 92.86 | 97.76 | 100.00 | 100.00 | 89.68 | 45.71 |

在共同 Val600 上，最大条件支持组比首轮权重高 4.22 个百分点，AP90/AP95 高 20.49/18.16 点。首轮权重仅更换验证清单时，mAP 从 82.66% 变为 89.22%。同卡换入 300 对后，mAP 下降 0.15 点，AP95 提升 0.88 点。最高 mAP 距 95.80% 尚差 2.36 点，炸弹 AP 距 90% 尚差 0.13 点。首轮验收未通过，未进入换种子确认或此清单的声呐 A/B。 [首轮共同 Val 复算](camera-first-paired-matched/common-val-parent/monitor_val_actual_raw_epoch050/metrics.json) · [最大条件支持](camera-first-paired-matched/monitor_val_actual_raw_epoch050/metrics.json) · [300 对换帧](camera-first-paired-reextracted/monitor_val_actual_raw_epoch050/metrics.json) · [分时段末轮](camera-first-paired-temporal/train/monitor_val_actual_raw_epoch050/metrics.json)

共同 Val600 逐录音 mAP（%），其中 121124 替代原 Val600 中的 121539。

| 录音 | 整录音留出 | 最大条件支持 | 换入 300 对 |
| --- | ---: | ---: | ---: |
| 175506 | 85.23 | 89.48 | 92.68 |
| 181139 | 89.03 | 90.67 | 84.62 |
| 104749 | 95.10 | 96.01 | 95.61 |
| 105230 | 86.47 | 89.61 | 89.88 |
| 121124 | 82.50 | 96.41 | 95.75 |
| 123500 | 100.00 | 100.00 | 100.00 |
