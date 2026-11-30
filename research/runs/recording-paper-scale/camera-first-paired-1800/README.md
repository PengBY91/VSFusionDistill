# Camera-only YOLOX-M 的论文量级验收

先用这份固定的 1,800/600 双端配对候选训练标准相机 YOLOX-M。从 COCO 权重初始化，采用 640 等比补边，seed 0，batch 8。第 10、20、50 轮复算候选 Val600。首轮相机验收按总体 mAP@[.5:.95] ≥95.80% 且三类 AP 均 ≥90%。通过后换种子验证。候选 Val600 源自原 Train3872，保持原 Val1045 作既定开发对照。 [候选与采集条件](../../../ARTIFACTS.md#workflow-local-artifacts) · [验收协议](../../../experiment/plans/camera-first-paired-distribution.md) · [训练入口](../../../tools/baselines/run_camera_first_distribution.py)

旧固定 Val1045 的 Train1800 相机最好为 84.33%，本次需要先实测新候选。旧 Train4787/Val445 读数属于当时的大训练清单，且旧 Val445 有 30 张归入当前 Test。 [旧相机对照](../camera-report.md) · [旧 Val445](../../../ARTIFACTS.md#workflow-local-artifacts)

首轮已在 5090 D v2 启动。2,400 张相机文件通过指纹校验，三类 Train/Val 批次、COCO 初始化、坐标往返、推理及 actual raw/EMA 保存身份预检通过。 [部署](deployment.json) · [预检快照](preflight-status.json) · [训练状态快照](train-status.json)

| 轮次 | 训练步数 | mAP | AP50 | AP75 | AP90 | AP95 | 炸弹 | 迫击炮 | 燃烧弹 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 2,250 | 78.87 | 96.66 | 87.65 | 53.64 | 12.82 | 84.20 | 85.42 | 66.99 |
| 20 | 4,500 | 76.69 | 95.47 | 91.08 | 38.78 | 7.14 | 77.63 | 84.23 | 68.22 |
| 50 | 11,250 | 82.66 | 95.99 | 90.90 | 62.57 | 26.51 | 86.04 | 89.82 | 72.11 |

第 20 轮两条燃烧弹录音的 AP 分别为 121539 的 42.08% 和 123500 的 93.88%。121539 的 100 帧有 55 帧最高分错类，允许任意预测类别仍只有 77 帧有 IoU≥.75 的框，没有达到 IoU≥.95 的框。另五条录音最高分预测类别都正确，其中四条同样存在 AP95 匹配减少。 [第 10 轮原始指标](monitor_val_actual_raw_epoch010/metrics.json) · [第 20 轮原始指标](monitor_val_actual_raw_epoch020/metrics.json) · [逐录音框与分类分解](monitor_val_actual_raw_epoch020/per-recording-iou.json)

第 50 轮在 09:37 完成。三类和总体均未通过门槛。燃烧弹录音 121539 和 123500 的 AP 为 44.61% 和 100.00%。121539 仍有 47/100 帧最高分错类，且所有候选框里没有 IoU≥.95 的框。123500 的 100 帧均有同类框达到该阈值。在其余四条录音中，最高分预测均正确，高 IoU 匹配仍有差距。末轮存档保留 actual raw 及双身份父检查点的哈希。 [末轮指标](monitor_val_actual_raw_epoch050/metrics.json) · [末轮逐录音](monitor_val_actual_raw_epoch050/per-recording-iou.json) · [权重身份](train-status.json)
