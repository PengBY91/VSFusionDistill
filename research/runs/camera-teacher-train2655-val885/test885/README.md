# Train2655 相机教师 · Test885

2026-11-28 在 5090 D v2 测完 885 张相机图、13 条录音。用事前指定的第 50 轮 actual raw、640 等比补边、score 0.01、NMS 0.65 和 maxDets 100。完整覆盖校验通过，按原冻结 COCO 独立复算的总体 mAP 与远端一致。 [预登记](../../../experiment/plans/uxo-camera-teacher-test885.md) · [冻结指纹](freeze.json) · [完成证据](result/completion.json) · [逐图预测](result/predictions.json)

| 集合 | mAP@[.5:.95] | AP50 | AP75 | AP90 | AP95 |
|---|---:|---:|---:|---:|---:|
| Val885 | 89.53% | 100.00% | 98.77% | 83.54% | 20.13% |
| Test885 | 77.43% | 93.47% | 92.37% | 50.85% | 18.76% |

| 类别 | Test 样本数 | AP@[.5:.95] | AP50 | 相对 Val mAP 差值 |
|---|---:|---:|---:|---:|
| 炸弹 | 343 | 85.07% | 98.34% | −3.80 点 |
| 迫击炮 | 297 | 86.27% | 100.00% | −4.29 点 |
| 燃烧弹 | 245 | 60.95% | 82.06% | −28.22 点 |

燃烧弹飞越两条录音的 pooled AP 为 46.55%。其中 `125048` 的 AP 最低，为 38.89%。74 张里，34 张有同类且 IoU≥0.50 的预测，另外 40 张的重叠预测类别为炸弹。燃烧弹扫拍 `125924` 在 74 张上 AP50 为 100%，AP90 为 0，原冻结参考框下的高 IoU 定位是主要差距。炸弹扫拍 `173615` 的 AP 为 67.24%，AP50 为 98.02%，AP90 为 2.37%。 [逐类及 13 条录音](result/metrics.json) · [独立复算和匹配诊断](diagnostics.json)

Test 与 Train/Val 的录音、样本、相机文件和解码像素指纹均互斥。部分录音共享 GoPro 母片，结果适用于当前同场次录音留出。 [数据构成](../../../DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2/README.md)

补充复核了两条燃烧弹录音的训练覆盖、框宽高和历史同图同框读数，同时核查未用录音及分数对录音构成的敏感性。 [录音诊断](../../../experiment/archive/camera-test885-recording-audit/README.md)
