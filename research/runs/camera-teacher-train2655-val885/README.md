# YOLOX-M camera-only teacher · Train2655 / Val885

使用 6:2:2 配对版的相机图，Train 为 2,655 张，Val 为 885 张。训练按 50 轮、每轮 332 步，使用 RTX 5090 D v2、COCO-M backbone/neck 起点、seed 0、batch 8 和 640 等比补边。第 50 轮 actual raw 为主权重，每 10 轮在全量 Val885 记录总体、逐类、逐录音结果和 AP90/AP95。 [数据](../../DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2/README.md) · [预登记](../../experiment/plans/uxo-camera-teacher-2655-885.md)

5090 已通过双端身份来源、相机单端前向/反传、末批 7 张和 raw/EMA 权重预检。运行在 `/root/wzl/camera-teacher-train2655-val885`，使用 `/usr/bin/python3` 和 `/root/wzl/envs/site-packages`。训练包只包含 Train/Val 相机图和对应标注。 [部署清单](deployment.json) · [GPU 预检](preflight/status.json)

## 完成结果

2026-11-28 22:08（北京时间）完成 50 轮、16,600 步。以下为同一冻结 Val885 上每 10 轮的 actual raw 指标，单位为 %。 [运行状态](train/status.json) · [实际配置](train/resolved_config.py)

| 轮次 | mAP@[.5:.95] | AP50 | AP75 | AP90 | AP95 |
|---:|---:|---:|---:|---:|---:|
| 10 | 82.71 | 99.99 | 97.86 | 48.25 | 0.50 |
| 20 | 86.06 | 100.00 | 99.53 | 65.61 | 5.27 |
| 30 | 88.76 | 100.00 | 99.38 | 79.51 | 16.07 |
| 40 | 89.70 | 100.00 | 98.61 | 85.16 | 20.90 |
| 50 | 89.53 | 100.00 | 98.77 | 83.54 | 20.13 |

第 50 轮固定主权重的三类 AP 分别为炸弹 88.87%、迫击炮 90.56%、燃烧弹 89.17%。最低录音 `155609` 为 81.25%，属于贴底椭圆场景。第 40 轮总体 mAP 比末轮高 0.16 个百分点。末轮回收了已校验 SHA-256 的 actual raw 与包含 EMA 和优化器状态的完整 checkpoint。 [末轮逐类和逐录音](train/monitor_val_actual_raw_epoch050/metrics.json) · [预测](train/monitor_val_actual_raw_epoch050/predictions.json) · [末轮 actual raw](../../ARTIFACTS.md#workflow-local-artifacts) · [完整 checkpoint](../../ARTIFACTS.md#workflow-local-artifacts)

## Test885

同一末轮 actual raw 的 Test885 mAP 为 **77.43%**，AP50 93.47%，AP75 92.37%。燃烧弹降幅最大，AP 为 60.95%。 [完整测试与逐录音诊断](test885/README.md)

五条相机候选的跨类替换诊断已完成。20 个预定对照的最高 mAP 为 87.17%，对应燃烧弹从 245 张降至 97 张。 [相机端诊断](camera-cross-class-replacement/README.md)

三至五条替换另评 120 组，其中换四条最高为 92.09%，燃烧弹剩 75 张、1 条录音。 [多条替换结果](camera-more-recording-replacements/README.md)
