# 逐目标 2×2 宽高校正复算

k=3 和 k=10 均由同一份冻结预测计算未校正、M4、带截距的对角对照和 M8。每份结果保存拟合和评分帧数、匹配对数、参数、pooled 和逐类指标，以及逐录音 mAP。复算在本机运行，NumPy 2.5.4、pycocotools 2.0.11。五组输入均核对了预测、COCO GT、逐帧清单 SHA-256。 [协议、结果与更正](../../../../experiment/archive/recording-camera-diagnostics/per-object-aspect-reproduction.md)

| 评价 | 预测 | 推理完成记录 | 复算 |
|---|---|---|---|
| Val600 A | [预测](val600-a/predictions.json) | [完成记录](val600-a/inference-completion.json) | [指标](val600-a/calibration.json) |
| D622 A | [预测](../a-matched/dev-d622-oracle/predictions.json) | [完成记录](../a-matched/dev-d622-oracle/completion.json) | [指标](d622-a/calibration.json) |
| D622 B | [预测](d622-b/predictions.json) | [完成记录](d622-b/inference-completion.json) | [指标](d622-b/calibration.json) |
| D622 C | [预测](d622-c/predictions.json) | [完成记录](d622-c/inference-completion.json) | [指标](d622-c/calibration.json) |
| D622 D | [预测](d622-d/predictions.json) | [完成记录](d622-d/inference-completion.json) | [指标](d622-d/calibration.json) |

Val600 预测来自 5090 `camera-coverage/runs/val600-eval/pred-a/`，完成记录的 `source` 字段沿用了 D622 的文本，`processed_once=600` 和 GT、清单指纹与本地 Val600 一致。D622 B/C/D 来自相同远端根目录下各臂的 `dev-d622/`。 [Val600 GT](../../../../ARTIFACTS.md#workflow-local-artifacts) · [Val600 清单](../../../../ARTIFACTS.md#workflow-local-artifacts) · [D622 GT](../dev-d622/camera-dev-coco.json) · [D622 清单](../dev-d622/camera-dev-dataset.json)

从工作流根目录运行以下 PowerShell 命令。输出写入临时目录，存档结果可用于逐项对照。

```powershell
$run = 'runs/recording-paper-scale/camera-coverage-controlled'
$arm = "$run/box-calibration/val600-a"
python -B tools/baselines/per_recording_size_calibration.py `
  --pred "$arm/predictions.json" `
  --gt "$run/a-matched/data/camera-val-coco.json" `
  --rows "$run/a-matched/data/camera-val-dataset.json" `
  --output "$env:TEMP/uxo-val600-m8-reproduction.json" `
  --ks 3 10 --models identity scale4 diag22 mat22 --label Val600-A
```

D622 各臂使用上表的预测和共同的 `dev-d622/camera-dev-coco.json`、`dev-d622/camera-dev-dataset.json`，其余评分选项相同。

## 位置与排序复核

- [位置、去共享录音与十种标定起点](position-and-holdout.json) · [协议与结果](../../../../experiment/archive/recording-camera-diagnostics/position-and-holdout-check.md)
- [固定候选理想排序及短边对照](val600-score-order.json) · [协议与结果](../../../../experiment/archive/recording-camera-diagnostics/val600-score-order-check.md)
- [仅用标定帧估计 IoU 的排序](val600-calibrated-score.json) · [协议与结果](../../../../experiment/archive/recording-camera-diagnostics/val600-calibrated-score-order.md)

三份 JSON 已用同一脚本重新生成并逐字节核对。复跑使用新的输出路径。

```powershell
python -B tools/analysis/audit_camera_box_position.py --output "$env:TEMP/uxo-position-holdout-replay.json"
python -B tools/analysis/audit_camera_box_position.py --score-order-output "$env:TEMP/uxo-score-order-replay.json"
python -B tools/analysis/audit_camera_box_position.py --calibrated-score-output "$env:TEMP/uxo-calibrated-score-replay.json"
```
