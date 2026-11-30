# Train1800 / 分时段 Val600

本地 5060 Ti 已完成原模型 batch 8、原始坐标的预检并启动。同录音 Train 帧在 Val 帧之前至少 2 秒、60 个 GoPro SD 帧。短录音可仅进入 Train。验证用于量化同录音覆盖效应。 [清单](../../../ARTIFACTS.md#workflow-local-artifacts) · [运行状态](train/status.json) · [预检](preflight/status.json) · [运行源码快照](runner-source.py)

第 10 轮 2,250 步，mAP 65.36%，AP50/AP75/AP90/AP95 为 100.00/85.81/3.20/0.17%。600 帧最高分预测类别均正确。按同类最高 IoU 的预测计数，IoU≥.75/.90/.95 分别是 543/55/1 帧。在两条录音中，前后段发布框的纵向中心中位数分别相差 66.0 和 113.5 像素。验证后段在部分录音有明显位置和尺度变化。记录该节点的几何难度，继续训练到固定末轮。 [原分数](train/monitor_val_actual_raw_epoch010/metrics.json) · [逐录音预测复算](train/monitor_val_actual_raw_epoch010/per-recording-iou.json)

第 50 轮完成 11,250 步，分时段 Val600 的 actual raw mAP 为 73.37%，炸弹、迫击炮、燃烧弹 AP 为 81.79%、58.58%、79.74%，AP50/AP75/AP90/AP95 为 99.98%/89.28%/24.16%/1.30%。 [末轮](train/monitor_val_actual_raw_epoch050/metrics.json) · [AP90/AP95](train/monitor_val_actual_raw_epoch050/high-iou.json)
