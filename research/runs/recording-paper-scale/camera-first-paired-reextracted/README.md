# Train1800 / 300 对原录音换帧

5090 D v2 在最大条件支持组未过门槛后完成 50 轮、11,250 步。两组每条录音的 Train 配额、每类的 600 对、完整 Val600 以及优化步数一致。300 对新帧逐条核对发布 SD 视频、ARIS 原始像素、原发布相机框与已用帧身份。新相机帧从原发布 SD 片段解码为 PNG。新声呐框根据本录音相邻既有框插值，只供训练候选。 [部署](deployment.json) · [训练状态](train-status.json) · [清单与血缘](../../../ARTIFACTS.md#workflow-local-artifacts)

末轮 actual raw 在共同 Val600 的 mAP 为 93.28%，三类 AP 为 89.23%、92.86%、97.76%，AP90/AP95 为 89.68%/45.71%。相对最大条件支持组，mAP 下降 0.15 点，AP95 提升 0.88 点。总体和炸弹均未达到验收门槛。 [末轮](monitor_val_actual_raw_epoch050/metrics.json)
