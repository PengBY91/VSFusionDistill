# 新划分同 5090 A/B 续训到第 50 轮

2026-11-24，用户授权两组在同一张 RTX 5090 D v2 并行。目的为判断第 10 轮的 Val1045 优势能否维持至第 50 轮。

- A 为无 KD 的声呐 YOLOX-S，B 增加清晰相机固定 Top-1 objectness / 分类 KD。使用两组各自第 10 轮完整检查点，恢复 actual raw、EMA、SGD 和 4,840 次更新的计数，再沿原 24,200 步 cosine 执行剩余 19,360 步。旧检查点记录 seed 0，未保存 RNG 流状态。检查续训 sampler 与前 10 轮一致，并预先计算后续各轮顺序。
- 沿用 Train3872、Val1045、冻结配对与现有标注、原 camera-M 教师、FP32、batch 8、主进程数据加载和确定性预处理。
- 固定第 20、30、40、50 轮纯声呐 actual raw Val1045。主判据为第 50 轮 B−A pooled mAP 的方向和幅度，并与第 10 轮比较，辅报 AP50、AP75、逐类和逐录音结果。保留完整指标，禁止按分数挑权重或使用 Test973。
- 任一组发现检查点、数据、学习率或样本顺序核验失败，或训练损失非有限，则停止该进程并保留日志。两组均达到第 50 轮、24,200 步且完成 Val 后汇总。

[前 10 轮](../../runs/recording-repartition-5890/early-ab/README.md) · [本次运行](../../runs/recording-repartition-5890/resume-ab/README.md)
