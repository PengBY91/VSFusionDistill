# UXO camera-only teacher · Train2655 / Val885

2026-11-28，用户授权先训练 6:2:2 配对版的相机教师。此轮只改变输入成员，沿用既有 YOLOX-M camera-only 教师配方。Train2655 的 32 条录音与 Val885 的 11 条录音互斥。两集合的部分录音共享 GoPro 母片，成绩按同场次录音留出解释。Test885 留给独立的评价授权。

- 使用 5090 D v2、seed 0、50 轮、batch 8、每轮 332 步（末批 7 张），共 16,600 次更新。采用 COCO-M backbone/neck 起点与新三类检测头，640 等比缩放并右下补边。沿用无增广和无 warmup 的全程余弦学习率，首末步为 0.00125 / 0.0000625。
- 预检核对 3,540 张相机图、COCO 框、末批和纯相机前向/反传。数据身份、设备、checkpoint 指纹或读数异常时停止并保存证据。固定第 50 轮 actual raw 为主权重，完整 checkpoint 保留 EMA 和训练状态。每 10 轮在全量 Val885 按原像素框报告 pooled COCOeval、逐类、逐录音和 AP90/AP95。沿用 score 0.01、NMS 0.65、maxDets 100。
- 完成条件为第 50 轮和 16,600 次更新、有效的末轮 raw 和 checkpoint、全量 Val885 评分及本地留档。既有教师只作配方参照，跨划分成绩不直接比较。
