# 新划分 A/B 前 10 轮对照

2026-11-24。已完成，见[运行记录](../../runs/recording-repartition-5890/early-ab/README.md)。目的为判断分类与定位的差异何时出现，以及首框 KD 响应接近之前是否存在明显梯度冲突。

- 对照使用同一台 RTX 5090 D v2，A 为无 KD 的声呐 YOLOX-S，B 只增加现有清晰相机 Top‑1 KD。两组从相同 COCO 初始化和 seed 0 起步，batch 8，FP32，无增广，核验全部 10 轮 sampler 顺序一致。
- 训练只用冻结 Train 3,872 对，各 4,840 次更新。沿用原 24,200 步 cosine 的前 4,840 步。B 使用同一冻结 camera-M actual raw。试验不使用 Test973。
- 固定第 1、3、5、10 轮记录 actual raw Val1045 的 pooled mAP、AP50、AP75、逐类和逐录音读数、最高分框类别正确率以及任意类别候选的 IoU≥.75 帧数。按计划节点呈现全部结果，不按 AP 选 checkpoint。固定第 0、1、3、5、10 轮采集 B 原训练 32 对首框响应和前次固定 8 个 batch 的梯度。恢复诊断更改的 BN buffer，探针无 optimizer step。
- 若首框类别改善且 IoU≥.75 帧数下降在两个连续观察点同时成立，记录该取舍最早的观察点。分类 KD 与 bbox 梯度同时满足 cosine≤−.20、范数比≥10% 的 batch 达半数时，记录为早期冲突线索。读数只用于后续假设筛选，当前 seed 0。
- 身份或顺序不一致、非有限 loss、验证范围错误即停止。两组结束于 10 轮。结论限于前 10 轮的训练轨迹。

执行更正。A 首次运行在第 1 轮因 WSL 数据加载 worker 间的 PyTorch 文件描述符共享失败而停止。保留失败产物，两组训练和 Val 加载均改为主进程，沿用已登记的确定性预处理、batch 和 sampler，从第 0 轮重启。
