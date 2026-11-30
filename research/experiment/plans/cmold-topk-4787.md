# CMOLD 多候选蒸馏 · Train4787 / Val445

检验 CMOLD 算法 1 的多候选 objectness 排名蒸馏能给本地声呐带来多少收益。原文表 5 的纯声呐、常规 KD、ViT KD、CMOLD mAP 分别为 66.1%、67.1%、68.8%、79.7%。常规 KD 的教师与学生均用声呐。论文允许每张图使用不同的候选数量，Top-1 是示意。 [原文 PDF](../../ARTIFACTS.md#workflow-local-artifacts)

沿用已验收的 Train4787 / Val445，冻结 camera-only YOLOX-M seed 0 第 50 轮 actual raw 权重（Val445 mAP 96.57%）。两臂用同一 RTX 5060 Ti、YOLOX-S COCO backbone/neck、随机三类 head、seed 0、FP32、batch 8、无增广、50 轮（29,950 步）、原声呐可见回波框及原 SGD 余弦日程。

- A 为纯声呐检测监督。B 唯一训练改动为追加 CMOLD 两项损失。冻结教师仅参与 B 训练。
- 两端将三个 FPN 层各自合并，排除 padding。按 sigmoid objectness ≥ 0.10 保留候选，各自按分数降序（同分保持层和行列顺序），以每对图双端保留数的较小值 K 按排名配对。0.10 为本地预登记值，论文未披露候选阈值。K 无上限，K=0 的图保留检测监督并对 KD 贡献零。
- 每图分别在 K 项上取均值，再按实际批次平均。objectness 用 sigmoid 后的 MSE，分类用 T=2、T² 缩放的 KL(teacher‖student)，两项权重各 0.5。声呐框仍由其 GT 监督。训练记录候选数量与 K=0 比例，固定 Train 抽样记录最高响应的目标命中。
- 预检核验数据与教师哈希、无 KD 时相同声呐批次损失、纯声呐推理、多 K 与 K=0 行为、蒸馏梯度。数据或权重不符、非有限训练值、梯度或运行异常即停止并登记。
- 在第 10/20/30/40/50 轮保存 Val445 actual raw COCOeval。以第 50 轮 B−A pooled mAP@[.5:.95] 作为主结果，+2.0 点沿用既有项目量级目标。报告 AP50、AP75、AR@1/100、逐类和逐录音。评价限 Val445，保持 Test608 的历史记录。旧 Top-1 A/B 分属不同 GPU，仅提供历史参照。

[教师与固定划分](../../ARTIFACTS.md#workflow-local-artifacts) · [原声呐 A 配方](../../ARTIFACTS.md#workflow-local-artifacts) · [旧 Top-1 结果](../../runs/kd-clear/README.md)
