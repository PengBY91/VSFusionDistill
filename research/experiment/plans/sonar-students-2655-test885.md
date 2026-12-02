# Train2655 声呐 A/B 与冻结 Test885

2026-11-29，用户授权完成首轮剩余实验并以 Test885 判断。A 和 B 同在 RTX 5090 D v2，各用声呐 YOLOX-S、冻结 Train2655/Val885、COCO-S 初始化、相同 seed 0、采样顺序、640 等比缩放右下补边、batch 8、FP32、SGD 与既有学习率日程。每组 50 轮、16,600 步。A 只用声呐 GT，B 唯一增加普通同模态 KD。C 沿用已经完训的相机到声呐 CMOLD 学生，T 沿用声呐 YOLOX-M 教师。

B 冻结 T 的第 50 轮 actual raw，在学生本次检测输入上进行教师前向。三层 FPN 按同一网格位置逐点匹配，保留 GT 检测损失。依据 Aubard 等 [附录 A.3](https://arxiv.org/html/2403.09313#A3)，对原始框回归量用 MSE，学生 objectness logit 对教师 sigmoid 概率用 BCE，分类沿类别维用 KL。三项各乘 0.5，各自在每层的样本和网格上求均值，再取三层均值。作者代码提供三层输出与权重参考，其 objectness 分支把已 sigmoid 的学生值传给 BCEWithLogits，分类 softmax 沿张量最后一维执行。此处按论文定义以 logits 计算 BCE 并沿类别维求 KL，这两个实现决定在看 Test 前固定。训练流水是本地 M/S 与冻结数据适配。 [作者代码](https://github.com/remaro-network/KD-YOLOX-ViT/blob/e08ee2d3da45037fa74840a4d26132c6a2038c5f/yolox/models/yolo_head.py)

四组只取第 50 轮 actual raw，在同一 5090 用原冻结 6:2:2 的声呐 Test885 评价。先核对冻结成员、录音和声呐指纹互斥、权重与父 checkpoint 逐 tensor 一致，并在同一 Val885 复跑原配置，pooled 指标与末轮记录误差须小于 0.1 个百分点。Test885 每张推理一次，固定 640、score 0.01、NMS 0.65、maxDets 100，按原坐标 pooled COCOeval 报 mAP@[.5:.95]、AP50、AP75、AR@1/10/100、逐类和逐录音指标。已完训 T、C 可先评分，A、B 的配置和试验判据继续遵循同一预登记。四组权重身份、指标文件和逐图预测均留档。

A/B 先验证 COCO 初始化、完全相同的训练索引顺序、相同首批 GT 检测损失、满批和末批梯度。B 还需确认三路 KD 均参与反传、教师无可训练参数且不在学生检查点中。缺失权重、异常输入、非有限值、成员覆盖错误或 Val 复核不符时停止对应流程并保留产物。四组冻结评分完成后，以 B−A、C−A、C−B 的 Test885 mAP 差为首轮主结果。T 单列为教师参考。Transformer 留到第二轮。正增益才进入第二个 seed 的关键对照。声呐替换版需要额外验收其余 245 张的帧、框和配对身份，再安排补测。
