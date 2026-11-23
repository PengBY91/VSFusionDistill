# 相机到前视声呐的蒸馏计划

2026-11-23。候选筛选和对照设计已完成，蒸馏尚未训练或评价。

使用现有声光配对和两端标注。冻结教师采用相机 YOLOX-M 第 50 轮 actual raw，学生采用纯声呐 YOLOX-S。训练保留原声呐检测监督，部署只使用声呐图像。[基线结果](../BASELINES.md) · [冻结划分](../DATASETS.md)

| 候选 | 拟传递的信号 |
|---|---|
| 同目标区域的类别响应 | 在两端各自的目标框内抽取并汇总分类响应，再按类别比较。 |
| 目标区域特征 | 在两端各自的目标框内池化特征，以训练期投影匹配教师与学生的对象向量。 |
| 类别原型关系 | 分别在两种模态的特征空间建立类别原型，比较同一对象到各类原型的相似度。 |
| 正样本数量（备选） | 相机提供每个对象的正样本数量，声呐仍按自己的分配代价选择位置。实际分配值待提取。 |

先在 Train 核验教师信号的可用覆盖率和类内变化，再以匹配训练配方的纯声呐 YOLOX-S 为无 KD 对照。各蒸馏组固定配对、学生初始化、声呐监督和训练预算，每组单独评估一种教师信号或损失。原型方案另设纯声呐原型监督和同类平均教师目标，检验收益是否来自逐对象信号。候选在 Val445 比较，报告 pooled mAP@[.5:.95]、逐类 AP 和逐录音差异。Test608 在方案和规则冻结后使用，结论受已有开发使用与共同母片约束。[测评协议](evaluation.md)

CMOLD 和 CMHD 提供直接的声光蒸馏参照。类别原型关系已有 CorrKD 和检测器蒸馏先例，在这里作为待验证的迁移候选。[CMOLD](https://doi.org/10.1109/ACCESS.2026.3666096) · [CMHD](https://www.mdpi.com/1424-8220/26/14/4340) · [CorrKD](https://openaccess.thecvf.com/content/CVPR2024/papers/Li_Correlation-Decoupled_Knowledge_Distillation_for_Multimodal_Sentiment_Analysis_with_Incomplete_Modalities_CVPR_2024_paper.pdf) · [检测器原型蒸馏](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136690415.pdf)
