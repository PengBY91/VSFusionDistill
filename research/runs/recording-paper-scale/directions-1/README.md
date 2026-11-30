# Train1800 复现差距小实验

2026-11-25。使用均匀组 34 条录音、1,800 对、每类 600。固定原 Val1045、嵌套 Val600 与 COCOeval，声呐模型推理只输入声呐。本轮不重新选录音、描框或测 Test。

[事前方案](../../../experiment/plans/recording-paper-scale-directions.md) · [归一化网格方案](../../../experiment/plans/recording-paper-scale-normalized-grid.md) · [框内掩码方案](../../../experiment/plans/recording-paper-scale-normalized-gt-grid.md) · [监督重复方案](../../../experiment/plans/recording-paper-scale-supervised-repeat.md)

## 已核对的诊断

- 对同一固定 Val 存档预测，Train1800 第 20 轮仅首框 mAP 为 60.93%。借用 GT 改类别为 62.06%；对类别正确且 IoU≥.50 的首框借用 GT 框，为 96.71%。该数只反映反事实敏感度。 [定位反事实](localization-probe.md)
- 原 640 等比缩放并在右下补边后，1,800 个相机训练 GT 中心都在声呐有效画面之外。按两端有效宽高归一化后，487 个落入声呐框。 [逐录音计数](input-coordinates.json)
- E4 原坐标的相机教师每轮有 16,200 个置信点，两端有效坐标交集中的点为零。E6 归一化后每轮 3,557 个点进入损失，其中 482 个在声呐 GT 内。E7 进一步约束损失只使用这 482 个点。
- 论文数据可用性段给出原始 UXO 发布地址，三维投影声呐标注可向通信作者申请。论文的学生为带 CA 的 YOLOX-S-Ghost。本轮沿用可见回波框和原 YOLOX-S，只移植其置信门控和损失。 [CMHD 原文](https://www.mdpi.com/1424-8220/26/14/4340)

## 运行产物

此目录为首批 E1–E4 及汇总。E6、E7、E8 的独立运行目录分别是 `directions-2`、`directions-3`、`directions-4`。程序、计划、日志、解析配置、步骤及权重身份随各组保存。 [运行与复算代码](../../../ARTIFACTS.md#workflow-local-artifacts)

## 完成结果

七组按固定步数完成，日志、配置、检查点 SHA-256 和存档预测已核对。原配方、定位权重、镜像采用相同第 20 轮父检查点。镜像 mAP 增加 1.28 点、AP75 增加 6.13 点，AP90 下降 3.21 点。镜像组在 9,000 次训练图访问里应用 4,505 次。

门控组使用统一的解码前 sigmoid 置信阈值和同一冻结教师。两种有非零 KD 的坐标设置均低于纯监督重复。归一化框内掩码进一步压缩有效位置，还改变了每批所用位置的分布和分母。两次纯监督的模型、数据加载、优化器、训练日程、随机性设置、训练与检查点 hook、测试管线、环境配置相同，固定 seed 0，PyTorch deterministic=False，末轮仍相差 3.97 点。

镜像和 EMA 的改善来自单个起点和单个训练种子。本轮保留镜像候选；框权重 10 和三种门控结果保留为诊断证据。两份 Val 为同一开发池。 [结果表](training-report.md) · [逐类逐录音与权重身份](training-report.json)
