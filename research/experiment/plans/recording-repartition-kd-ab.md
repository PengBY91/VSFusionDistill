# 新录音/时间块划分：camera-M 教师与 A/B 同条件重训

日期：2026-11-24。状态：**已执行完成**。A、camera-M 教师和 B 均按本预登记完成 50 轮；Val1045 与 Test973 结果见 `experiment/results.md` 和 `runs/recording-repartition-5890/evaluation/`。依据：`recording-repartition/freeze.json`、`experiment/evaluation.md` 和上一轮交接。本文不是 CMOLD 论文训练协议的声明。

## 目的

在冻结的 Train 3,872 / Val 1,045 / Test 973 双端配对数据上，先训练符合新划分的 camera-only YOLOX-M 教师，再以相同声呐学生条件比较：

- **A**：sonar-only YOLOX-S，无 KD。
- **B**：相同 sonar-only YOLOX-S，加上清晰 camera-M→sonar-S 的固定 objectness Top-1 KD。

回答 B 相比 A 在 pooled、逐类、逐录音，特别是 mortar_shell 定位指标上的差异。之后才决定是否预登记 objectness-only 消融；本轮不启动 C（模糊教师）或消融。

按用户要求将新 A/B 放到现有看板，新增运行卡片并保留旧 A/B/C 历史；只读监控不操作训练。

## 数据与不可比边界

唯一数据源为 `DataSet/paired_scene_coverage_compact/recording-repartition/`。六份 COCO 和 `freeze.json` 的 SHA-256 必须在准备阶段匹配；Train/Val 复制到本轮独立运行目录。Test 只在 A/B 均完成、raw 第 50 轮权重与 Val 指标固定后评价。

训练只输入对应模态：teacher=camera，A=sonar，B=sonar 加 frozen teacher 的 camera。两端 sample、recording、类别一一对应，逐图解码、框边界与文件 SHA 验证。新增 11 条录音/50 对为助理目视标注、尚无专家复核。

完整 GoPro 母片跨集合，因此新 Test 是**同场次开发对照**，不是独立场次或 untouched blind test。旧 4,787/445/608 的 A/B/C 分数仅历史，不与新读数拼成同次实验。单 seed、单 GPU 结果不提供训练随机性的误差范围。

## 唯一改动与对照

算法上的唯一改动因素是 KD；但按用户随后指定的设备安排，A 与 B 实际运行在不同 GPU（见下），因此本轮不是可识别单变量因果效应的对照。A/B 均为 COCO-S backbone/neck 初始化、随机三类 head；seed 0、batch 8、50 轮、FP32、无增广、640 keep-ratio、右下 114 padding。SGD lr=0.00125、momentum=0.9、Nesterov、weight_decay=0.0005、grad clip=35；全程无 warmup cosine 到 0.0000625；EMA 保持但只选 actual raw 第 50 轮。尾批为 0：3,872/8=484 整除，总 24,200 updates。

camera-M 先在新 Train 独立训练 50 轮，COCO-M backbone/neck、随机三类 head，其他优化配方相同；不使用旧 4,787 划分 teacher。M 初始化来自本工作区历史部署包 `DataSet/archive/compact_camera_m_5090_deployment/compact_camera_m_teacher.tar` 的单一文件，SHA-256=`eaab1cad97fa5f3b404db01e75e7cd7931b6d81a21b4c0fbee7be4eefea11488`。这是历史 YOLOX 作者 COCO 权重转换版，不冒称 OpenMMLab M 发布权重。

B 使用已验证公式：师生各自跨三个 FPN、有效图像区内 objectness 唯一 Top-1；`L_total=L_sonar_detection+0.5*L_obj+0.5*T^2*L_cls`，T=2。obj 为 sigmoid 响应 MSE，cls 为 softmax KL；无模糊。teacher 冻结、eval，不进学生 EMA 或优化器；推理只输入 sonar。Top-1 是本地实现，不写成 CMOLD 完整 KD。

设备（2026-11-24 用户指定更新）：**A 在本机 WSL Ubuntu-22.04、NVIDIA GeForce RTX 5060 Ti；camera-M 教师和 B 在 5090、NVIDIA GeForce RTX 5090 D v2**。本机 A 使用 `/home/ty/mycode/VSFusionDistill/.venv-gpu/bin/python`，torch 2.7.1+cu128；远端沿用已有 5090 Python/MMDetection 环境并单独记录版本。除指定 GPU、Python 部署路径与随教师而来的冻结参数外，A/B 使用同一数据、初始化、seed 0、batch 8、50 轮及训练配方。GPU/环境不同因此不是“统一 GPU”的纯 KD 因果对照；B−A 必须连同该限制报告，不得偷换设备或自动减小 batch。原研究仓库仅作只读代码/config 来源，禁用字节码写入。

## 准入、核验、停止条件

1. 准备全部 Train/Val 双端副本；验证 COCO 哈希、样本对齐、图像解码、框、类序、跨集合 sample/recording/精确图像哈希无重叠。不据结果调整数据。
2. 分别完成 teacher、A、B 独立 preflight，训练前核验 COCO strict 初始化、484 batches、loss/梯度有限、raw/EMA 身份、LR 首末点。
3. A/B 额外核验相同 sampler 顺序与学生初始张量；B 的原始 detection loss 与同 batch A 逐分量精确相等、KD 公式/梯度正确、padding mask、跨位置 Top-1、teacher 参数/BN 不变、纯声呐推理。
4. 每 10 轮仅监测 Val actual raw；不据其选权重。完成标志为 50 轮、24,200 updates、有限 loss 和可严格恢复的 raw 第 50 轮。任一身份、哈希、设备、batch、NaN/Inf 或完整性断言失败即停止，保留失败记录；不得续跑冒充同一次完整训练。
5. A/B raw 第 50 轮和 Val 结果固定后才运行 Val/Test 独立复算。固定 score=0.01、NMS=0.65、maxDets=100；报告 pooled mAP@[.5:.95]、AP50、AP75、AR1/AR100，逐类与逐录音 AP/AP50/AP75，及 B−A 的百分点差。逐录音不过平均冒充 pooled。
6. 比较 mortar_shell 的 AP75 和四条 Test 录音差异，不能把相关差异单独归因为 KD 的训练侧成因。需要因果分离时另写单变量实验。

## 交付与后续

保存 resolved config、数据/源码/初始化/权重哈希、preflight、训练日志、Val/Test predictions 和 COCOeval 输出；在 `experiment/results.md` 追加新结果，不覆盖历史。完成本轮 A/B 后，依据 mortar 定位、逐录音一致性和 KD 响应诊断决定是否提出 objectness-only 单变量预登记，不自动扩展训练矩阵。

## 执行后结论

- Val1045：A/B mAP 59.05%/60.58%，B−A +1.52 pp；AP50 +8.75 pp，AP75 −0.72 pp。逐类 B−A：炸弹 +0.96、迫击炮 +8.32、燃烧弹 −4.73 pp。
- Test973（A/B completed 且 Val 冻结后读取）：A/B mAP 56.01%/53.80%，B−A −2.21 pp；AP50 −0.68 pp，AP75 −0.32 pp。逐类 B−A：炸弹 −1.63、迫击炮 −4.19、燃烧弹 −0.83 pp。Val 的 B 增益未迁移到 Test。
- 本轮按用户指定在不同 GPU 上训练 A/B，故 B−A 是设备、部署与 KD 的联合差异；没有满足“统一 GPU 的纯 KD 因果对照”，不能把差值单独归因给 KD。
- **objectness-only 消融本轮不启动**。在现有设备混淆下再加一个 KD 变体，只会增加同类的不可归因读数。若下一轮要验证 KD 机制，应先在相同 GPU 上重训 A/B，或先设计可测的硬件差异校准；在此之前不扩展训练矩阵。
- Test 仅是同场次开发对照，完整 GoPro 母片仍跨角色；本轮不据此宣称跨场次泛化。原研究目录保持只读。
