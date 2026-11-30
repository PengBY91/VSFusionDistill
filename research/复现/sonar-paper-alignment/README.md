# Train2655 声呐检测与蒸馏的论文、代码及运行审计

2026-11-29。主审计对象为 RTX 5090 上的 Train2655/Val885 声呐 T/A/B/C 和镜像、多视图、融合教师组合。另回查容易混称为 CMHD 的 Train1800 历史实验。检查顺序为找准分数对应的运行、逐项对照论文、查部署和日志、独立复算 Val885、用冻结权重重放 Train2655 教师响应。

## 结论

1. **C 确实启用了 CMOLD 的主要蒸馏机制。** 实际训练按双端 objectness 对各图排序，取 K 的较小值，仅蒸馏 objectness 和类别分布，保留声呐真值检测损失，评估只走声呐分支。部署哈希、训练日志和独立梯度算例均支持。初始首批可因学生置信度不足得到零 KD，训练日志很快已有有效候选，原 C 后期约每图 9 对。
2. **当前实验有明确的论文协议差异。** CMOLD 原文表 2 是 200 轮。本轮 A/B/C/T 为 50 轮，复用了本地数据与训练配方。可见回波框、具体成员、检测损失归一化、相机 M 教师、0.10 候选阈值与 overall KD 权重都有本地选择或原文未披露项。CMHD 的 Ghost/CA 学生和网格门控损失当前队列根本没有执行。
3. **B 对 Aubard 的作者实现还有一处重要的权重差异。** 本地回归 KD 是独立的 0.5×MSE。作者代码先把 0.5×MSE 加入 IoU 分支，最后把该分支整体乘 5，因此实际回归 KD 系数为 2.5。两端的 objectness 输入和类别 softmax 维也不同。B 可用于本地同模态 KD 对照。
4. **镜像时能直接观察到教师软目标变差。** 同一声呐 M 在 2,655 张 Train 原图上的最高 objectness 候选均分类正确，镜像后 223 张类别错误。融合头净补回 11 张，仍有 212 张错误。F 的例行诊断沿用相机教师，不能观察到这一点。F 对相机亮度的软目标变化极小，现有单次训练读数无法把 F 多视图的下降归因于亮度本身。
5. **纯声呐胜负随指标、seed 与增强改变。** CMOLD 论文的显著优势在本地本轮没有重现。当前证据足以区分“蒸馏没跑”“运行机制与论文不同”和“同一方法一加就涨”三个问题，但不足以给 mAP 差值做唯一因果归因。

## 1. 对照的到底是哪一组

T 是纯声呐 YOLOX-M 教师。A 是纯声呐 YOLOX-S 学生。B 保持 A 的模型，训练时加入 T 的同网格三分支 KD。C 保持 A 的模型，训练时用配对相机 M 做排序式双分支 KD。F 保持 C 的学生和 KD 函数，把教师换成声呐 M 候选加相机修正的融合教师。A、B、C、F 的最终评估均只输入声呐。

下表为第 50 轮 actual raw，mAP 为 pooled COCO AP@[.5:.95]。Test885 只引用既有冻结结果。百分点差按未四舍五入的值计算。

| 组别 | Val885 seed 0 mAP | Val885 seed 0 AP75 | Val885 seed 1 mAP | 既有 Test885 seed 0 mAP | 既有 Test885 seed 0 AP75 |
|---|---:|---:|---:|---:|---:|
| T | 59.12% | 66.98% | — | 49.84% | 53.41% |
| A | 58.88% | 68.73% | 52.92% | 50.11% | 52.81% |
| B | 60.80% | 67.81% | 52.89% | 50.72% | 50.53% |
| C | 54.70% | 61.66% | 52.65% | 50.28% | 50.14% |
| A＋镜像 | 65.12% | 73.52% | 59.89% | — | — |
| B＋镜像 | 64.07% | 70.98% | — | — | — |
| C＋镜像 | 64.28% | 74.71% | 65.57% | — | — |
| C＋相机多视图 | 56.53% | 64.82% | 55.10% | — | — |
| C＋相机多视图＋镜像 | 65.11% | 78.27% | — | — | — |
| F | 58.46% | 67.19% | — | — | — |
| F＋相机多视图 | 59.32% | 66.23% | — | — | — |
| F＋镜像 | 66.42% | 81.78% | — | — | — |
| F＋相机多视图＋镜像 | 62.75% | 69.95% | — | — | — |

- 原图 Val885 的 C−A 为 −4.19、−0.27 点（seed 0、1）。同有镜像时，C−A 从 −0.84 点变为 +5.67 点。seed 0 的 C＋多视图＋镜像与 A＋镜像 mAP 相差 −0.008 点，AP75 高 4.76 点。seed 0 的 F＋镜像比 A＋镜像高 1.30 点，再加相机多视图降 3.67 点。表中 seed 1 仅列此次复算时已完成且已纳入比较的读数，其他组合随原队列执行。 [运行记录](../../runs/sonar-teacher-cmold-2655/combinations/README.md) · [独立复算证据](../../experiment/archive/sonar-2655-paper-code-audit/valuation-verification.json)
- 既有 Test885 上 C−A mAP +0.16、AP50 +6.07、AP75 −2.67、AR@1 −2.80 点，说明框或类别在宽松阈值下匹配得更多，高 IoU 和单检测召回退步。B−A mAP +0.61、AP50 +4.67、AP75 −2.27 点。加增强和 F 的各组无本次冻结 Test 对照。 [已冻结 Test885](../../runs/sonar-teacher-cmold-2655/test885/README.md)
- seed 0 原 C 在第 10、20、30、40、50 轮 Val mAP 为 39.82、50.14、52.09、55.15、54.70%。同轮原 A 为 55.85、59.00、55.22、59.17、58.88%。差距在前十轮尤大，后续缩小。50 轮已完成的局部曲线不足以外推 200 轮最终收益。 [原运行曲线与配置指纹](../../experiment/archive/sonar-2655-paper-code-audit/deployed-snapshot.json)

## 2. 论文结果和实验含义逐项核对

### CMOLD 原论文

IEEE Access §III-C / Algorithm 1 / 式 (10)–(19) 说明按各模态 objectness 独立排序、保留高置信候选、逐秩配对，K 取两端较小保留数。单预测是示例。objectness 用概率 MSE，类别用训练 logits 的温度 softmax 和 KL(teacher∥student)，乘温度平方。§IV 公布 T=2、两分支权重各 0.5。式 (24) 另有整体蒸馏系数 λ，所查正文和表 2 未给可核实的数值。相机框不参与跨模态回归。 [CMOLD 论文 PDF，印刷页 27345–27348](../../ARTIFACTS.md#workflow-local-artifacts) · [编号文本](../../ARTIFACTS.md#workflow-local-artifacts) · [作者课题组入口](https://rasspitu.github.io/publications/2026-01-01-cross-modality-object-level-knowledge-distillation-for-enhan/)

表 5 从纯声呐到普通 KD、ViT KD、CMOLD 的 mAP 为 **66.1、67.1、68.8、79.7%**，AP75 为 **76.4、76.6、77.1、82.8%**。CMOLD 相比纯声呐的 +13.6 mAP 点和 +6.4 AP75 点只能按论文自己的数据与模型比较读。表 6 的 objectness-only 为 79.4%，classification-only 为 77.1%，因此原论文中 objectness 单支已达到完整法的大部分增益。表 3 的 camera-only teacher 为 95.8% mAP，亦不能拿来与当前声呐学生直接相减。 [表 3–5 原页](../../ARTIFACTS.md#workflow-local-artifacts) · [论文表 6](../../ARTIFACTS.md#workflow-local-artifacts)

| 核对项 | 原论文证据 | 5090 当前实际行为与判断 |
|---|---|---|
| 双端位置 | §III-C 无像素级配准，按 objectness 排名 | C 把三层 FPN 的分类和 objectness 按位置同步展平，在各自有效画幅内筛选，再各排各的序，使用同一排序索引取对应类别向量。一帧的相机和声呐根本无需落同一网格。实现一致。 |
| 候选集 | 两端高置信预测，K 由两端候选数决定 | 本地为 pre-NMS、objectness sigmoid≥0.10、以网格中心排除填充区、稳定排序、无额外硬上限。原文未明确数值阈值、有效区/背景边界、NMS 前后与空样本归一化。不能从论文反推 0.10。 |
| 响应损失 | objectness 概率 MSE，温度 2，KL(teacher∥student)，温度平方，两项权重 0.5 | `cmold_responses` 一致。学生排序与阈值离散地决定入选，梯度从入选的 logits 回到学生。每图按 K 求均值再做 batch mean，K=0 的图贡献零，整体倍数为 1。batch 归约和整体倍数是本地实现约定。 |
| 硬检测损失 | 式 (21)–(23) 写为 objectness BCE 按总位置数归一化，框项写 1−IoU | 本地实装 MMDetection YOLOXHead。objectness 对所有网格 BCE 求和后按正样本数归一化，框用 5×(1−IoU²)，类别是 IoU 加权的正样本 BCE。差异相对论文书写明确，作者未公开训练头实现，不能判断其代码是否也用标准 YOLOX 默认。A/C 在本地共享这一套，改变了两套研究之间 KD 相对硬监督的有效比例。 |
| 师生架构 | §III-C 说共享 YOLOX 架构及输入分辨率。同模态基线 §IV-B 明写 M→S | C 采用 camera M→sonar S，同一检测头家族、相同 640 画布、不同骨干/颈部容量。论文未给足证据认证跨模态 camera 教师必为 M。CMHD §4.3 将原 CMOLD 解读为同构，并为其对照特意使用 S-Ghost→S-Ghost。 |
| 数据与标注 | §III-A 先人工框和初始声呐检测器，再用高置信伪标签扩充。§IV-A 约 4,700 对供训练加验证 | 本轮 Train+Val 为 3,540 对，32/11 条录音、三类比例不同，本地声呐为可见回波框。原文未公布等价的成员清单、伪标签最终成员或 complete test split。二维框定义和训练难度均可能不同。 |
| 训练与评估 | 表 2 明示 200 轮、batch 8、SGD、起止 LR 0.00125 / 0.0000625、momentum 0.9、WD 0.0005 | 本地名义 batch、SGD、起止 LR、动量和衰减一致。轮数为 50，每轮 332 步，无 warmup。按 iteration cosine、Nesterov、bias/BN 不衰减、梯度裁剪 35、COCO backbone/neck 初始化、actual raw、640 等比缩放右下补边。论文未给这些细节及固定输入数值。当前只可作 50 轮本地方法对照。 |

[表 2 原图](../../ARTIFACTS.md#workflow-local-artifacts) · [实际启动器](../../tools/baselines/run_sonar_teacher_cmold_2655.py) · [声呐模型配置生成](../../tools/baselines/run_compact_sonar_s_student.py) · [训练 LR hook](../../tools/baselines/scene_stratified_camera_runtime.py) · [当前 C 的候选及损失](../../tools/baselines/rank_kd_runtime.py) · [冻结配对版](../../DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2/README.md)

原研究仓的 `r2_cmold_yoloxs.py` 另有相机 S、0.30 候选阈值、每端最多保留 100 和占位教师路径。5090 当前 C 通过 `RankKDHook` 注入 loss，resolved config 不从这个 R2 配置启用内置 CMOLD。它是历史本地版本，里面对划分的旧注释不能代替论文披露。 [历史 R2 配置](../../ARTIFACTS.md#workflow-local-artifacts) · [早期 Top-1 和多候选区别](../../runs/cmold-topk-4787/README.md)

### B 对 Aubard 原论文与作者实现

Aubard 等附录 A.3 的三个基本函数分别是回归 MSE、objectness BCE、类别 KL。本地 B 用相同声呐张量前向声呐 M，确认两个 YOLOXHead 的 stride 与输出形状相同；每层按样本和网格取均值后三层等权。三层共 8,400 个位置，背景和补边网格都可能贡献稠密 KD。回归利用相同网格原始回归量。`torch.no_grad()` 只包教师，三个软损失参与学生反传。本地逐类 KL 在类别轴求和、没有额外温度。 [本地 B 实现](../../tools/baselines/sonar_response_kd_runtime.py) · [附录 A.3](https://arxiv.org/html/2403.09313#A3)

| 项目 | Aubard 固定提交 e08ee2d 的行为 | 当前 B 实现 |
|---|---|---|
| objectness | 学生、教师已 sigmoid 又把学生值交给 BCEWithLogits | 学生原始 logit 与教师 sigmoid 概率，符合 BCE 的概率公式 |
| classification | `[1,C,H,W]` 上沿 `dim=-1` 做 log_softmax / softmax，最后对元素作均值 | `dim=1` 沿类别轴，先求 C 维 KL 的和再在网格和样本求均值 |
| bbox KD | `loss_iou += 0.5 * MSE` 后 `loss = 5 * loss_iou + ...`，所以有效系数为 2.5 | `kd/loss_bbox = 0.5 * MSE` 直接与已加权的硬检测 loss 相加，有效系数为 0.5 |

本地旧预登记已经声明前两项选择。第三项的外层 `reg_weight=5` 是本次补查确认的额外差异。无需假设 CMOLD 作者照搬或修正了哪些细节，因其普通 KD 组具体实现无法从引用 [40] 唯一恢复。Aubard 本身是侧扫声呐墙面任务，原论文有些 KD 组减少视频误报同时 AP 或 AP50 降低，任务、教师规模和指标均与 UXO 对照不同。 [Aubard 作者代码](https://github.com/remaro-network/KD-YOLOX-ViT/blob/e08ee2d3da45037fa74840a4d26132c6a2038c5f/yolox/models/yolo_head.py) · [论文实验节](https://arxiv.org/html/2403.09313#S5) · [现有 B 预登记](../../experiment/plans/sonar-students-2655-test885.md)

### CMHD 原论文与历史 Grid 实验

CMHD §2 采用 frozen RGB YOLOX-M → CA backbone＋Ghost neck 学生。教师和学生按 FPN 层对应，通过插值处理分辨率差，使用教师联合置信度 `p_obj * max(p_cls) > 0.5` 的同位置掩码；objectness 用 BCE，classification 用 KL，两者按三层总有效点数归约，分别乘 0.5 / 0.1。框只用三维投影声呐 GT。§3 的 UXO† 固定 1,800/600/600 对、三类平衡、录音划分、640×640、50 轮。当前 A/B/C/F 的学生没有 CA/Ghost，C 是排名与 MSE，B 是同模态且三分支，F 是本地候选分数融合。与 CMHD 共有的 50 轮、YOLOX 家族和纯声呐推理不足以让任一组代表 CMHD。 [CMHD 原文 §2–4](https://www.mdpi.com/1424-8220/26/14/4340) · [本地 XML 索引](../../ARTIFACTS.md#workflow-local-artifacts)

CMHD 表 6 的纯声呐 S-Ghost 为 **77.0%**，作者在其协议下复现的 CMOLD 为 **75.3%**，完整 CMHD 为 **79.6%**。表 4 的 objectness-only 为 **79.8% mAP / 82.5% mAR**，完整法为 **79.6% / 82.6%**。这些是论文内就存在的反例，说明同数据和架构上增加一个 KD 分支也可能降低一个指标。 [CMHD 表 4 和表 6](https://www.mdpi.com/1424-8220/26/14/4340)

如果把前次 Train1800 也算进来，E4 `cmhd-grid` 明确有**整个训练未收到 KD**的机制问题。640 等比补边后，代码额外要求相机高置信网格处在声呐的有效区。20 轮累计 **324,000** 个相机置信点，进入 KD 为 **0**。E6 按两端有效区归一化后有 71,140 个点进入损失，E7 加本地声呐框约束后有 9,640 个点。它们只移植了门控和损失，未换 Ghost/CA 和投影框。原同网格 E4 的分数只能作无软监督的本地控制，不能用于论证 CMHD 下降。当前 Train2655 C 用 rank pairing，情况不同。 [历史门控分支代码](../../ARTIFACTS.md#workflow-local-artifacts) · [历史有效点和成绩](../../runs/recording-paper-scale/directions-1/training-report.md)

## 3. 排除跑错组、数据、损失和评估的检查

| 检查 | 结果与边界 |
|---|---|
| 从 5090 读取实际脚本 | T/C、A/B、组合三份启动器分别与自己的部署哈希对应，前两份与最新本地组合入口存在预期的阶段差异。`rank_kd_runtime.py`、B 的 loss 文件、镜像/多视图运行文件及对比所用模型源已比对字节。融合教师脚本的当前哈希与已登记修订一致，早期三个学生的配置指纹连带包含修订前融合教师脚本，但这些组均未用融合教师。 |
| 正常训练路径 | C/F 的 sidecar 在 `before_train_iter` 取出相机，冻结老师 `eval().requires_grad_(False)`。学生仍取自己的单次声呐训练前向，hook 捕获其 `YOLOXHead` 输出、附加损失。只有名中含 `loss` 的标量进入反传，候选计数用于日志。B 用同一张声呐输入。A 不装 KD hook。C/F 的教师和 student 由 sample ID 及 batch 顺序断言绑定。 |
| 模型与采样 | 同 seed A/B/C 及组合的学生 model、优化器、步数和初始化一致。原 C 预检同时构造 A loader，对照采样及首/尾批的声呐检测 loss。组合 seed 0 采样哈希一致，seed 1 自己一致。每轮尾批 7 张，50×332=16,600。随机性配置 `deterministic=False`，首轮同 seed 同 sampler 不等于全程位级确定。 |
| 数据血缘与输入 | 两端 Train2655 的 sample ID、录音、类别和文件哈希按清单核验，全量配对重放无错位。声呐 Train/Val 文件、样本 ID、录音与文件指纹互斥，32/11 条。共同 `scale_factor` 由图的原尺寸和有效缩放尺寸计算，图像右下 pad 114，模型使用 BGR 0–255 float。数据记录仍提示部分录音共用 GoPro 母片，配对 ID 核验也不等于逐帧物理同步测量。 |
| 合成独立对照 | 用一张 K=2 和一张 K=0 对照概率 MSE、KL 方向、温度平方及 batch 平均。K=0 的学生梯度为零，教师无梯度。三个相同教师视图平均等于一次，B 的 objectness 梯度符合 `sigmoid(student) − sigmoid(teacher)`，另乘组权重与归约比例。 |
| 实际参与率 | 原 C 初始化第一批真实学生候选 0、两 KD 为 0。MMDetection 检测头初始 objectness bias 的先验为 0.01，低于阈值。旧预检给学生 objectness logits 人为加 4，只用来验证反传。真实训练日志抽样每轮约 16 个窗口，原 C 首轮均值 K=8.30，末轮 K=9.00，报告的 active fraction 均为 1。首轮两条 KD loss 的日志均值为 0.1448、0.6490，末轮为 0.000293、0.001607。日志窗口不表示每步，也不能用 loss 读数替代梯度方向。 |
| 教师读取与权重身份 | camera M、声呐 M、F 权重与冻结状态 SHA256 一致。声呐和相机模型严格加载 epoch50 actual raw。训练周期的 Val hook 使用当时 live raw；导出时对照 EMA hook 的 live raw 与 live EMA，历史 Test885 的四组已核验父权重逐 tensor 和 Val 重跑。 |
| Val885 重评分 | 19 个已完训组使用存档预测和同一 885 张 / 885 GT 用 COCOeval 复算，12 项总体 AP/AR 与原输出的最大绝对误差为 0。个别模型在部分图上无高于阈值的输出，真值仍完整计入。纯声呐读取 `sonar_uncoupled`，score=0.01、NMS=0.65、max_per_img=100。pooled COCOeval 默认 AP/AR 与逐录音结果分别计算。 |

[部署、配置与日志](../../experiment/archive/sonar-2655-paper-code-audit/deployed-snapshot.json) · [源码核验和重放脚本](../../experiment/archive/sonar-2655-paper-code-audit/check_deployed.py) · [COCOeval 与梯度复算](../../experiment/archive/sonar-2655-paper-code-audit/valuation-verification.json) · [早期失败的 B 预检](../../runs/sonar-teacher-cmold-2655/students-preflight-7e22d9f4.json) · [融合教师预检修订](../../runs/sonar-teacher-cmold-2655/combinations/fusion-preflight-revision.json)

## 4. 镜像、多视图及 F 的问题定位

### 镜像链正确，镜像后的教师响应变弱

`SonarMirror` 在蒸馏之前运行。按 seed、epoch、sample ID 确定是否镜像，有效图宽内左右翻转，框的 x 坐标同步改为 `[W−x₂, W−x₁]`，保持纵向、pad、类别。首尾批已有二次镜像恢复检查，本次复用真实第一批样本与全量重放的镜像实现逐像素对照。B 直接读与学生一致的镜像输入。F 的声呐教师也看镜像图，但冻结声呐 M 和融合头拟合都来自原图训练口径。C 的相机教师看同一配对的未镜像相机图，rank pairing 只传响应，不传坐标。镜像是本地训练增强，保持原像素的有效区域和标注，并不等价于重新生成一次物理声呐成像。 [镜像、融合和多视图源代码](../../tools/baselines/sonar_2655_combinations_runtime.py) · [预登记](../../experiment/plans/sonar-2655-combinations.md)

以下为 **Train2655 全量冻结教师前向**，每列分母均为 2,655。框与各自输入模态的 GT 计算。Top-1 使用 objectness 首位，和 Val pooled AP 含义不同。

| 软目标版本 | Top-1 IoU≥.50 | Top-1 IoU≥.75 | Top-1 类别正确 | Top-1 类别正确且 IoU≥.50 |
|---|---:|---:|---:|---:|
| 相机 M，原图 | 2,655 | 2,654 | 2,655 | 2,655 |
| 声呐 M，原图 | 2,655 | 2,653 | 2,655 | 2,655 |
| F 教师，原图真配 | 2,655 | 2,653 | 2,655 | 2,655 |
| 声呐 M，声呐镜像 | 2,612 | 2,260 | 2,432 | 2,397 |
| F 教师，声呐镜像＋原相机真配 | 2,612 | 2,262 | 2,443 | 2,407 |

- 声呐 M 在镜像上的全部入选候选数由 23,914 变为 23,005，候选类别正确率由 100% 变为 91.69%。F 在镜像上仍约 91.68%。排名第一的 223 个类别错误净少了 11 个。B 在镜像时沿全部网格蒸馏，F 又从该教师候选传响应，两者确实会接触受镜像扰动的老师输出。该事实尚不能说明它占训练后 Val 差异的多少。 [全量重放结果](../../experiment/archive/sonar-2655-paper-code-audit/teachers-verification.json)
- 训练日志也记录到响应差异。seed 0 第 50 轮采样窗口里，F、F＋镜像、F＋多视图＋镜像的分类 KD loss 平均约为 0.00161、0.09441、0.09343。后两者的损失几乎相同，均显著高于只看原图的 F。这和镜像教师目标更难拟合相容，仍需梯度或匹配对照来验证与最终 AP 的因果关系。 [部署运行日志](../../experiment/archive/sonar-2655-paper-code-audit/deployed-snapshot.json)
- **日志覆盖有缺口。** `CombinationKD` 实际训练走 `targets_for_batch`，但其诊断继承 `RankKDHook.diagnose`，只调用原相机教师和学生的 `select_first`，没有计算 F 融合目标、亮度多视图或当前镜像日程的 teacher/student 各 rank IoU。F 旧诊断的 32/32 是相机命中。组合预检还会把学生 objectness logits 加 4，给 F 试跑时可用临时零残差头。两类记录分别证明原相机和梯度接口能运行，不能证明 F 的真实软目标正确率。 [组合 preflight](../../tools/baselines/sonar_2655_combinations_runtime.py) · [继承诊断](../../tools/baselines/rank_kd_runtime.py) · [F 临时头预检记录](../../runs/sonar-teacher-cmold-2655/combinations/README.md)

### 多视图在这份数据上几乎重复同一目标

相机多视图只调整有效区亮度 1/0.85/1.15。三次相机前向，各自筛选与排序，C/F 对每个视图和同一学生输出计算 loss，再取均值。检测损失只计算一次。全量相机探针中，0.85 / 1.15 倍令 Top-1 网格变化 **268 / 197** 张，类别变化均为 **0** 张。两视图相对原图的匹配 rank 平均 objectness 概率绝对差约 **0.00110 / 0.00049**。F 只接收每个相机视图的 Top-1 四维响应，三种亮度在原声呐或镜像声呐上都保持相同候选数与 Top-1 类别，匹配 rank 平均 objectness 概率绝对差低于 **0.000001**。三视图在这个模型上的新增语义信号很弱，现有读数不足以推断亮度增强对 Val 的独立收益。 [全量重放结果](../../experiment/archive/sonar-2655-paper-code-audit/teachers-verification.json) · [多视图损失实现](../../tools/baselines/sonar_2655_combinations_runtime.py)

### F 的融合头不能独立证明相机带来收益

融合头是一个 8→4 的线性 logit 残差，输入为每个声呐候选的 objectness 和三类概率、同一张相机的 Top-1 四维概率。相机信号对同一图的所有声呐候选相同。因此在候选都保留的条件下，相机对 objectness 增加的 logit 常数不会改变图内候选排序。它可以改变阈值通过和跨图排序，类别偏移可以改变 argmax。候选的框完全来自声呐 M，初始未保留的候选也进不来。融合头用声呐原图候选训练，IoU≥.50 阳性 **23,828/23,914（99.64%）**，只含 86 个阴性候选。Val 同候选无相机/真配/置换分别为 **59.03/59.06/58.85% mAP**。F 学生跑出的 +1.30 点包含冻结声呐教师、FusionHead 校准和响应 KD，不能通过 F−A 识别相机独立贡献。 [融合头训练源码](../../tools/baselines/train_sonar_2655_fusion_teacher.py) · [融合教师评分](../../runs/sonar-teacher-cmold-2655/combinations/fusion-teacher/summary.json)

另一个双端后融合结果来自既有 A/B/C 存档，对类别与相机高置信 Top-1 不同的声呐候选只降低分数。它在推理需要两端，和纯声呐学生的运行不是同一种比较。对 C 的 +0.89 点只能说明这条既定分数规则在 Val885 上起作用。 [后融合实现](../../tools/analysis/evaluate_sonar_2655_pair_fusion.py) · [后融合与置换读数](../../runs/sonar-teacher-cmold-2655/combinations/paired-score-fusion/summary.json)

## 5. 若继续排除因果，最小的对照是什么

1. 要核实 **CMOLD 核心是否起作用**，保留 A/C 已审计的数据和评估接口。先补 C 的 objectness-only 与 classification-only 对照，记录真实前几步以及按类别、录音分组的 K、候选定位和硬/软梯度。然后固定相同教师、输入和损失，事前规定 A/C 的 200 轮公平对照。论文未公开的数据、阈值和权重在计划中保留本地选择标签。任何后续参数对照使用 Train/Val。
2. 要核实 **B 的实现差异**，以本地已验证 B 为对照，先只改变有效 bbox KD 系数 0.5→2.5。作者代码中类别轴和双 sigmoid 是两个独立差异，若做忠实代码对照需单列并明确该复刻的使用目的，避免把各种变化归给一个标题。
3. 要核实 **F 中的相机作用**，以同一声呐 M、同样镜像、同样排序和损失训练，固定声呐候选后只比较关闭相机响应与真配相机响应。先让例行日志报告实际 F 的软目标并标记镜像，再单独控制声呐教师镜像鲁棒性。这样能分清老师在镜像下出错与相机能否补偿。
4. 要对 **CMHD** 做论文级比较，需要它的 Ghost/CA 结构、网格化门控与标签协议，以及有有效网格的中间数据报告。优先获取投影标签或明确使用本地可见回波框的适配，并把无蒸馏学生与 RGB 教师的版本分开核验。E4 的空掩码必须在预检即显式报出。

本轮交付针对代码和实验含义。仅额外前向了训练样本，Val 用存档预测重新评分，Test885 仅引用已有汇总。原研究仓和现有训练队列维持当时状态，无新训练更新。组合 seed 1 在审计期间仍有队列工作。CMOLD 依据为正式 PDF 和作者网页，CMHD 为发表版 XML，Aubard 为源 LaTeX 和固定 GitHub 提交。没有取得 CMOLD 作者级代码和完整数据协议，因此论文中未披露的决策仍是未决项。 [审计证据及访问范围](../../experiment/archive/sonar-2655-paper-code-audit/README.md)
