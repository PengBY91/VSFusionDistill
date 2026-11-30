# 测评协议记录

## 2026-11-30 · 迫击炮 `110049` 录音留出

固定 `110049` 的 54 对作开发留出，双端训练只用其余 2,601 对，原 Val885 仅监测。相机教师和六份学生都从 COCO 初始化。比较同 seed 的 A＋镜像、C objectness-only＋镜像和完整 C＋镜像，用第 50 轮 actual raw、原声呐图、score .01、NMS .65、maxDets 100。主读数为后处理至少有一个同类 IoU≥.75 框的图数与单类 AP75，附 AP90、最高分框及逐图改善/退步。只有两 seed 的两项主读数同时提高才支持迁移至该录音。留出属于同登记来源组内的录音验证。 [冻结预登记与停止条件](plans/sonar-110049-recording-holdout.md) · [54 对成员与指纹](../runs/sonar-teacher-cmold-2655/recording-holdout-110049/freeze.json)

## 2026-11-30 · Train2655 声呐蒸馏机制对照

C 的分支消融和 F 的声呐排序/校准对照均固定原图 Val885、同 seed 镜像日程及末轮 actual raw，每组 16,600 步。除 pooled AP/AR 外记录实际教师首位类别、原/镜像候选数、逐录音差值和留一敏感性。冻结的既有 Test885 结果用于解释背景。 [计划](plans/sonar-2655-kd-mechanisms.md) · [运行](../runs/sonar-teacher-cmold-2655/kd-mechanisms/README.md)

## 2026-11-30 · Train2655 组合冻结 Test885

冻结队列完训后的 22 份 epoch 50 actual raw 学生权重，复用已评分的三个 seed 0 基线。沿原 5090 声呐 Test885 的输入、阈值和评估器，先对照 Val885，再逐张评价锁定的 885 张。分别按原图训练和镜像训练比较同 seed 的学生。两个 seed 均有的十个方案报告两次读数和均值。 [计划](plans/sonar-2655-combinations-test885.md) · [冻结权重](../runs/sonar-teacher-cmold-2655/combinations/test885/freeze.json)

## 2026-11-29 · Train2655 声呐组合与双端后融合

新增九个学生共享原 Train2655/Val885。训练期镜像与相机多视图分别控制，所有学生最终以原声呐 Val885 和第 50 轮 actual raw 比较。另复算 A/B/C 同图的真配、置换和相机缺失后融合。复验筛选使用 Val885。 [组合协议](plans/sonar-2655-combinations.md)

## 2026-11-29 · Train2655 首轮声呐 Test885

用户授权用原冻结声呐 Test885 做主比较。T/A/B/C 固定同一 5090、第 50 轮 actual raw、640 等比缩放右下补边、score 0.01、NMS 0.65、maxDets 100。各组先核对末轮权重并复跑 Val885，再逐张测试 885 张。主比较是 B−A、C−A、C−B 的 pooled mAP，T 单列。 [冻结方案](plans/sonar-students-2655-test885.md) · [结果](../runs/sonar-teacher-cmold-2655/test885/README.md)

## 2026-11-29 · Train2655 声呐教师 T 与 CMOLD 学生 C

固定原声呐 Val885，第 10、20、30、40、50 轮用纯声呐输入和 live raw 权重作原坐标 COCOeval。记录 mAP、AP50、AP75、AR@1/10/100 和逐类逐录音结果，末轮 actual raw 为后续固定权重。 [预登记](plans/sonar-teacher-cmold-2655.md)

## 2026-11-28 · Train2655 相机教师 Test885

用户授权一次冻结 Test885 评价。固定第 50 轮 actual raw 与实际配置，采用 Val885 的原坐标 COCOeval、640 等比补边、score 0.01、NMS 0.65 和 maxDets 100。核验 885 个输入各处理一次，并独立复算。录音和精确相机指纹互斥，部分 GoPro 母片跨集合。 [冻结规则](plans/uxo-camera-teacher-test885.md) · [测评及核验](../runs/camera-teacher-train2655-val885/test885/README.md)

补充诊断用存档预测复算逐录音剔除。报告的 737 张组依据已知低分录音事后构成，只用于量化录音构成的影响。完整 Test885 的冻结分母为 885 张。 [诊断规则](plans/camera-test885-recording-audit.md) · [诊断结果](archive/camera-test885-recording-audit/README.md)

跨类替换诊断固定五条已有目视复核相机框的候选，每条等距取 74 张并推理一次，用原预测复算 20 个替换组合。最高分组为事后选择，所用候选为相机单端。 [替换规则](plans/camera-test885-cross-class-replacement.md) · [结果与成员](../runs/camera-teacher-train2655-val885/camera-cross-class-replacement/README.md)

多条录音替换扩展复用相同预测，加五张固定候选配额补帧，替换完整 Test885 上按已知 AP 排名的前三、四、五条低分录音。120 组均为 885 张相机图。 [扩展规则](plans/camera-test885-more-recording-replacements.md) · [结果与成员](../runs/camera-teacher-train2655-val885/camera-more-recording-replacements/README.md)

## 2026-11-28 · Train2655 / Val885 camera-only teacher 协议

第 10、20、30、40、50 轮各评全量 Val885，按原坐标 COCOeval 报 pooled、逐类、逐录音 AP，固定 score 0.01、NMS 0.65、maxDets 100。主权重为第 50 轮 actual raw。该 Val 是同场次录音留出，部分录音的 GoPro 母片跨集合。Test885 的评价另按授权安排。 [预登记](plans/uxo-camera-teacher-2655-885.md)

## 2026-11-28 · CMOLD 多候选同卡 A/B 补测 Test608

用户要求按 CMOLD 表 5 比较。同卡 A/B 固定第 50 轮、29,950 步 actual raw，沿用冻结 Test608 工作流副本和可见回波框。先逐 tensor 核对 raw 与父检查点，以纯声呐输入复跑 Val445，pooled 指标每项须在存档值 0.1 个百分点内。再固定 640 等比缩放及右下补边、score 0.01、NMS 0.65 和 maxDets 100 推理 608 张各一次。数据、身份、覆盖或数值有异常即停止。报告 pooled mAP@[.5:.95]、AP50、AP75、AR@1/10/100，在同一 Test608 并列已核验的历史纯声呐和旧 Top-1 KD。只做评估，沿用固定权重和协议。Test608 有开发使用史，部分录音与 Train 共享 GoPro 母片。 [既有 Test608 协议](plans/cmold-rank-kd-test608.md)

## 2026-11-28 · 相机抽帧与录音覆盖 Test973 补测

用户授权四份已完成训练的权重在同一冻结工作流 Test973 评价。事前登记权重、配置和输入指纹。核验 Train、Val、Test 录音、样本和图像 SHA-256 互斥，在 5090 使用 640 等比补边、score .01、NMS .65、maxDets 100 和原坐标 GT 各推理一次。以同种子对照报告两种取帧策略和另一个同种子覆盖对照。Train3872 和等距 seed 0 使用已有同集结果。 [事前冻结](plans/camera-sampling-test973.md) · [完成核验](../runs/recording-paper-scale/camera-coverage-controlled/test973-sampling/completion.json)

## 2026-11-28 · 相邻帧间距与同条件录音覆盖对照

保留 5090 D v2、固定 640、每类 600、11,250 步、第 50 轮 actual raw 和原相机框。密集抽帧固定录音和时段配额。少录音固定两个焦点条件的帧数，且保留其他条件的具体训练图。共享覆盖 B 对照，D622 主评、共同 Val600 次评，Test973 仅引用历史。 [帧间距协议](plans/camera-frame-spacing.md) · [录音覆盖协议](plans/camera-recording-coverage-at-fixed-budget.md)

## 2026-11-28 · 位置项、标定抽帧与排序诊断

使用五组冻结预测及原开发 GT。原 k=10 留出上只对 M8 宽度加水平位置一阶项，另独立复算去掉共享录音的同帧对照。固定十个 Val600 标定相位，使用各相位标定后一相位的预测，覆盖 600 张的交叉拟合仅用于开发诊断。IoU 理想排序使用 GT 估上界。实际排序只使用各自的标定标签，两种排序均保持原候选集。原验收继续使用完整 600 张的未标定未重排 actual raw。 [位置与留出](archive/recording-camera-diagnostics/position-and-holdout-check.md) · [排序上界](archive/recording-camera-diagnostics/val600-score-order-check.md) · [标定帧排序](archive/recording-camera-diagnostics/val600-calibrated-score-order.md)

## 2026-11-28 · 逐目标 2×2 宽高校正的开发诊断

固定 Val600 A 和 D622 A/B/C/D 的预测、GT、类别和分数。每条录音按 `sample_id` 等距取 k=3 或 10 张拟合，短录音最多取一半。M0、M4、对角对照、M8 统一在各自其余帧上评分。Val600 k=10 的诊断评分为 540 张。原验收沿用完整 600 张、第 50 轮未标定 actual raw 和原通过线。Test973 沿用历史已登记指标。 [复核协议](archive/recording-camera-diagnostics/per-object-aspect-reproduction.md)

## 2026-11-27 · CMOLD 多候选蒸馏

固定 Train4787、Val445 原声呐可见回波框和预登记的第 10/20/30/40/50 轮 actual raw。验证只输入声呐，640 等比缩放及右下补边、score 0.01、NMS 0.65、maxDets 100，按 pooled COCOeval、逐类与逐录音统计。主结果为第 50 轮 CMOLD 减同卡纯声呐 mAP，另列 AP50、AP75、AR@1/100。 [协议](plans/cmold-topk-4787.md)

## 2026-11-27 · 相机定位修复的开发集对照

固定轻量几何 seed 0 第 968 步 actual raw 及分时段 seed 0 第 50 轮 actual raw 分别对应的开发集与原坐标 COCO。真值替换只诊断。两套数据上固定候选做 ROI 回归和多视图坐标合并，各臂保持类别和分数。另在 Val1045 用同父权重、同训练步序验证网络 640／960 输入的检测头短程适配。Test973 只使用已有汇总和逐录音指标。 [原始判定规则和停止条件](plans/camera-roi-refinement-holdouts.md)

## 2026-11-27 · Test973 的录音平衡与均匀抽帧复算

目的为量化评估集组成对固定相机权重的影响。对照保留全量 Test973，仅对其冻结配对成员做两种各 600 对的补充复算，三类各 200 对。六录音版取每类所有已有至少 100 对的录音，每条取 100 对。每类须恰有两条满足门槛，否则停止。由于炸弹的两条达标录音登记为重复采集，该版只对齐 6 条录音、每条 100 对的规模。全录音版保留全部 13 条，按类别在录音之间轮询分配配额，容量耗尽后把余量分给其他录音，按录音 ID 固定并列顺序。两版均按原 ARIS 帧号排序，在等容量分位区间取中点。共同保留原图像 ID、配对、类别和 GT。

先导出并冻结两份成员，再读取存档预测。仅过滤图像 ID，不更改权重、框、排序、阈值和 COCOeval 口径。要求原全量复算一致、双端身份一致、抽样数量和类别覆盖正确，失败即停止。两份均为看过原全量结果后的组成敏感性分析，沿用 Test973 既有历史和来源限制。 [执行与清单](../runs/recording-paper-scale/camera-first-paired-matched/test973/sampling/)

## 2026-11-27 · 最大条件支持相机教师补测 Test973

用户授权在工作流冻结的 Test973 补测当前最大条件支持组。固定 seed 0 的第 50 轮 actual raw、11,250 步和共同 Val600 的推理配置，仅替换评估输入为已有冻结 Test973 的相机图和工作流相机 GT。640 等比缩放和补边，score 0.01、NMS 0.65、maxDets 100。以 pooled COCOeval 报 mAP、AP50、AP75、AP90、AP95、AR@1/10/100 和逐类、逐录音数据。权重或数据指纹、与本组 Train/Val 的录音或样本互斥、输出覆盖异常即停止。无优化器更新，测试结果不用于选权重或重划分。Test973 属于同场次录音留出并有历史使用记录，使用工作流副本。 [事前冻结](../runs/recording-paper-scale/camera-first-paired-matched/test973/freeze.json) · [连续录像来源核对](../runs/recording-paper-scale/camera-first-paired-matched/README.md#2026-11-27--test-来源隔离可行性)

## 2026-11-27 · 配对抽帧及录音分布

同录音分时段的 Val600 只用于诊断。同条件支持组的新 Val600 预先固定，两组整录音相机教师用实际 raw 第 50 轮权重在该共同验证清单比较。300 对换帧组逐录音保持 Train 配额，使用同一 Val600。读数和门槛与首轮一致。没有读取冻结 Test 样本。 [逐组比较规则](plans/camera-paired-sampling-contrasts.md)

## 2026-11-27 · 小规模配对数据先验收相机

从原冻结 Train3872 内建立新的配对 Train1800 / 候选 Val600，仍用原标签，候选 Val 每类留出两条录音。第 10、20、50 轮只评 camera-only actual raw，固定原像素坐标、COCOeval、score .01、NMS .65 和 maxDets 100。总体 95.80% 且三类各 90% 为首轮通过线，换种子确认后才能启动同清单声呐 A/B。当前正式 Val1045 成员沿用已有记录。 [验收预登记](plans/camera-first-paired-distribution.md)

## 2026-11-26 · 固定相机教师的声呐标注预算及 KD 分支

使用原 Val1045 声呐标注，推理只输入声呐。标注预算四臂同卡同逐步类别和录音序列，固定 2,250、4,500、11,250 步 actual raw。分类和 objectness 短试在同一本机 GPU 上用同一清单及相同 LR 前缀，固定 225、450 步。延用 score .01、NMS .65、maxDets 100，报告 pooled、逐类和逐录音。只使用 Train/Val。 [冻结协议](plans/sonar-label-budget-kd.md) · [运行入口](../runs/recording-repartition-5890/sonar-label-budget/README.md)

## 2026-11-26 · Val1045 解码阶段计数与坐标替换

在所有 469 张 Val 燃烧弹图上比较任意标签解码框、正确类解码框、score .01 与 NMS .65 后的 IoU 覆盖。三版存档预测逐轴坐标替换固定候选和原分数，GT 替换仅用于诊断。纵向偏移只用其他录音的中位残差，属于开发 Val 内的留出诊断。正式 Val1045 维持发布框及原协议。 [阶段与轴向复算](../runs/recording-repartition-5890/camera-precision-next/localization-recovery.md)

## 2026-11-26 · 固定框和固定分数的两类拆分

相机坐标平均固定轻量几何锚框集合与置信度，匹配固定同图同类 IoU≥.50。燃烧弹重排固定每个模型的候选集合及坐标，仅替换排序，并在 Val1045 原发布框上做 COCOeval。记录候选 IoU≥.95 的并集覆盖及同一模型真值排序的诊断值。无新权重或新参考框，未使用 Test。 [预登记](plans/camera-box-complementarity.md) · [复算](../runs/recording-repartition-5890/camera-precision-next/box-complementarity.md)

## 2026-11-26 · 相机精确定位 E1 准备与 E3–E5 评估边界

E1 按录音前中后和发布框短边分层固定 Train/Val 各 72 张。独立复核和分歧裁决后，两套 Val 参考均用同一可裁决成员，固定第 50 轮基线与轻量几何第 968 步 actual raw 的坐标、分数及类别。E3 备选父数据和面板均从 Train3872 取得，录音与发布片段在每个面板的父训练、支持、查询间互斥。E4 的 144 张坐标往返和单批 CPU 前向属于预检。E5 只复用固定教师 Val1045 的原图与镜像预测，AUROC、Brier 以等录音权重报告，整录音留一拟合并做删除贡献最大录音后的重拟合。主 Val1045 发布参考与原协议继续使用。 [清单、指标与范围](../runs/recording-repartition-5890/camera-precision-next/README.md)

## 2026-11-26 · 相机教师 AP95 原因对照的评价范围

两组从原 Train3872 冻结查询，每组目标录音末段 96 张，各类 32 张。父训练与各自查询图分开，只有同录音补训组使用其前段图。各组原相机发布框独立复算第 64/192 步 actual raw 的 AP75、AP90、AP95 和 mAP，逐类和逐录音使用对应 COCOeval。每边 2 px 内缩副本另计分。Val1045 原发布框为固定次要对照。固定权重校正只用前段拟合；BN 交换固定其余张量；按真实 IoU 排序是完成后的补充诊断。主划分、主标注和既有 Test 状态保持。 [冻结及复算](../runs/recording-repartition-5890/camera-precision-cause-controls/README.md) · [事前方案](plans/camera-precision-cause-controls.md)

## 2026-11-26 · 相机教师 L1 与图像增广短训

固定 Train3872、Val1045 发布框和同一 YOLOX-M 第 50 轮 actual raw。A 原配方、B 只开 L1、C 只加轻量几何、D 只加同步水平翻转。使用同一 5090、SGD 初始状态、采样顺序、batch 8 与学习率 .000125。原图 Val 在第 484、968 步报告 actual raw 的总体及三类 AP@[.5:.95]、高 IoU 指标与逐录音 AP。另按同设备归一化镜像坐标和固定 HSV V 扰动独立诊断，均使用原图坐标的发布框。评测仅使用 Train/Val。 [预登记](plans/recording-camera-localization-followup.md)

## 2026-11-26 · 相机教师 Val1045 差距诊断

保留 Train3872 和带发布框的 Val1045。本轮目标使用 COCO AP@[.5:.95]，整体 mAP 和三类 AP 均达 90% 才算满足条件。另按总体、逐类和逐录音报告 AP50、AP75、AP90、AP95 和 AR@1。既有教师第 50 轮 actual raw 用于存档预测反事实、配对 SD/FHD 推理、Train 框宽高诊断和邻帧检查。直接缩放与原配方对照固定第 4,840 步 actual raw 和一致的原坐标 GT。全部诊断限 Train/Val，CMOLD 表 3/4 为论文数值参照。 [诊断方案](plans/recording-camera-diagnostics.md) · [直接缩放方案](plans/recording-camera-square-resize.md)

## 2026-11-25 · 官方 polar2 与双端选集

冻结相同 Train1800 和 Val1045/Val600 样本。用官方 polar2 生成扇形图及其原可见回波框的二维映射，对扇形模型与两份既有 raw 模型的映射预测使用同一批扇形 GT。在第 10/20 轮报告 actual raw。选集另用原相机 GT 和原矩形声呐 GT 分别比较，固定相机 11,250 步、声呐 4,500 步。逐类和逐录音为对应子集 COCOeval。在本项目共同 Val 上判断双端改善，CMOLD 数值单作参照。Test 未读取。 [预登记与判据](plans/recording-paper-scale-polar.md)

## 2026-11-25 · Train1800 论文差距小实验

固定均匀组 Train1800、原 Val1045 和嵌套 Val600。用存档预测做首框类别和定位替换诊断；从同一 epoch20 检查点对照原配方、IoU 损失权重与横向镜像的第 25 轮 actual raw，EMA 独立评价。CMHD 同位置、图像归一化、声呐框内门控及监督重复固定第 10/20 轮 actual raw。全部仅用 Train/Val。 [原计划](plans/recording-paper-scale-directions.md) · [归一化](plans/recording-paper-scale-normalized-grid.md) · [框内约束](plans/recording-paper-scale-normalized-gt-grid.md) · [监督重复](plans/recording-paper-scale-supervised-repeat.md)

## 2026-11-24 · 论文规模录音筛选

在冻结 Train3872 内构造三种 1,800 对、每类 600 的训练清单，共用原 Val1045。预先固定 Val600，每类 200、覆盖同一批 11 条录音，由 Val1045 存档预测复算。教师第 10、20 轮比较，均匀组和一个筛选组续到固定第 50 轮，统一报告 actual raw 的总体、逐类和逐录音 COCO 指标。相机教师达到预登记门槛后做纯声呐 A/B。保留全部 Test，论文数字仅为量级参照。[预登记](plans/recording-paper-scale.md)

## 2026-11-24 · Train1936 数据量对照

固定 Val1045，半量与全量按相同优化器步数对照。每组在 4,840 / 9,680 / 14,520 / 19,360 / 24,200 步用纯声呐输入测 actual raw。主判据为末步的 A、B 绝对 pooled mAP 与 B−A，同时报告 AP50、AP75、逐类和逐录音结果。Test973 不加载。 [预登记](plans/recording-repartition-kd-half-ab.md)

## 2026-11-24 · 纯相机 YOLOX-M 教师 Test973 补测

用户授权补测。目的为补齐新划分相机教师自身的 Test 成绩。固定既有第 50 轮 actual raw 权重（SHA-256 `51cffed4fd85670567ed5dd2fbd9ad4c8aa15ce72488b24b6f28216b1d986462`），沿用教师 Val 的相机输入与推理设置（640 等比缩放、score 0.01、NMS 0.65、maxDets 100），唯一改变是使用冻结 Test973 的相机图与相机 GT。Val1045 只作参照。核验权重哈希与 Test 清单后执行一次推理，报告 pooled、逐类、逐录音 COCO 指标。身份或完整性核验失败即停止；不据 Test 修改设置。Test973 只作同场次开发对照。

## 2026-11-24 · 录音级时间块划分

冻结 3,872 / 1,045 / 973 对用于后续同场次开发比较。Train、Val、Test 在声呐录音、已知发布片段和双端精确图像指纹上互斥。完整 GoPro 录像来源跨集合，部分数据有开发使用史。原 A/B/C 成绩继续对应 Val445 / Test608。后续比较在新 Train 上重训，并在同一清单上报告 pooled、逐类和逐录音结果。[冻结清单和覆盖](../ARTIFACTS.md#workflow-local-artifacts) · [分组规则](plans/uxo-recording-repartition.md)

## 2026-11-23 · B/C 组纯声呐 Test608 补测

用户授权补测。B/C 固定预登记的第 50 轮 actual raw，沿用 A 的冻结 Test608 声呐数据包、可见回波框和推理设置，复用 A 已核验的指标。两组在本地 RTX 5060 Ti 首先复跑 Val445，通过核验后再分别推理 Test608。[补测协议](plans/cmold-rank-kd-test608.md)

## 2026-11-23 · C 组 kd-camera-blur

沿用 B 的纯声呐 Val445、actual raw 和固定末轮评价。报告 C − B 的总体、逐类和逐录音差值，每 10 轮另记录同一批训练样本上的清晰相机、模糊相机和声呐 Top-1 命中率。 [预登记](plans/cmold-rank-kd-blur-4787.md)

## 2026-11-23 · B 组 kd-clear

固定 Train4787 原配对和 Val445 可见回波框。每 10 轮用纯声呐输入评价 actual raw，主结果固定第 50 轮。沿用 A 的 640 输入、score 0.01、NMS 0.65 和 maxDets 100。报告 pooled mAP@[.5:.95]、AP50、AP75、mAR@1/100、逐类和逐录音结果，并以百分点记录 B − A。Val445 含与 Train 共 GoPro 母片的录音，用于本地对照。本轮评价范围为 Val445。 [预登记](plans/cmold-rank-kd-4787.md)
