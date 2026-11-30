# UXO 相机教师和双端小实验索引

按实验留档，包括改善、退化和只做诊断的试验。各链接记录原始结果、固定数据、步骤、权重身份及逐类或逐录音证据。跨划分分数留在各自的验证口径中。 [实验总表](../results.md) · [评测协议](../evaluation.md)

2026-11-26 固定相机教师，启动少标注声呐 2×2 和本机 KD 分支短试。1,800 对两项 KD 由 2,250 步 −2.56 点转为 4,500 步 +1.84 点，燃烧弹仍受损。本机完成分支消融，追加训练框内学生选点。 [实验入口与复算](../../runs/recording-repartition-5890/sonar-label-budget/README.md)

2026-11-26 对燃烧弹进行解码阶段、纵向坐标和录音留一的独立诊断，登记原图 ROI 纵向二次回归。 [阶段结果与方案](../../runs/recording-repartition-5890/camera-precision-next/localization-recovery.md)

2026-11-26 复用旧双轮画框，完成固定 Val1045 的坐标融合、候选互补和燃烧弹重排小实验。覆盖组短边排序提高 AP95，收益与高 IoU 候选数量相关。 [复算结果](../../runs/recording-repartition-5890/camera-precision-next/box-complementarity.md)

2026-11-26 已接续高 IoU 定位实验。E1 已冻结盲审图像与预测，E3 已登记父清单限制和可复建备选，E4 已完成 CPU 几何与前向预检，E5 已保留未通过门槛的留出录音结果。 [接续记录](../../runs/recording-repartition-5890/camera-precision-next/README.md)

## 历次会话的历史实验

2026-11-26 按用户纠正扩充范围，包括当前会话以前的实验。回看了早期相机 IoU、燃烧弹提升、轻量增广和论文划分的历史会话，并用工作区留存的报告核对结果。按日期和原实验名查其余已登记的模型试验、数据与几何控制、未运行计划和失败记录。 [历史台账逐条目录](../../ARTIFACTS.md#workflow-local-artifacts)

| 历史实验 | 已留存结果及证据 |
|---|---|
| 原相机 S 的 keep_ratio / squeeze / 只在推理时 squeeze | 同录音 830 张 Val，mAP 90.25% / 87.44% / 27.12%。仅推理改变为失配控制。更早的 s0_c0、e11_bcam、E13-cam 的数据和配方分别保留。 [历史实现核验](../../复现/camera-baseline/implementation-evidence-review.md) · [原产物清单](../../复现/camera-baseline/evidence-snapshot-2026-11-10.json) |
| SD/FHD 时刻对齐与标签坐标取证 | 核查 40 条开发录音的源片段和起点，38 条出现 SD/FHD 时间差；保留重建、缺覆盖与框坐标倍率证据。 [时刻差](../../复现/camera-baseline/annotation-issues/full-source-timing-cause-audit.md) · [重建数据](../../ARTIFACTS.md#workflow-local-artifacts) |
| 初版相机 YOLOX-S 的训练自评、Val600、Test600 与近邻诊断 | 同一 actual raw 的 Train1800 mAP 100%、Val600 64.58%、Test600 78.65%。另留 176 次近邻核验和清空 GT 的推理控制。 [Train 对 Val](../../复现/camera-baseline/camera-train-val-gap.md) · [训练近邻](../../复现/camera-baseline/camera-train-neighbor-review.md) · [历史 Test600](../../复现/camera-baseline/camera-s-test-results.md) |
| 普通、地面与 flyby 的短训和覆盖审计 | 10 轮相机-M pilot 有错分类与框偏差的不同模式。200 轮的恢复训练和之后的 Test715 是独立登记节点。 [10 轮分布](../../复现/camera-baseline/camera-m-pilot-distribution.md) · [Test715](../../复现/camera-baseline/scene-baselines-test715-results.md) |
| 弱场景重分、compact 共同 Val 和 compact Test518 | 4,138/573/518 旧划分、4,201/535/518 compact 与共同 Val 复算。Test518 的 compact 燃烧弹 342 帧预测分数都很高，AP95 为零。 [弱场景基线](../../ARTIFACTS.md#workflow-local-artifacts) · [共同 Val](../../ARTIFACTS.md#workflow-local-artifacts) · [342 帧定位诊断](../../ARTIFACTS.md#workflow-local-artifacts) |
| 燃烧弹两轮重标、固定预测换参考框 | 保留用户第一轮 24 张重标、双轮记录与同 8 张 Val 的参考框控制。固定预测更换参考框时 AP95 从 87.13% 到 0%，为小样本敏感性。 [用户第一轮](../../ARTIFACTS.md#workflow-local-artifacts) · [固定预测复算](grenade-val-reference-control/README.md) |
| 120912 的 683 张补测、逐边盲审、训练近邻 | 两版旧教师的 AP75 为 98.97% / 94.05%，AP95 都为零。逐边诊断另存；683/683 在 125924 有表观近邻，表观匹配仍不足以判定 AP95。 [补测](../../ARTIFACTS.md#workflow-local-artifacts) · [24 张逐边](../../ARTIFACTS.md#workflow-local-artifacts) · [近邻](../../ARTIFACTS.md#workflow-local-artifacts) |
| 42 张训练框候选与 125924 关键帧传播 | 暖色批量框规则有端缘漏包；125924 传播试点只通过该录音的小范围条件，候选另存。 [训练框候选](../../ARTIFACTS.md#workflow-local-artifacts) · [传播试点](../../ARTIFACTS.md#workflow-local-artifacts) |
| 录音、场景和完整 GoPro 母片划分 | 保留按条件的 2,200/400/400、场景优先、GoPro 分组、旧炸弹 Val/Test 对调及新录音时间块。每次按实际冻结版本查模型成绩或待运行状态。 [条件候选](condition-aware-split-plan.md) · [场景分层](../../ARTIFACTS.md#workflow-local-artifacts) · [旧炸弹对调](../../ARTIFACTS.md#workflow-local-artifacts) · [新划分](../../ARTIFACTS.md#workflow-local-artifacts) |
| CMOLD/CMHD 的声呐学生和 KD 历史控制 | 旧 Test608 的纯声呐、清晰 KD、模糊 KD，及新划分同卡早训、50 轮续训和等步半量。模型结果与论文复现限制、声呐配准及标注对照分开登记。 [纯声呐](../../ARTIFACTS.md#workflow-local-artifacts) · [清晰](../../runs/kd-clear/README.md) · [模糊](../../runs/kd-camera-blur/README.md) · [新划分](../../runs/recording-repartition-5890/README.md) |

## 训练数据排列与声呐关联对照

| 实验 | 固定比较、结果及原记录 |
|---|---|
| 历史 1,800/600/600 | 录音与来源组划分，S/M 末轮 raw、录音级失分、未运行的 2,200/400/400 候选及其原因。 [划分审计](../../ARTIFACTS.md#workflow-local-artifacts) |
| Train4201→4490→4661→4787 | 旧清单上的燃烧弹补帧、源录音补充与双端配对扩充，留存 Test518 和各自 Val。 [4490](../../ARTIFACTS.md#workflow-local-artifacts) · [4661](../../ARTIFACTS.md#workflow-local-artifacts) · [4787](../../ARTIFACTS.md#workflow-local-artifacts) |
| 旧轻量几何增广 | 固定 Train4201 与 Val535，另做 120912 补测，Val535 上升而 120912 下降。 [结果](../../ARTIFACTS.md#workflow-local-artifacts) |
| 场景分层与全量补帧 | 1,995/249 小训练与 3,282/583 全量同划分版本，后者已评分 Test1609。 [分层](../../ARTIFACTS.md#workflow-local-artifacts) · [扩帧](../../ARTIFACTS.md#workflow-local-artifacts) |
| 4787 的 S/M/L | 同一 Train4787 检查 YOLOX 规模，分别报告 Val445 与 Test608。 [结果](../../ARTIFACTS.md#workflow-local-artifacts) |
| Train3872 与半量对照 | 同一 Val1045 上全量相机教师，声呐 A/B 全量和等步半量。 [全量](../../runs/recording-repartition-5890/README.md) · [半量](../../runs/recording-repartition-5890/half-ab/README.md) |
| Train1800 均匀、光学质量、光学质量与场景覆盖 | 固定 Val1045 与嵌套 Val600，三组短训和两组 50 轮，保留逐类、逐录音；光学质量组第 20 轮终止。 [教师逐轮结果](../../runs/recording-paper-scale/camera-report.md) |
| Train1800 保守筛选 | 27 条录音，补齐相机 50 轮和声呐 20 轮。相机 84.21%，声呐 47.34%；均匀组对应 82.98% / 61.91%。 [双端表](../../runs/recording-paper-scale/official-polar/joint-report.md) |
| 官方 raw / polar2 与坐标 | 官方提取核查、扇形图原像素和映射框、同 GT 对照、实际采样区内置信点。 [提取审计](../../ARTIFACTS.md#workflow-local-artifacts) · [扇形结果](../../runs/recording-paper-scale/official-polar/README.md) |
| 纯声呐定位、镜像与 KD | 首框类别和定位反事实、同起点续训对照、IoU 权重、水平翻转、原坐标 KD、归一化 KD、归一化加框内掩码、纯监督重复；失败和退化均保留。 [完整列表](../../runs/recording-paper-scale/directions-1/README.md) |

## 当前 Val1045 相机小实验

| 实验 | 固定比较、结果及原记录 |
|---|---|
| 首框类别、中心、宽高、完整框替换 | Train3872 和三份 Train1800 第 50 轮存档预测。全量首框 84.39%，真实宽高替换 90.60%，为误差归因读数。 [逐项与逐类](../../runs/recording-repartition-5890/camera-diagnostics/README.md#1-分类中心和宽高) |
| 84 对 SD/FHD | 同帧在同一冻结教师、同尺寸推理，整体 84.98% / 83.73%。 [实测](../../runs/recording-repartition-5890/camera-diagnostics/resolution-eval/paired-metrics.json) |
| 训练类别覆盖、旧 24 张盲审资料复算 | 逐类、逐录音训练支撑与目视参考框差异。 [训练覆盖与复算](recording-camera-diagnostics/val1045-probes.json) |
| 邻帧时间偏移 | 381 帧比较当前、早、晚发布框。当前 IoU 中位最高。 [逐录音](recording-camera-diagnostics/temporal-offsets.json) |
| 全局和逐类框宽高校正 | 376 张 Train 拟合两种固定系数。Val 总体变动约 +0.05 点，燃烧弹近于不变。 [结果](../../runs/recording-repartition-5890/camera-diagnostics/calibration-eval/val-calibration.json) |
| 等比补边 vs 直接方形 | 同初始化、同 5090、同 4,840 步，原配方 80.72%，直缩 78.29%。 [两组及失败日志](../../runs/recording-repartition-5890/camera-diagnostics/README.md) |
| Seed 0 同起点短续训 A/B/C/D | 原配方 A 85.80%，L1 B 85.39%，轻量几何 C 88.13%，水平翻转 D 84.23%；固定 968 步。 [逐类逐录音](../../runs/recording-repartition-5890/camera-localization-followup/summary.json) |
| Seed 1 的 A/C 两轮和四轮 | 相同父权重，复跑轻量几何方向。燃烧弹第 2/4 轮 −0.23/−2.93 点，保留退化。 [两轮与四轮固定结果](../../runs/recording-repartition-5890/camera-localization-followup/seed1-summary.json) |
| 镜像推理和同类框平均 | 第 50 轮以及 A/C/D 的原图、逆变换镜像框、同类框平均；镜像训练提高镜像鲁棒性，原图分数下降。 [完整对照](../../runs/recording-repartition-5890/camera-localization-followup/README.md#固定教师的镜像推理) |
| HSV 亮度 V±15 | 独立比较原图、变暗和变亮，两边整体均下降。 [逐类逐录音](../../runs/recording-repartition-5890/camera-localization-followup/exposure/metrics.json) |
| 新 18 张编号标注复核 | 按 Train/Val 和录音抽样，查发布框和目视紧框差异，未替换发布框。 [原图及证据](../../ARTIFACTS.md#workflow-local-artifacts) |
| A/C 的 EMA | 同完整检查点的 actual raw 与 EMA 独立推理，整体近似。 [A](../../runs/recording-repartition-5890/camera-localization-followup/ema-control/metrics.json) · [C](../../runs/recording-repartition-5890/camera-localization-followup/ema-affine/metrics.json) |
| 逐录音留一 | Seed 0/1 比较轻量几何的收益集中度和成对移除重点录音的结果。 [seed 0](../../runs/recording-repartition-5890/camera-localization-followup/recording-sensitivity-seed0.json) · [seed 1](../../runs/recording-repartition-5890/camera-localization-followup/recording-sensitivity-seed1.json) |

## AP95 原因的分因素小实验

| 实验 | 固定比较与留存证据 |
| --- | --- |
| 目标录音前段补训 vs 其他同类录音补训 | 同父模型、同样 72 图和 192 步在两组查询复测。包括六条逐录音读数和初次索引错误。 [结果及完整复算](../../runs/recording-repartition-5890/camera-precision-cause-controls/README.md) |
| 固定相机像素、只内缩训练框 | C/D 匹配，按原框与内缩框分别计分。 [交叉结果](../../runs/recording-repartition-5890/camera-precision-cause-controls/summary.json) |
| 固定两版 Val1045 预测，只扰动参考框 | 1/2/4 px 两种偏移，加精确原框合成对照。 [完整矩阵](../../runs/recording-repartition-5890/camera-precision-cause-controls/reference-probe.json) |
| 固定父权重、前段中心和宽高校正 | 分开比较不同录音拟合，以及同录音中心、宽高和联合校正。 [拟合与复算](../../runs/recording-repartition-5890/camera-precision-cause-controls/summary.json) |
| BatchNorm 状态交换 | 父参数/C 统计量与 C 参数/父统计量，核对末权重。 [结果与范围](../../runs/recording-repartition-5890/camera-precision-cause-controls/README.md) |
| 固定预测的候选与置信排序 | 每录音逐帧计数，报告只用真实 IoU 排序的反事实。 [逐录音](../../runs/recording-repartition-5890/camera-precision-cause-controls/ranking-probe.json) |

独立边界复核、同图换训练标签、录音覆盖与帧数、输入尺寸及风险预测均已列入下一会话计划。 [后续实验交接](../plans/camera-precision-next-experiments.md)

## Test 存档预测复算

Test973、Test608、Test518 和 Test1609 的 10 份 camera-only 存档预测，补齐 pooled、逐类、逐录音 AP75/AP90/AP95，以及相同图像字节和发布框的跨教师对照。 [复算报告](camera-test-iou-audit/README.md)

补入历史第 200 轮 actual raw 的 Test600、Test715 和 compact Test518。Test715 有 7/7 条符合高 AP75 低 AP95，Test600 有 2/6 条，早期燃烧弹在两条录音中仍有 AP95 92.70% 和 88.66%。 [历史逐类逐录音](camera-test-iou-audit/historical-200.json)
