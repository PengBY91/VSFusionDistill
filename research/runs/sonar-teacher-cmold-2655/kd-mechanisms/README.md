# Train2655 声呐蒸馏机制对照

2026-11-30 03:12（北京时间）在同一 5090 启动，07:11 全部完成。两批共 8 个学生，分别拆 C＋镜像的蒸馏分支、拆 F 的声呐教师校准与相机输入。原 A/C/F＋镜像作为同 seed 对照。比较使用原 Val885 和第 50 轮 actual raw。 [预登记](../../../experiment/plans/sonar-2655-kd-mechanisms.md) · [部署](deployment.json) · [完成记录](status.json)

seed 0 三个无需新教师拟合的学生均通过满批/尾批、采样和硬损失比对，已开始更新。seed 0 第一轮的真实软目标日志覆盖原方向 1,308 张、镜像 1,347 张。C 两组的相机教师首位类别全部正确，纯声呐排序教师的镜像样本首位类别正确 1,220/1,347。这是训练样本上的教师统计。

声呐单端校准头首次因打包漏掉既有 `checked_split` 所在模块，在读取训练数据前退出。补上已验证的依赖路径并独立补跑，六个独立学生原配置和结果保持原样。头拟合成功且训练主体完成后，补跑队列训练了两个校准学生。原失败及恢复前的状态已留存。 [校准补跑部署](calibration-recovery-deployment.json) · [恢复前状态](status-before-calibration-recovery.json)

## 解释框架和诊断

```mermaid
flowchart LR
    S["声呐输入与训练镜像"] --> P["学生候选、类别和框"]
    T["冻结教师的候选与软目标"] --> K["按 objectness 排名配对"]
    K --> P
    G["声呐真值框"] --> P
    P --> E["按录音比较覆盖、类别、定位与分数排序"]
    V["录音和采集条件"] --> E
```

1. **先问声呐里有没有可以学到的证据。** 相机是训练期的额外信息，部署只输入声呐。给定学生能看到的声呐输入，在理想化的 MSE 或教师到学生 KL 下，学生响应趋向这个声呐条件下教师目标的平均。相机若只告诉老师该声呐样本无法辨出的独特细节，学生学到的往往是相似声呐样本的总体规律。用固定教师的可见性、误判和录音控制区分这些情况。 [Generalized Distillation](https://arxiv.org/abs/1511.03643)
2. **再问真正卡在哪一步。** 对单目标图，分类正确、预测框够准、它的分数排得足够高，是不同要求。C 不直接蒸馏框，但类别/objectness 能改置信排序和训练中的共享特征，所以 AP75 可能变。必须把类别、框和排序分开量。 [YOLOX](https://arxiv.org/abs/2107.08430) · [本地代码审计](../../../复现/sonar-paper-alignment/README.md)
3. **最后问能否跨录音和种子复现。** 两个 seed 重复了优化过程。逐录音结果和留一复算用来检查收益对录音组成的敏感性。现有 Test885 已冻结评分，当前机制筛选使用 Train/Val。 [既有 Test885](../combinations/test885/README.md)

在第一批新学生开始更新后，先对 12 份旧 Val885 预测完成独立复算和误差拆解。A＋镜像两 seed 在 `IoU≥.50` 的首框中错类 7 / 16 张，C＋镜像为 1 / 2 张。类别正确且 `IoU≥.75` 的首框数由 693 / 670 变为 697 / 711。seed 0 的 C＋镜像另有 12 张无阈值以上输出，A＋镜像为 0 张。只替换合格首框类别的反事实 mAP 增幅约 0–1.7 点，只替换合格首框坐标的增幅约 31.8–33.1 点。这是对剩余误差的敏感性检查。它支持继续检查定位与排序，也说明 Seed 0/1 不能靠一个错误数概括。 [原预测复算](../../../experiment/archive/sonar-2655-kd-mechanisms/initial-val-prediction-diagnostics.json)

### 框形状、中心及排序

将类别正确且 IoU≥.50 的首框中心改成 GT 中心，保留预测框宽高，两个 seed 的 C＋镜像首框 mAP 增加 4.98 / 3.64 点。只替换宽高则增加 7.65 / 6.91 点。A＋镜像的对应四个差值为 5.55 / 4.56 点和 4.72 / 7.36 点。在首框未达到同类 IoU≥.75 但存在合格下位候选的情形中，A＋镜像为 12 / 14 张，C＋镜像为 3 / 5 张。用 GT 做过的改动只用于诊断几何和候选排序。逐录音留一得到 seed 0 的 C−A 镜像差值范围 −4.04 至 +2.72 点，seed 1 为 +4.20 至 +8.22 点。 [几何、下位候选和逐录音复算](../../../experiment/archive/sonar-2655-kd-mechanisms/initial-val-geometry-diagnostics.json)

### 冻结融合教师的同类跨录音控制

固定原声呐候选、相机模型和线性融合头。每条固定随机种子从其他录音抽取同真值类别的相机作为诊断供体。类别信息只用于抽取对照，模型继续消费相机预测。镜像探针把声呐框映回原图坐标。原图无相机、真配及全局置换的原记录 mAP 复现误差为 0。

| Val885 教师候选与评分 | 原方向声呐 mAP | 镜像声呐 mAP |
|---|---:|---:|
| 原声呐 M 候选 | 59.025% | 62.962% |
| 同容量单端校准 | 59.056% | 62.904% |
| F 真配相机 | 59.063% | 62.877% |
| F 全局置换相机 | 58.847% | 62.871% |
| F 同类跨录音相机，3 次范围 | 59.054–59.060% | 62.854–62.869% |

原图真配相对同类跨录音差在 0.01 点内，镜像也小于 0.03 点。现有 F 在教师层体现的是几乎完全可以替换的相机响应，缺少依赖逐对配对的明显证据。镜像的声呐 M 在 Val 的 AP75 反而比原图高，最高 objectness 首框分类正确数却从 829 降至 798。Train 的镜像分类退化和 Val 的 pooled 定位、排序是不同量。学生的同配方对照见后文。 [教师对照复算](../../../experiment/archive/sonar-2655-kd-mechanisms/fusion-teacher-val-diagnostics.json)

### 既有成绩的录音构成

已评分的原 Val885 含 4 种场景、11 条录音，全部无 flyby。Test885 含 5 种场景、13 条录音，其中 3 条是 flyby。仅用原来保存的逐录音 mAP 和发布元数据计数，F＋镜像 seed 1 相对 A＋镜像在 Val 大于 0 的录音有 5/11，Test 有 3/13。Test 上两条燃烧弹 flyby 的逐录音差在 seed 0 为 −2.98 / +36.16 点，在 seed 1 均降低到 −39.33 / −47.82 点。这里每次只含两条录音，不能将整体差值归因给 flyby。C＋镜像对 Test 上 13 条的正向数为 7/13、6/13，pooled mAP 均提高。这说明试次波动、录音构成和 pooled 排序要分别看。 [已存成绩的录音对照](../../../experiment/archive/sonar-2655-kd-mechanisms/archived-recording-effects.json) · [冻结数据构成](../../../DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2/README.md)

### seed 0 训练中间读数

第 10/20 轮 objectness-only 的 mAP 从 42.53% 升为 65.05%，classification-only 从 52.05% 升为 55.22%。objectness-only 在这两个节点有 620/866 张首框 IoU≥.50，其中错类数由 133 降为 15，类别正确且 IoU≥.75 的首框由 323 增为 712。第 10 轮两组排序反转，固定末轮的主比较不能用早期胜负替代。 [10/20 轮独立复算](../../../experiment/archive/sonar-2655-kd-mechanisms/early-val-diagnostics.json)

seed 0 首波 3 组于约 04:39 完训。objectness-only 66.16% mAP / 79.03% AP75，classification-only 57.20% / 63.04%，纯声呐 M 排序 KD 64.81% / 77.35%。同 seed 纯声呐 A＋镜像为 65.12% / 73.52%。末轮存档首框里，类别正确且 IoU≥.75 的计数分别为 A 693、objectness-only 725、classification-only 617。 [seed 0 完训权重和同 seed 差](comparisons.json) · [末轮预测](../../../experiment/archive/sonar-2655-kd-mechanisms/seed-0-val-mechanism-diagnostics.json)

用原图 Val885 的真实候选选择与候选框重放 KD 排名配对。objectness-only 的候选中 80.61% 达到 IoU≥.75，纯声呐 A 为 78.04%；classification-only 的学生候选类别正确率仅 89.69%，同期相机提供的对应 rank 中只有约 0.44% 类别不符。classification-only 的配对中，相机 objectness≥.90 但学生候选 IoU<.50 的占 2.85%，没有看到末轮普遍的大面积背景错配。该反事实 rank 重放不能还原整个训练期的梯度或早期错配。 [候选重放](../../../experiment/archive/sonar-2655-kd-mechanisms/seed-0-rank-diagnostics.json)

```powershell
python -B tools/maintenance/deploy_sonar_2655_kd_mechanisms.py status
python -B tools/maintenance/deploy_sonar_2655_kd_mechanisms.py collect
```

## C 损失分支结果

两个 seed 的 4 个单分支学生都完成。主指标来自原图 Val885 与末轮 actual raw。

| 同训练镜像学生 | seed 0 mAP / AP75 | seed 1 mAP / AP75 | 两 seed 平均 mAP / AP75 |
|---|---:|---:|---:|
| A，纯声呐 | 65.12 / 73.52% | 59.89 / 66.12% | 62.51 / 69.82% |
| C，完整双分支 | 64.28 / 74.71% | 65.57 / 75.24% | 64.92 / 74.97% |
| C，objectness-only | 66.16 / 79.03% | 63.75 / 77.24% | 64.95 / 78.13% |
| C，classification-only | 57.20 / 63.04% | 65.00 / 76.53% | 61.10 / 69.78% |

objectness-only 对 A 的 mAP 与 AP75 两次同向提升。对完整双分支，它的平均 mAP 只高约 0.03 点，两个 seed 的 AP75 分别高 4.32、2.00 点。分类单项对 A 的 mAP −7.92/+5.10 点，方向反转，不能单独作为较可靠的分支。这一比较仅覆盖当前配对和 50 轮配方。 [同 seed 差及权重核验](comparisons.json)

复核 CMOLD 原文表 6。论文的纯声呐、objectness-only、classification-only、完整 CMOLD 的 mAP 分别为 66.1%、79.4%、77.1%、79.7%，AP75 分别为 76.4%、80.4%、79.6%、82.8%。objectness 单项在论文中也已取得完整方法的大部分 mAP 收益，但论文的完整 CMOLD 在 AP75 上高于 objectness 单项，而本地两个 seed 相反。本地检测到分支强弱的定性线索，仍未重现论文约 13.6 点的总体 mAP 提升。本地 50 轮、论文表 2 的 200 轮，以及划分、标注和硬监督差异仍需单独控制。 [CMOLD 原论文表 2 和表 6](../../../ARTIFACTS.md#workflow-local-artifacts) · [协议差异](../../../复现/sonar-paper-alignment/README.md)

逐条移除 Val885 的 11 条录音并重算 pooled COCOeval。objectness-only 相对 A 在 seed 0 有 10/11 个子集的 mAP、AP75 均提高。去掉迫击炮扫拍 `101622` 后，两项差值分别翻为 −2.51、−1.79 点。在 seed 1，11 个子集的两项差值均为正，最小分别为 +1.77、+8.17 点。完整 Val 的两 seed 同向收益仍对验证录音的组成敏感。逐录音留一复用了同一批权重和原 Val 的图像。 [逐录音留一复算](../../../experiment/archive/sonar-2655-kd-mechanisms/final-val-mechanism-diagnostics.json)

在同一 885 张上，objectness-only 的类别正确且 IoU≥.75 首框由 693/670 张增至 725/706 张。拆开这 32/36 张净增加，已有输出里“存在至少一个同类别 IoU≥.75 候选”的图净增 27/33 张，有合格候选却未排到首位的图净少 5/3 张。主要差异反映在合格候选覆盖。解码前匹配 rank 的 IoU≥.75 比例也由 A 的 78.04/76.23% 变为 80.61/81.38%。这些是两种独立的候选统计，分母分别是图和可匹配 rank。 [末轮预测拆解和留一](../../../experiment/archive/sonar-2655-kd-mechanisms/two-seed-val-mechanism-diagnostics.json) · [候选重放](../../../experiment/archive/sonar-2655-kd-mechanisms/two-seed-rank-diagnostics.json)

classification-only 在已达到 IoU≥.50 的首框中错类 76/2 张，A 为 7/16 张。两 seed 的匹配相机 rank 类别不符都约 0.44%，实际学生同一批 rank 的类别正确率却为 89.69/98.00%。相机正确率接近、学生差异很大，支持先检查对声呐优化的影响。它无法唯一定位训练中何时出问题。YOLOX 的 SimOTA 用 `sigmoid(objectness) × sigmoid(class)` 与框 IoU 共同决定硬监督的正样本。即使 KD 不传框，分数仍可能改变哪些位置接受回归监督，也会通过共享骨干/颈部影响框。当前试验测到了候选质量差异，这两条训练路径的相对作用还需固定其它条件再区分。 [YOLOX SimOTA 原文](https://arxiv.org/abs/2107.08430) · [本地审计](../../../复现/sonar-paper-alignment/README.md)

进一步从 Val885 的每条录音等距固定 12 张，共 132 张，对冻结末轮学生只重放真实 YOLOXHead 的 SimOTA 赋值。固定原预测框、类别和真值，将 objectness logits 设为 0，objectness-only 两学生的正样本集合在 122/111 张上改变，逐图集合平均 Jaccard 为 0.638/0.666。保留 objectness、仅抹平类别时改变 109/100 张。该干预直接检验分数确实能改变正样本选择，未用于训练，不能单独量出该路径对 AP75 的贡献。 [SimOTA 实际重放](../../../experiment/archive/sonar-2655-kd-mechanisms/simota-assignment-diagnostics.json)

## F 教师对照结果

三者用相同种子、声呐训练镜像、YOLOX-S 学生、软目标排名和损失。后一行在同容量单端头的对照中加入相机信息。真配 F 为既有冻结权重。

| 软目标 | seed 0 mAP / AP75 | seed 1 mAP / AP75 | 两 seed 平均 mAP / AP75 |
|---|---:|---:|---:|
| 声呐 M 原始响应 | 64.81 / 77.35% | 64.74 / 75.63% | 64.77 / 76.49% |
| 声呐 M＋单端校准 | 62.83 / 76.33% | 62.93 / 72.79% | 62.88 / 74.56% |
| F 真配相机融合 | 66.42 / 81.78% | 62.50 / 76.32% | 64.46 / 79.05% |

- 单端校准相对原声呐 M，学生的 mAP 低 1.98/1.80 点，AP75 低 1.02/2.84 点。两 seed 第 50 轮镜像训练图上的教师首位类别正确数各增加了 14/16 张。教师首位类别正确数和学生最终检测指标的方向不同。
- F 相对同容量单端校准，mAP 差值为 +3.59/−0.43 点，AP75 差值为 +5.45/+3.53 点。相对直接声呐 M，mAP 差值为 +1.62/−2.24 点，AP75 差值为 +4.43/+0.68 点。逐录音留一时 F 相对直接声呐 M 的 mAP 在 seed 0 为 11/11 个正差，在 seed 1 为 0/11 个正差。声呐单端校准自身表现下降，因此宜同时保留原声呐 M 的对照。 [逐录音留一复算](../../../experiment/archive/sonar-2655-kd-mechanisms/final-val-mechanism-diagnostics.json)
- 逐 IoU 曲线解释了 AP75 与 mAP 的分歧。seed 1 真配 F 相对声呐 M 原始响应，AP75 高 0.68 点，AP80/85 分别低 4.17/10.64 点。教师的同类别跨录音置换也几乎保持原分数，当前对相机逐对互补的证据较弱。 [同 seed 差和真实软目标](comparisons.json) · [逐 IoU 复算](../../../experiment/archive/sonar-2655-kd-mechanisms/iou-curve-diagnostics.json)

## 开发留出的来源核查

合并当前 Train2655 和 Val885 的清单，43 条有效录音属于 4 个登记来源组。六条 flyby 全在 Train，共 445 对。按发布匹配表和裁剪脚本溯源，迫击炮的 `105856` / `110049` 是同一来源组 `20230921-0012` 的不同 GoPro 分段，燃烧弹的 `124735` / `124915` 共用 `20230921-0014` 组的 `GX020014` 视频文件。炸弹的 `182317` / `161916` 分属不同来源组，分别是常规和地面 flyby。按四个来源组穷举分档，两边同时覆盖三类且开发端包含 flyby 的分法为零。迫击炮和燃烧弹可用组分别只有一个，分走任一组就会让一边缺类。 [当前逐录音数据](../../../DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2/recordings.json) · [发布匹配表](../../../related_work/uxo/sd-fhd-trace/matches.csv) · [发布裁剪脚本](../../../ARTIFACTS.md#workflow-local-artifacts)

短期可以预登记迫击炮单类录音留出作诊断，候选为 `110049` 的 54 对。拟合相机教师和训练三个声呐学生都需排除留出录音。若保留同组 `105856`，须先复核该录音的历史同步疑点，并明确实验仅验证同一登记来源组里的独立录音。真正的三类跨源实验至少要补充迫击炮和燃烧弹的独立来源组，且要核对炸弹各几何条件覆盖。此次只做了元数据核查，没有重分数据或运行留出实验。 [105856 同步复核记录](../../../ARTIFACTS.md#workflow-local-artifacts)

## 能解释什么，下一步怎么验证

1. **把 C 的 objectness 当作下一轮的主假设。** Objectness-only 在两个 seed 都增加了含正确高 IoU 候选的图数，并改善了中等至较严格的 IoU 段。AP90 和 AP95 在两 seed 都比 A 低，精细框边界还有问题。SimOTA 探针验证了从置信到回归监督的可行路径，训练中共享特征与赋值的相对作用尚未隔离。 [逐 IoU 复算](../../../experiment/archive/sonar-2655-kd-mechanisms/iou-curve-diagnostics.json)
2. **下一项优先做录音覆盖验证。** 先固定迫击炮 flyby 的诊断留出，比较 A＋镜像、objectness-only＋镜像和完整 C＋镜像。事前固定末轮和 AP75/AP90，并逐录音记录正确候选覆盖。要得出三类跨源结论，再用具备新增独立来源的开发清单。现有 Test885 分数维持历史用途。
3. **若研究重点转向 F 的 AP75，再专门检验配对作用。** 将真配和同类别跨录音置换设为同架构、同拟合和学生损失的对照，并同时保留声呐 M 原始响应。现有证据给出了值得检验的 AP75 差，也显示教师层的逐对相机价值很弱。新增更复杂的融合头需先有清楚的对照目标。

主队列已完成，8 份新权重的 16,600 步、actual raw SHA256 和指标一致性通过。新旧共 20 组 Val885 存档预测完成 pooled AP 独立复算和误差拆解。训练中的软目标统计与 Val 评分分别登记。本轮机制探索未新增 Test885 模型评分。 [完成状态](status.json) · [20 组独立复算](../../../experiment/archive/sonar-2655-kd-mechanisms/final-val-mechanism-diagnostics.json)
