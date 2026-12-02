# 声呐候选定位 · 迫击炮 `110049` 录音留出

2026-11-30 10:12（北京时间）在 RTX 5090 D v2 启动。原 Train2655 的 `2023-09-21_110049` 共 54 对在训练前从相机、声呐清单同时移除。训练使用其余 2,601 对，监测沿用原 Val885，末轮只对这条留出的原声呐图作评价。已核对双端成员、类别、原框、文件和像素指纹。`105856` 的 51 对保持现有准入，历史同步疑点记录在方案内。该诊断覆盖同登记来源中的独立录音。 [预登记](../../../experiment/plans/sonar-110049-recording-holdout.md) · [冻结成员](freeze.json) · [部署指纹](deployment.json)

先按原相机 YOLOX-M 配方用新清单从 COCO 初始化训练教师。再比较 A＋镜像、C objectness-only＋镜像、完整 C＋镜像，每组 seed 0/1、50 轮、16,300 次更新，主比较用第 50 轮 actual raw。主判据为 54 张内同类 IoU≥.75 候选图数及 AP75，另记 AP90、逐图变化和 Val885 两条迫击炮扫拍参照。

在学生评分前核查了原声呐 GT 的目标尺度。图像均为 128×441，留出 `110049` 的框宽、高中位数为 32、53 px，面积比中位数为 2.865%。训练中保留的迫击炮 flyby `105856` 为 37、87 px 和 5.804%。两条迫击炮扫拍 Val 录音的面积比中位数分别为 28.380% 和 24.773%。因此这个同类、同名义轨迹的留出实际也检验了更小的回波框。该统计来自先前冻结标注，只作结果解释。 [原训练标注](../../../DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2/sonar_train_coco.json) · [Val885 标注](../../../DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2/sonar_val_coco.json)

相机教师开训后、声呐分支预检前，修正了镜像和 KD 日志仍按 2,655 张核计的写死值，以及预检把诊断量也算作损失项的问题。远端首版脚本留档，补丁只更改核计和预检记录。 [补丁部署证据](student-compatibility-patch.json)

远端队列固定在 `/root/wzl/sonar-110049-holdout`。从工作流根目录执行 `python -B tools/maintenance/deploy_sonar_recording_holdout.py status` 查询实际阶段，全部评分后由 `collect` 回收原始预测、指标、权重指纹和解析配置。 [部署及收集入口](../../../tools/maintenance/deploy_sonar_recording_holdout.py)

## 完成结果

北京时间 14:07，教师和六个学生均完成 50 轮、16,300 步，六份 actual raw 在打开留出评分前统一锁定。新相机教师的末轮 Val885 mAP 为 89.00%。逐图预测、解析配置、权重指纹已回收。六组 COCOeval 从存档预测另算全部十个 IoU 阈值，mAP 与各 AP 读数一致。 [最终状态](status.json) · [权重清单](weights-freeze.json) · [独立复算](independent-iou-verification.json)

| seed | 声呐学生 | 正确候选 IoU≥.75 图数 / 54 | AP50 | AP75 | AP90 | mAP |
|---:|---|---:|---:|---:|---:|---:|
| 0 | A＋镜像 | 22 | 89.26% | 21.02% | 0.16% | 31.85% |
| 0 | C objectness-only＋镜像 | 29 | 87.34% | 29.12% | 3.18% | 39.14% |
| 0 | 完整 C＋镜像 | 17 | 93.49% | 18.91% | 2.89% | 35.26% |
| 1 | A＋镜像 | 23 | 78.09% | 18.62% | 0.10% | 25.79% |
| 1 | C objectness-only＋镜像 | 19 | 92.15% | 14.35% | 0.70% | 31.78% |
| 1 | 完整 C＋镜像 | 30 | 93.08% | 29.84% | 0.18% | 41.41% |

**objectness-only 的跨录音候选定位未通过预登记门槛。** 相对同 seed A，正确候选图数变化 +7/−4，AP75 变化 +8.10/−4.27 点。逐图看，seed 0 新增命中 12 张同时失去 5 张，seed 1 新增 5 张同时失去 9 张。完整 C 的对应差值为 −5/+7 张、−2.11/+11.22 点，同样随 seed 变号。 [完整比较和逐图差值](comparisons.json)

objectness-only 的 mAP 在两个 seed 高 7.30/5.99 点，完整 C 高 3.41/15.62 点。逐 IoU 复算显示两种蒸馏的 AP55 和 AP60 都同向提高。objectness-only 的 seed 1 AP55 提高 22.49 点，AP75 低 4.27 点，说明该组的 mAP 收益落在较宽松的框重叠区间。六组 AP90 最高为 3.18%。在 seed 1 的 objectness-only，即使忽略类别，拥有任意后处理候选框 IoU≥.75 的图也从 A 的 26 张降至 21 张，表明 AP75 下滑包含候选几何覆盖的差异。 [逐 IoU 曲线](independent-iou-verification.json) · [A seed 1 逐图预测](seed-1/a-flip/holdout/predictions.json) · [objectness-only seed 1 逐图预测](seed-1/c-obj-flip/holdout/predictions.json)

原 Val885 的两条迫击炮扫拍合并后，objectness-only 相对 A 的 AP75 差值为 −23.58/+3.69 点，和 flyby 留出的两个差值方向互换。原验证的迫击炮扫拍自身已有种子波动，现有结果不足以把不稳定归因于 flyby 或类别标签单一因素。留出目标框明显偏小，训练 731 张迫击炮中仅 40 张的真值框面积不超过留出中位数 1,617 px²。 [同类扫拍与逐录音对照](comparisons.json)

## 决策

下一步优先补独立来源、覆盖小回波的迫击炮 flyby 数据，再复验同样三组。当前已能观察到中低 IoU 的蒸馏收益，足够严格的定位收益仍随 seed 和录音变化。单条 flyby 及其配对来源不足以分开尺度、同步与模型分支的作用。发布配对表中有 GoPro 匹配的迫击炮 20 条均为同一登记来源，其中有 4 条标为 flyby。19 条有匹配的燃烧弹也同属另一个登记来源。若研究目标扩到三类，需一并补独立燃烧弹来源。应在模型比较前固定独立来源、双端同步、原声呐框和按录音的尺度覆盖。若独立留出仍重复出现 AP55/AP60 上升而 AP75 不稳，再做候选赋值和回归的模型干预。 [发布来源匹配表](../../../related_work/uxo/sd-fhd-trace/matches.csv) · [事前判据](../../../experiment/plans/sonar-110049-recording-holdout.md)
