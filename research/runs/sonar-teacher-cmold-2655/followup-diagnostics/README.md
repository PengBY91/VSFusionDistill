# Train2655 · 相机多视图、声呐镜像与对象级融合诊断

使用同一 5090 的已有第 50 轮 actual raw 权重。相机教师检查使用 Train2655 的 144 个配对，声呐镜像和融合比较使用原 Val885。复算 A、C 原图的 pooled COCOeval 与存档完全一致。三项均在固定权重下完成。 [预登记](../../../experiment/plans/sonar-2655-followup-views-and-fusion.md) · [汇总](summary.json) · [运行脚本](../../../tools/analysis/diagnose_sonar_2655_views.py)

## 相机多视图

原图、像素乘 0.85 与乘 1.15 的教师 Top-1 框均命中 144/144，三类各 48/48，增强相对原图的类别翻转均为 0 张。平均保留候选数为 9.007、9.021、9.007。暗图有 2 张的候选数变化，亮图在 144 张上的候选数相同。两个视图都通过已登记的命中门槛，可用来比较同一原始 pair 的多视图 KD。当前读数只覆盖教师响应，学生端增益待测。 [144 对逐样本证据](optical-train-probe.json)

## 声呐镜像

| 固定权重 | 原图 mAP | 水平镜像 mAP | 原图 AP75 | 水平镜像 AP75 |
|---|---:|---:|---:|---:|
| A · 纯声呐学生 | 58.88% | 56.60% | 68.73% | 65.89% |
| C · CMOLD 学生 | 54.70% | 52.93% | 61.66% | 62.42% |

镜像图推理后把预测框映回原声呐坐标。A 和 C 的 mAP 差值为 −2.28、−1.76 个百分点，C 的 AP75 增加 0.76 点。历史 Train1800 同检查点续训对照在训练中随机反转声束列并同步更新参考框，当时原图 Val1045 的 mAP / AP75 增加 1.28 / 6.13 点，AP90 下降。首轮 Train2655 的 T/A/B/C 实际配置都使用 raw 方向的载入、缩放和补边。官方 raw 查看器执行双轴翻转，`polar2` 扇形重投影末尾单独做左右翻转。 [历史训练和数字](../../recording-paper-scale/directions-1/training-report.md) · [官方源码与方向审计](../../../ARTIFACTS.md#workflow-local-artifacts) · [A 镜像预测](flip-a-predictions.json) · [C 镜像预测](flip-c-predictions.json)

## CMOLD 学生加对象级后融合

| Val885 输入 | mAP | AP50 | AP75 |
|---|---:|---:|---:|
| C 原声呐模型 | 54.70% | 89.72% | 61.66% |
| C 加真配相机分数 | 55.58% | 91.16% | 62.71% |
| C 加随机置换的相机分数 | 52.41% | 86.97% | 58.33% |

885 张均通过相机分数门控，真配调整了 187 个声呐候选的分数。候选框来自声呐，缺相机时预测与 C 逐条一致。真配相对 C 增加 0.89 个 mAP 点，置换相对 C 下降 2.28 点。真配融合在当前 Val885 上仍比 A 低 3.30 点。这里实测的是双输入部署的分数后融合。训练期融合教师指导纯声呐学生及可学习的融合模块仍待对照。差值用未四舍五入的分数计算。 [真配预测](fusion-paired-predictions.json) · [置换预测](fusion-permuted-predictions.json)

CMOLD §III-C 使用跨模态目标级响应蒸馏。RSFusionDet §3 提供跨注意力融合和双端对象匹配的实现参考。旧 E10/E11 在其他设置下记录过声呐融合头对相机变动不敏感，本轮使用相机置换检查该现象。 [CMOLD](https://doi.org/10.1109/ACCESS.2026.3666096) · [RSFusionDet](https://arxiv.org/html/2608.25367v1#S3) · [原研究台账](../../../ARTIFACTS.md#workflow-local-artifacts)

首次执行在载入数据前缺少共享验收模块，补齐依赖后重跑通过。执行记录包含远端日志位置与协议指纹。 [首次部署](sonar-2655-followup-diagnostics-fbbd5dbb.json) · [成功部署](sonar-2655-followup-diagnostics-c8fb7f6d.json)
