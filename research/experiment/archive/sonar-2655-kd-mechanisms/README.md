# Train2655 KD 机制诊断的只读证据

两批学生使用同一冻结 Train2655、Val885 和镜像日程。这里保存研究用只读脚本及其输出。预测诊断仅加载原 Val885 `metrics.json` 与 `predictions.json`，先复算原 pooled，再对首框的类别、中心、宽高分别做受限的真值替换。留一为去除每条录音后重新算 pooled，属于敏感性分析。

- [旧 Val 预测拆解](initial-val-prediction-diagnostics.json) 与 [几何及下位候选](initial-val-geometry-diagnostics.json) 复算了原训练方向和镜像训练方向的 A/C/F，共 12 组。
- [教师 Val 对照](fusion-teacher-val-diagnostics.json) 以同一声呐候选的原方向与镜像做无相机、声呐单端校准、真配、全局置换和三次同类跨录音置换。镜像前向使用固定权重，框映回原图。计算主张限于这套候选和 F 线性头。
- [既有成绩的录音对照](archived-recording-effects.json) 只使用已发布的 Val/Test885 逐录音指标与场景元数据。场景内中位数以录音为分母。未读取新 Test 数据、逐图预测或据其选模。
- [第 10/20 轮轨迹](early-val-diagnostics.json) 使用开始运行后的 seed 0 首波预测和旧对照记录，复算顺序变化，不用于挑选评估轮次。
- [末轮候选排名重放](two-seed-rank-diagnostics.json) 复用真实 `select_confident` 的索引、解码框及同一相机响应，统计合格候选覆盖，不更新模型。
- [SimOTA 赋值重放](simota-assignment-diagnostics.json) 在 132 张固定 Val 图上用实际代码做分数单因素干预，固定候选框和真值，不改训练。分母是图，集合相似度为正样本位置 Jaccard。
- [8 个学生完训后的整体预测拆解](final-val-mechanism-diagnostics.json) 包含已有和新学生共 20 份 Val885 预测，逐项复算原 pooled、首框反事实和录音留一敏感性。
- [逐 IoU 曲线](iou-curve-diagnostics.json) 对两个种子的 7 个镜像组重算 IoU=.50 至 .95 每隔 .05 的 AP，曲线均值与原 mAP 一致。 [脚本](diagnose_iou_curve.py)
- [预测诊断脚本](diagnose_val_predictions.py) 可对比旧组及当前已经完训的组。 [教师诊断脚本](diagnose_fusion_teacher.py) 使用实际部署依赖、冻结权重和 Val885 清单。

[当前队列、解释框架与结论](../../../runs/sonar-teacher-cmold-2655/kd-mechanisms/README.md)
