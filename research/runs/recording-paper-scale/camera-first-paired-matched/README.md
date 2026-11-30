# Train1800 / 最大条件支持 Val600

另完成 Test973 的名义条件核对和开发集定位修复对照。 [原因和新实验](../camera-roi-refinement-holdouts/README.md)

2026-11-27 补测 Test973 已完成。第 50 轮 actual raw 的 Test mAP 为 71.87%，AP50/AP75/AP90/AP95 为 96.48%/87.24%/24.86%/5.99%。测试按录音留出，948 对共连续 GoPro 来源。 [Test 成绩和复算证据](test973/README.md)

5090 D v2 完成 50 轮、11,250 步及共同 Val600 复算。整录音组含 6 条留出，5 条在 Train 获得同场景和完全相同的名义条件支持。Train 纳入原开发 Val1045 的 171105、101416、120653、120912，故该模型只在新的 Val600 做开发验收。 [部署](deployment.json) · [预检](preflight-status.json) · [训练状态](train-status.json) · [固定清单](../../../ARTIFACTS.md#workflow-local-artifacts)

末轮 actual raw 在共同 Val600 的 mAP 为 93.44%，炸弹、迫击炮和燃烧弹 AP 为 89.87%、92.33%、98.12%，AP90/AP95 为 90.56%/44.83%。首轮整录音权重在同一 Val600 的 mAP 为 89.22%，同卡差为 +4.22 点。总体和炸弹均未达到验收门槛。 [末轮](monitor_val_actual_raw_epoch050/metrics.json) · [首轮权重复算](common-val-parent/monitor_val_actual_raw_epoch050/metrics.json)

5090 保存的实际运行配置已同步。学习率由训练入口注册的 hook 逐步更新，11,250 步从 0.00125 余弦下降至 0.0000625，无 warmup。 [实际配置](resolved_config.py) · [学习率 hook](../../../tools/baselines/scene_stratified_camera_runtime.py#L12)

## 2026-11-27 · Test 来源隔离可行性

固定本组 20 条 Train、6 条 Val 和第 50 轮 actual raw，仅使用录音归属和 Test 成员索引核对能否换成三类完整的来源隔离 Test。来源按采集日期和 GoPro 原录像号归组，合并连续分段及已登记重复采集。候选从工作流已冻结配对的录音索引统计，排除原研究留出及来源推定录音。未按任何模型结果筛选，未读取测试图像或框，也未执行测试推理。 [本组清单](../../../ARTIFACTS.md#workflow-local-artifacts) · [冻结来源索引](../../../ARTIFACTS.md#workflow-local-artifacts) · [来源规则](../../../ARTIFACTS.md#workflow-local-artifacts)

| 类别 | 本组 Train/Val 使用的连续录像 | 其余已知来源与可用配对 |
| --- | --- | --- |
| 炸弹 | 2023-09-20 · 0010 | 2023-09-21 · 0018，贴底场景 5 条录音、424 对 |
| 迫击炮 | 2023-09-21 · 0012 | 0 对 |
| 燃烧弹 | 2023-09-21 · 0014 | 0 对 |

对历史 Test 的配对 ID 以录音为键做互斥核验，以下三列为互斥计数。旧 Test249、Test1609 和 Test1663 各自按旧开发清单隔离 GoPro 分段，当前教师使用的训练及验证录音不同。

| 历史 Test | 与本组 Train/Val 同录音 | 不同录音但同连续录像 | 其余连续录像 |
| --- | ---: | ---: | ---: |
| Test973 | 0 | 948 | 25 |
| Test249 | 108 | 141 | 0 |
| Test1609 | 672 | 937 | 0 |
| Test1663 | 726 | 937 | 0 |

因此当前权重没有可替换的三类来源隔离 Test。若保留现有 Train/Val，至少需要新增迫击炮和燃烧弹在独立连续录像中已确认配对、带原框或独立验收框的样本。炸弹 0018 可提供不同连续录像的贴底对照，其既有开发使用史仍须披露。不同连续录像可核验，但是否来自完全独立的物理采集场次还需额外日志。 [Test973 索引](../../../ARTIFACTS.md#workflow-local-artifacts) · [旧 Test249/1609](../../../ARTIFACTS.md#workflow-local-artifacts) · [旧 Test1663](../../../ARTIFACTS.md#workflow-local-artifacts)

CMOLD §IV-A 报告约 4,700 对用于训练与验证，表 3 提供相机教师的 AP 与 AR，未披露可核验的相机评测成员及分组方式。CMHD §3.1 的 1,800/600/600 可作为按轨迹划分的规模参照，连续录像隔离是本项目额外检查的条件。95.80% 是 CMOLD 表 3 的数值参照，测试成员依据来源与配对规则在评分前确定。 [CMOLD 原文](../../../ARTIFACTS.md#workflow-local-artifacts) · [CMHD §3.1](https://www.mdpi.com/1424-8220/26/14/4340)
