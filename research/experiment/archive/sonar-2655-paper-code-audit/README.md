# Train2655 声呐论文复现审计证据

2026-11-29 开始。本轮只读训练数据、Val885 评估产物和冻结权重。用真实 5090 部署的代码检查 A/B/C/F 的训练路径与论文含义。验证条件为实际代码版本可追溯、候选过滤和损失约定可用独立算例解释、相同 Val885 预测独立复算一致、原图和镜像的教师软目标能用本地 Train2655 统计复核。保留失败并说明无法验证的项。

诊断范围为 Train2655 原声呐和有效区镜像、相机有效区三种亮度、现有冻结声呐 M、相机 M 和 F 线性融合头。先锁定阈值 0.10、IoU 0.50 和所有 Train 样本，不按结果增减样本。按原配置重放教师前向，统计可用候选、定位命中、分类冲突和亮度目标差异。Val885 仅从已有预测和原 GT 复算 mAP、AP50、AP75、AR。GPU 有 7 GiB 可用才进行只读前向，进程分配上限约 5 GiB。完成这些诊断或记录明确的技术阻塞即停止。无训练更新与 Test 复跑。

| 证据 | 核验结果 |
|---|---|
| [deployed-snapshot.json](deployed-snapshot.json) | 三批实际启动器、相关模型与 KD 源码、部署收据和配置指纹、各组阶段分数、训练 loss/候选数日志摘要。融合教师脚本修订与既有修订记录相符。日志数值按 epoch 记录 `[窗口数, 均值, 最小, 最大]`。 |
| [entrypoint-diffs.patch](../../../ARTIFACTS.md#workflow-local-artifacts) | 从三份哈希已核验的 5090 启动器原文生成的版本差异。含 T/C→A/B 和 A/B→组合队列两段。 |
| [valuation-verification.json](valuation-verification.json) | 核对 Train/Val 声呐校验清单和互斥性。19 组冻结 Val885 存档预测的 12 项 pooled COCOeval 一致。C 的公式、空候选反传、多视图均值和 B 的 objectness 梯度独立算例均通过。 |
| [teachers-verification.json](teachers-verification.json) | 实际权重和数据哈希通过。所有 2,655 对按发布成员顺序重放，GPU 保留内存峰值 1,040 MiB。原图、镜像和三亮度检查均完成。`sum_abs_objectness` 和 `sum_class_kl` 除以 `matched_ranks` 得到每个匹配 rank 的均值。极小 KL 在 FP32 下可能因数值抵消出现接近 0 的负值。 |
| [check_deployed.py](check_deployed.py) | 固定环境内的只读诊断脚本。通过现有 5090 SSH 入口以 stdin 传输脚本，分别传入 `valuation` 和 `teachers`。首次把脚本编码在 Windows 远程命令行，超过命令长度，两个探针均未执行。改用 stdin 后通过。 |

[完整论文与代码审计](../../../复现/sonar-paper-alignment/README.md)
