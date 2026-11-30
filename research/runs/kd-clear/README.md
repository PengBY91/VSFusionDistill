# B 组 · kd-clear

训练已完成 50 轮。固定末轮 actual raw，Val445 mAP 38.64%，Test608 mAP 78.90%，分别较 A 高 5.08 和低 0.15 个百分点。[A/B/C 对照与核验](../kd-camera-blur/test608/README.md)

逐帧诊断发现 Test608 的迫击炮 AP 下降主要体现为框定位退化，燃烧弹 AP 改善抵消多数降幅。[降幅诊断](../../experiment/archive/kd-clear-test608-diagnostics/README.md)

在冻结 Train4787 上用 camera-only YOLOX-M 指导 sonar-only YOLOX-S。两端各取三个 FPN 层中有效图像区域内 objectness 最高的一条预测，固定 (T=2)，objectness 与分类分支权重均为 0.5。检测监督沿用 A 的可见回波框。每 10 轮评价 Val445，主结果固定第 50 轮 actual raw。 [训练方案](../../experiment/plans/cmold-rank-kd-4787.md) · [A 组](../../ARTIFACTS.md#workflow-local-artifacts)

训练入口沿用 A 的存档配置、声呐图、训练顺序及验证管线，在训练数据项中按 sample ID 追加相机样本。教师使用自有预处理，独立于学生、优化器和 EMA。旧 CMOLD 实现按 FPN 层分别取候选，本组按方案在三个 FPN 层合并后选一条。 [入口](../../tools/baselines/run_rank_kd_4787.py)

## 开训预检

4,787 个双端 pair ID、录音、类别索引和当前图像文件哈希一致。首批 8 对及尾批 3 对与 A 的声呐输入和检测损失逐项一致。GPU 实测两个 KD 分支可分别回传学生检测头，教师参数及 BN 状态保持冻结，通过纯声呐推理。固定抽样 32 对，初始相机 Top-1 与 GT IoU ≥ 0.5 为 32/32，初始声呐学生为 0/32。每 10 轮复测同一批样本。 [预检状态](preflight/status.json) · [首尾批证据](preflight/batch-checks.json) · [初始排名](preflight/rank_diagnostics_epoch000.json)

5090 工作站 SSH 超时，改用本地 WSL RTX 5060 Ti。首次预检随 WSL 重启中断，随后使用经原冻结哈希核验的 WSL 本机输入副本复跑通过。历史 A 训练使用 5090 D v2。 [首次预检日志](../../ARTIFACTS.md#workflow-local-artifacts) · [输入身份](preflight/inputs.json)

## 正式训练

北京时间 2026-11-23 18:24:58 启动，WSL 服务为 `kd-clear-4787.service`。已核验首轮第 60/599 步，日志均值 loss 11.7552、KD obj 0.1564、KD cls 1.0402、grad norm 75.6270。计划执行 50 轮、29,950 步，首份 Val445 在第 10 轮。 [训练状态](train/status.json) · [训练日志](../../ARTIFACTS.md#workflow-local-artifacts)
