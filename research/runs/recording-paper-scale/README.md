# Train1800 录音筛选与教师小测

2026-11-27 核对同场次 Test973 的采集覆盖，并完成两套开发集的 ROI、多视图和 640／960 检测头对照。 [结果与复跑入口](camera-roi-refinement-holdouts/README.md)

## 2026-11-27 · 相机先验收的配对训练

冻结 Val600 与 D622 预测的 2×2 宽高校正复算、对角对照及逐录音指标见 [标定结果与命令](camera-coverage-controlled/box-calibration/README.md)。

固定 1,800 张的 5090 同卡对照见 [相邻帧间距](camera-coverage-controlled/frame-spacing/README.md) 与 [燃烧弹录音覆盖](camera-coverage-controlled/recording-coverage-budget/README.md)。

在小清单上跑整录音、同录音分时段、最大条件支持及原视频 300 对换帧对照。每组相机 Train1800 与 Val600 有双端配对清单，声呐训练由相机门槛触发。 [运行登记与对照关系](camera-paired-sampling-contrasts.md)


2026-11-27 执行顺序改为先在同一小规模候选上验收相机教师，达标后再做声呐。已启动固定 1,800/600 新候选的相机 YOLOX-M。 [相机先行试验](camera-first-paired-1800/README.md)

每组双端 1,800 对、每类 600。同用现有 Val1045 与事前确定的 Val600。`uniform` 为均匀组，`optical-quality` 为相机可辨识筛选组，`quality-coverage` 为相机筛选并尽量保留场景组。三组分别覆盖 34、15、15 条 Train 录音与 8、3、7 种场景。

[数据清单](../../ARTIFACTS.md#workflow-local-artifacts) · [旧划分与相机教师审计](../../ARTIFACTS.md#workflow-local-artifacts) · [预登记](../../experiment/plans/recording-paper-scale.md)

固定第 10、20 轮读取 actual raw。选一组筛选清单与均匀组续到第 50 轮，教师通过门槛后做同卡声呐 A/B。当前比较针对开发 Val，并保存各组日志、固定节点结果、权重身份和逐录音复算。

三组通过 RTX 5090 D v2 真实数据预检，初始模型张量哈希一致。首轮三进程并行时每步约 2 秒，观测显存约 23,500 MiB。暂停探针和既有运行均支持串行复跑。停掉当时尚未完成第 1 轮的三个进程，保留原日志和配置，再启用 `RecordingPaperScaleCameraPilotSerial`。 [旧尝试记录](parallel-attempt-8775b0a2e5/reason.txt)

本机 5060 Ti 的预检遇到 CUDA 显存分配失败和 WSL 重启，未得到可用步速，正式对照继续在 5090 上执行。 [备用环境核查](local-benchmark.md)

全量 Train3872 相机教师在共同 Val1045 的既有 mAP 是 85.18%，同预测复算 Val600 为 85.27%。CMOLD 表 3 报告相机教师 mAP 95.80%，CMHD 表 6 报告声呐 YOLOX-S-Ghost 77.0%、CMHD 79.6%。各论文评价成员、声呐标注和模型与本轮不同。 [Val600 复算与权重来源](full-teacher-val600-metrics.json) · [CMOLD 表 3](../../ARTIFACTS.md#workflow-local-artifacts) · [CMHD 出版原文](https://www.mdpi.com/1424-8220/26/14/4340)

均匀组在第 2,250 步完成首个固定验证节点，Val1045 mAP/AP50/AP75 为 79.64/100.00/98.95%，Val600 mAP 为 79.67%。Val1045 燃烧弹 AP 72.25%。复算 Val1045 的 AP90/AP95 为 32.76/4.65%，同池既有全量教师的 AP90/AP95 为 56.70/9.42%。这个节点的显著差距在较高 IoU 阈值。 [第 10 轮结果](uniform/pilot/monitor_val_actual_raw_epoch010/metrics.json)

2026-11-25 第 20 轮三组均完成 4,500 步。均匀、清晰、覆盖的 Val1045 mAP 分别为 80.31%、72.36%、81.96%。选覆盖组和均匀组续到固定第 50 轮，任务 `RecordingPaperScaleCameraContinue`。保守筛选备选已冻结，原筛选组通过门槛，未启动该备选。 [逐轮报告](camera-report.md) · [保守筛选清单](../../ARTIFACTS.md#workflow-local-artifacts)

第 50 轮覆盖组 mAP 84.33%，较均匀组 82.98% 高 1.35 个百分点，低于全量参考 0.85 点。迫击炮 AP 从 87.29% 降到 83.49%，超过预设 3 点容许降幅。该组按整体 mAP 选作声呐诊断，逐类 AP50 通过教师门槛。 `RecordingPaperScaleSonarAB1` 已使用相同覆盖组 Train1800 与固定教师，按 10、20、50 轮观察纯声呐 Val。 [相机总表](camera-report.md) · [相机教师检查点身份](quality-coverage/continue/status.json)

覆盖组声呐 A/B 各完成第 50 轮、11,250 步。Val1045 pooled mAP 45.48/44.96%，B−A −0.52 点，AP50 差 −10.83 点、AP75 差 +7.37 点。两组完整检查点和 actual raw 均复核 SHA-256。第 10、20、50 轮的两套 Val 指标由存档预测复算。 [声呐 A/B 报告](sonar-quality-coverage-1/val-report.md)

`RecordingPaperScaleSonarUniformA1` 单独完成均匀组纯声呐 4,500 步。相同清单大小和固定节点下，Val1045 第 10/20 轮均匀组 mAP 60.75/61.91%、覆盖组 42.17/46.02%。第 20 轮覆盖组迫击炮 AP 低 29.19 点，101416、120653、120912 的录音 AP 降幅均超过 38 点。保留均匀组为 Train1800 声呐对照。该对照同时变动录音覆盖与帧成员，测评范围为两套开发 Val。 [匹配步数报告](sonar-arrangement-report.md) · [补测预登记](../../experiment/plans/recording-paper-scale-sonar-uniform.md)

## 复现差距小实验

同一均匀 Train1800 与 Val，完成首框定位反事实、跨模态坐标诊断、继续训练、IoU 权重、横向镜像、三种门控蒸馏和重复监督对照。 [实验入口](directions-1/README.md)

## 官方扇形与保守筛选补测

对同一均匀 Train1800 试过官方 polar2，并把 27 条录音的保守筛选候选补齐相机第 50 轮和声呐第 20 轮。两次 raw 对照投到相同的扇形 Val 评价。保守筛选相机 mAP 提高 1.23 点，声呐降低 14.57 点，保留均匀清单为对照。 [运行说明](official-polar/README.md) · [双端结果](official-polar/joint-report.md)
