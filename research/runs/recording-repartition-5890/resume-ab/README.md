# 同 5090 A/B 从第 10 轮续训

[预登记](../../../experiment/plans/recording-repartition-kd-resume-ab.md) · [前 10 轮](../early-ab/README.md)

两组使用同一张 RTX 5090 D v2，各自从第 10 轮完成的完整检查点续训。远端工作目录为 `/root/wzl/recording-repartition-5890/runs/recording-repartition-5890/resume-ab`。Windows 计划任务 `RecordingRepartitionResumeAB` 托管两个训练进程，分别写入 `a.log`、`b.log` 和各自的 `status.json`。两组完成后生成 `val-report.md` 和完整的 `val-report.json`。
2026-11-24 18:25（北京时间），A、B 均恢复了第 10 轮的 actual raw、EMA、SGD 动量和第 4,840 步计数。第 11 轮 A 已到 100/484，B 已到 60/484，两组训练损失有限。GPU 当时占用 10,815 / 24,455 MiB。两份覆盖 50 轮的 sampler 顺序清单 SHA-256 均为 `d565ec3afca12a463587e8fcea02551a5c524c3617f604b8ecf063879a47c0a7`，且前 10 轮与原清单一致。接续步 LR 为 `0.0011365947786509364`。旧检查点保存 seed，未保存 RNG 流状态。

两组已完成 50 轮、各 24,200 次更新。任务退出码均为 0，已复核两组末轮完整检查点及 actual raw 导出的 SHA-256。Val1045 末轮 A / B pooled mAP 为 60.90% / 62.91%（+2.01 pp），AP50 为 94.26% / 96.64%（+2.38 pp），AP75 为 60.30% / 63.93%（+3.63 pp）。B 的 mAP 在第 10、20、30、40、50 轮均领先，差值在第 50 轮收窄。Test973 未读取。 [逐轮报告](val-report.md) · [逐类、逐录音和权重身份](val-report.json)

看板已接入两组实时进度与 Val1045。实验对比页同时展示第 10 轮 B−A mAP +8.39 个百分点和续训节点。 [A 组]（历史看板） · [B 组]（历史看板） · [逐轮对照]（历史看板）

[训练入口](../../../tools/baselines/run_recording_repartition_early_ab.py) · [并行启动脚本](../../../tools/baselines/run_recording_repartition_resume_ab.sh) · [汇总脚本](../../../tools/baselines/summarize_recording_repartition_resume_ab.py)
