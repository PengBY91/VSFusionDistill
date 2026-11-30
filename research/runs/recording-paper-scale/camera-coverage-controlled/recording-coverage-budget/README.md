# 同条件下的燃烧弹训练录音覆盖

同一 seed 0 权重的 Test973 直接推理见 [测试报告](../test973-sampling/README.md)。

与覆盖组 B 同用 1,800 张、每类 600 张。两个燃烧弹左右扫拍条件分别保持 192 张（roll 90）和 109 张（roll 0），少录音组把每个条件从两条录音集中到一条。其他条件逐张保留 B。两组合计有 1,652 张训练图相同。两处帧距中位数分别由 7 到 4、15 到 7，均未出现小于 3 帧的间隔。 [事前规则](../../../../experiment/plans/camera-recording-coverage-at-fixed-budget.md) · [实际录音与配额](sampling.json)

首包把两个现有数据包各自的 COCO 数字 ID 混作同一个索引。GPU 训练前的标注一致性检查拦截。重建时按样本 ID 查候选池的原图和标签，核对每个最终 COCO 标注与训练行完全一致。失败首包和日志保留。 [首次失败](../../../../ARTIFACTS.md#workflow-local-artifacts) · [清单构建](../../../../tools/baselines/prepare_camera_recording_coverage.py)

5090 任务 `CameraRecordingCoverageFewerVerified229` 在新工作目录 `/root/wzl/camera-coverage/runs/recording-coverage-fewer-verified` 通过真实 GPU 预检并进入训练。与 [密集取帧](../frame-spacing/README.md) 并行。训练到第 50 轮后自动在原 D622 上评分。 [启动入口](../../../../tools/maintenance/deploy_camera_sampling_comparisons_5090.py) · [检查及回收](../../../../tools/maintenance/collect_camera_sampling_5090.py)

## 结果

完成 50 轮与 11,250 步。两臂配置除路径外逐字一致。D622 的多录音 / 少录音 mAP 为 82.34 / 81.93，AP90 为 38.44 / 41.25，AP95 为 8.15 / 3.53。燃烧弹 AP50 97.03 / 97.01，mAP 80.37 / 80.59。多录音相对少录音在燃烧弹两条留出录音的 mAP 差为 +1.08 / −1.10 点，主指标差 −0.22 点，未达到事前判据。Val600 总体 mAP 82.68 / 81.14。 [少录音 D622 全指标](fewer/dev-d622/metrics.json) · [多录音冻结对照](../frame-spacing/sparse-reference/dev-d622/metrics.json)
