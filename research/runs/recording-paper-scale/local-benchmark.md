# 本机 RTX 5060 Ti 备选评估

同一份均匀抽样 Train1800 清单、预登记、COCO-M 初始化及 640×640 相机 YOLOX-M 配方。固定 FP32、batch 8、seed 0，保持 50 轮日程的前缀。备选基准只计划执行 60 步，按 20 步计时，无 Val 推理或权重导出。三个尝试均在预检停止，没有本轮训练步速可报告。5090 正式实验继续使用原部署。 [预登记](../../experiment/plans/recording-paper-scale.md) · [本机入口](../../tools/maintenance/recording_paper_scale_local.py)

本机 WSL Ubuntu-22.04 使用 `/home/ty/mycode/VSFusionDistill/.venv-gpu/bin/python`。PyTorch 2.7.1+cu128、MMCV 2.1.0、MMEngine 0.10.7、MMDetection 3.3.0 与 5090 一致。两侧模型及配置源文件的 84 个哈希一致。OpenCV 版本为本机 5.0.0、5090 4.11.0。4,917 个冻结相机 Train/Val 图像文件共 147,216,293 字节，已复制到本机 WSL ext4 的 `/home/ty/recording-paper-scale/benchmark-c2d7f53106/data` 并逐文件核对哈希。未复制 Test 文件。

| 本机尝试 | 预检结果 |
|---|---|
| [首次预检](../../ARTIFACTS.md#workflow-local-artifacts) | CUDA 前向期间 WSL 实例断开，状态写入中断。随后 dmesg 记录强制 poweroff 与 ext4 重挂载。 |
| [持续连接重试](local-benchmark-c2d7f53106/preflight-status.json) | 首次前向申请 38 MiB 时 CUDA OOM。PyTorch 已分配 6.91 GiB，另保留 266 MiB。 |
| [CUDA 异步分配器重试](../../ARTIFACTS.md#workflow-local-artifacts) | 前向达到 meshgrid 后 WSL 断开，重新连接时系统 uptime 少于一分钟。 |

历史 RTX 5060 Ti 同为相机 M、batch 8、fixed640 的启动日志中，`cmhd50_camera_grenade_sweep_fill` 的 662 步间隔为 223 秒，约 0.337 秒/步。更早 `scene_camera_m_baseline/after_pilot` 的 61,741 步间隔为 29,380 秒，含期间监测平均约 0.476 秒/步，末段约 0.33 秒/步。历史速度无法替代当前预检。此次未启动本机正式候选训练。 [近期本机日志](../../ARTIFACTS.md#workflow-local-artifacts) · [较早完整本机日志](../../ARTIFACTS.md#workflow-local-artifacts)
