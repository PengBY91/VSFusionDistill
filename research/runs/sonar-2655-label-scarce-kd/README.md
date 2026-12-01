# 少标注 Train2655 跨模态 KD：运行入口

预登记：[sonar-2655-label-scarce-kd.md](../../experiment/plans/sonar-2655-label-scarce-kd.md)。冻结划分：`split.json`（sha256 `0945ea997c20206225b9d53cc0f34c18ddda2618c75d96b476897f59f06e4205`）。

状态：代码与单测就绪（`tests/test_semi_kd_runtime.py`，16 项本地 CPU 通过），**尚未在 5090 上预检或训练**。

## 在 5090 上启动

先把 `tools/baselines/` 下的 `semi_kd_runtime.py`、`run_sonar_semi_kd_2655.py`、`run_sonar_semi_kd_2655.sh`、`sonar_label_split_2655.py` 同步到远端脚本目录，与 `run_sonar_teacher_cmold_2655.py` 放在一起，然后：

```bash
mkdir -p /root/wzl/sonar-2655-label-scarce-kd
cp split.json /root/wzl/sonar-2655-label-scarce-kd/split.json
ROOT=/root/wzl/sonar-2655-label-scarce-kd \
DATA=/root/wzl/sonar-teacher-cmold-2655/data \
CAMERA=/root/wzl/camera-teacher-train2655-val885 \
REPO=/root/wzl/workflow_baselines/source \
INIT=/root/wzl/sonar_s_baseline_4787/assets/checkpoints/yolox_s_coco.pth \
ORACLE=/root/wzl/sonar-2655-combinations/seed-0/a-flip/train/monitor_val_actual_raw_epoch050/metrics.json \
PY=/usr/bin/python3 \
bash run_sonar_semi_kd_2655.sh
```

路径取自 `tools/maintenance/deploy_sonar_teacher_cmold_2655.py` 与 `deploy_sonar_2655_combinations.py` 的常量；`ORACLE` 所在目录与 `runs/sonar-teacher-cmold-2655/combinations/seed-0-comparisons.json` 记录的远端路径一致，本地记录的 mAP 为 0.6512；远端文件本身启动前仍需核对。启动十分钟内查看 `logs/queue.log` 和 `seed-0/none/preflight/status.json`。

交办给其他 Agent 时用 [TASK-CARD.md](TASK-CARD.md)：卡 A 部署启动，卡 B 回收判读。
