#!/usr/bin/env bash
set -euo pipefail
export PATH="/usr/lib/wsl/lib:$PATH"
export PYTHONDONTWRITEBYTECODE=1
cd /root/wzl/recording-repartition-5890
python=/root/pby/code/VSFusionDistill/.venv-gpu/bin/python
repo=/root/wzl/compact_camera_m_teacher/source
run=runs/recording-repartition-5890
data=runs/recording-repartition-5890/data
mkdir -p "$run"
status() {
  printf '{"name":"recording_repartition_5090","status":"%s"}\n' "$1" > "$run/.launch-status.tmp"
  mv "$run/.launch-status.tmp" "$run/launch-status.json"
}
trap 'status failed' ERR
status preflight_teacher
"$python" -B -u tools/baselines/run_recording_repartition_teacher.py preflight \
  --data "$data" --repo "$repo" --checkpoint runs/recording-repartition-5890/assets/yolox_m_coco_backbone_neck.pth \
  --output "$run/camera-teacher/preflight" > "$run/camera-teacher-preflight.log" 2>&1
status training_teacher
"$python" -B -u tools/baselines/run_recording_repartition_teacher.py train \
  --data "$data" --repo "$repo" --checkpoint runs/recording-repartition-5890/assets/yolox_m_coco_backbone_neck.pth \
  --output "$run/camera-teacher/train" > "$run/camera-teacher-train.log" 2>&1
status preflight_b
"$python" -B -u tools/baselines/run_recording_repartition_student.py b preflight \
  --data "$data" --repo "$repo" --checkpoint runs/recording-repartition-5890/assets/yolox_s_coco.pth \
  --teacher "$run/camera-teacher/train/raw_epoch_50.pth" \
  --teacher-config "$run/camera-teacher/train/resolved_config.py" \
  --output "$run/student-b/preflight" > "$run/student-b-preflight.log" 2>&1
status training_b
"$python" -B -u tools/baselines/run_recording_repartition_student.py b train \
  --data "$data" --repo "$repo" --checkpoint runs/recording-repartition-5890/assets/yolox_s_coco.pth \
  --teacher "$run/camera-teacher/train/raw_epoch_50.pth" \
  --teacher-config "$run/camera-teacher/train/resolved_config.py" \
  --output "$run/student-b/train" > "$run/student-b-train.log" 2>&1
status completed
