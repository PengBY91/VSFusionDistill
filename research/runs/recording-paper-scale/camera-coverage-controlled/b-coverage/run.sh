#!/usr/bin/env bash
# Launch arm B (28-recording coverage) on the local RTX 5060 Ti from WSL.
set -Eeuo pipefail
W="/mnt/d/agent_workspace/水下/声呐目标检测_workflow"
C="$W/runs/recording-paper-scale/camera-coverage-controlled"
cd "$W"
export PYTHONPATH="$W/tools/baselines:/mnt/d/agent_workspace/水下/声呐目标检测/code/VSFusionDistill"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python=/home/ty/mycode/VSFusionDistill/.venv-gpu/bin/python
exec "$python" -B -u tools/baselines/run_camera_coverage_contrast.py train \
  --root "$C/b-coverage" --source "$W/runs/recording-repartition-5890/data" \
  --repo "/mnt/d/agent_workspace/水下/声呐目标检测/code/VSFusionDistill" \
  --checkpoint "$W/runs/recording-repartition-5890/assets/yolox_m_coco_backbone_neck.pth" \
  --expected-gpu "NVIDIA GeForce RTX 5060 Ti"
