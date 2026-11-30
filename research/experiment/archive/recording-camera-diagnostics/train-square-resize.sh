#!/usr/bin/env bash
set -euo pipefail

export PATH="/usr/lib/wsl/lib:$PATH"
export PYTHONDONTWRITEBYTECODE=1
root=/root/wzl/recording-camera-diagnostics
source=/root/wzl/recording-repartition-5890/runs/recording-repartition-5890
python=/root/pby/code/VSFusionDistill/.venv-gpu/bin/python
repo=/root/wzl/compact_camera_m_teacher/source

cd "$root"
exec > square-resize.log 2>&1
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
mkdir -p "$root/worker-tmp"
export TMPDIR="$root/worker-tmp"
for stage in preflight train; do
    "$python" -B -u tools/baselines/run_recording_repartition_teacher.py "$stage" \
        --data "$source/data" --repo "$repo" \
        --checkpoint "$source/assets/yolox_m_coco_backbone_neck.pth" \
        --output "$root/square-resize/$stage" --square-resize --end-epoch 10
done
