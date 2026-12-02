#!/usr/bin/env bash
set -euo pipefail
export PATH="/usr/lib/wsl/lib:$PATH"
export PYTHONDONTWRITEBYTECODE=1
root=/root/wzl/recording-camera-localization-followup
source=/root/wzl/recording-repartition-5890/runs/recording-repartition-5890
python=/root/pby/code/VSFusionDistill/.venv-gpu/bin/python
repo=/root/wzl/compact_camera_m_teacher/source
cd "$root"
exec > launch.log 2>&1
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
mkdir -p "$root/worker-tmp"
export TMPDIR="$root/worker-tmp"
for arm in control l1 affine; do
    "$python" -B -u finetune.py "$arm" --data "$source/data" --repo "$repo" \
        --tools "$root/tools/baselines" --parent "$source/camera-teacher/train" \
        --output "$root/$arm" > "$root/$arm.log" 2>&1
done
