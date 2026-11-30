#!/usr/bin/env bash
set -euo pipefail
export PATH="/usr/lib/wsl/lib:$PATH"
export PYTHONDONTWRITEBYTECODE=1
root=/root/wzl/recording-camera-localization-followup
source=/root/wzl/recording-repartition-5890/runs/recording-repartition-5890
python=/root/pby/code/VSFusionDistill/.venv-gpu/bin/python
repo=/root/wzl/compact_camera_m_teacher/source
cd "$root"
export TMPDIR="$root/worker-tmp"
exec > seed1-launch.log 2>&1
for ((i=0;i<150;i++)); do
    if [ -f horizontal/status.json ] \
       && grep -q '"status": "completed"' horizontal/status.json \
       && [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then
        for arm in control affine; do
            "$python" -B -u finetune-replication.py "$arm" --seed 1 --epochs 4 --data "$source/data" --repo "$repo" \
                --tools "$root/tools/baselines" --parent "$source/camera-teacher/train" \
                --output "$root/seed1-$arm" > "$root/seed1-$arm.log" 2>&1
        done
        exit 0
    fi
    sleep 10
done
echo 'The horizontal run did not complete on an idle GPU in the launch window' >&2
exit 1
