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
exec > horizontal-launch.log 2>&1
for ((i=0;i<150;i++)); do
    if [ -f affine/status.json ] \
       && grep -q '"status": "completed"' affine/status.json \
       && [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then
        exec "$python" -B -u finetune-horizontal.py horizontal --data "$source/data" --repo "$repo" \
            --tools "$root/tools/baselines" --parent "$source/camera-teacher/train" \
            --output "$root/horizontal" > "$root/horizontal.log" 2>&1
    fi
    sleep 10
done
echo 'A/B/C did not complete on an idle GPU in the launch window' >&2
exit 1
