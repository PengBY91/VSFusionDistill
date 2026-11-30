#!/usr/bin/env bash
set -Eeuo pipefail
export PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PATH="/usr/lib/wsl/lib:$PATH"

run="$1"
source="$PWD/runs/recording-repartition-5890"
repo="$(realpath "$PWD/../声呐目标检测/code/VSFusionDistill")"
python=/home/ty/mycode/VSFusionDistill/.venv-gpu/bin/python
runner="$PWD/tools/baselines/run_camera_first_distribution.py"
export TMPDIR="$run/worker-tmp"
mkdir -p "$TMPDIR"
exec > "$run/launch.log" 2>&1

phase=initialization
status() {
    printf '{"status":"%s","phase":"%s"}\n' "$1" "$phase" > "$run/.launch-status.tmp"
    mv "$run/.launch-status.tmp" "$run/launch-status.json"
}
trap 'status failed' ERR
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
for phase in stage preflight train; do
    status running
    "$python" -B -u "$runner" "$phase" --root "$run" --source "$source/data" \
        --repo "$repo" --checkpoint "$source/assets/yolox_m_coco_backbone_neck.pth" \
        --expected-gpu 'NVIDIA GeForce RTX 5060 Ti' > "$run/$phase.log" 2>&1
done
phase=complete
status completed
