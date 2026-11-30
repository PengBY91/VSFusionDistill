#!/usr/bin/env bash
set -Eeuo pipefail
export PYTHONDONTWRITEBYTECODE=1
export PATH="/usr/lib/wsl/lib:$PATH"

root="$1"
prior="${2:-}"
dependency_mode="${3:-compare_parent}"
base=/root/wzl/recording-repartition-5890
source="$base/runs/recording-repartition-5890"
repo=/root/wzl/compact_camera_m_teacher/source
python=/root/pby/code/VSFusionDistill/.venv-gpu/bin/python
export PYTHONPATH="$root/tools/baselines:$base/tools/baselines"
export TMPDIR="$root/worker-tmp"
mkdir -p "$TMPDIR"
exec > "$root/launch.log" 2>&1

phase=initialization
status() {
    printf '{"status":"%s","phase":"%s"}\n' "$1" "$phase" > "$root/.launch-status.tmp"
    mv "$root/.launch-status.tmp" "$root/launch-status.json"
}
trap 'status failed' ERR
if [ -n "$prior" ]; then
    phase=waiting_for_prior
    status queued
    for ((attempt=0; attempt<240; attempt++)); do
        if grep -q '"status":"completed"' "$prior/launch-status.json"; then
            break
        fi
        if grep -q '"status":"failed"' "$prior/launch-status.json"; then
            break
        fi
        sleep 30
    done
    test "$attempt" -lt 240
    if [ "$dependency_mode" = 'after_unpassed_parent' ] && \
        grep -q '"camera_gate_passed": true' "$prior/train/status.json"; then
        phase=parent_gate_passed
        status skipped
        exit 0
    fi
fi
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
common=(--root "$root" --source "$source/data" --repo "$repo"
        --checkpoint "$source/assets/yolox_m_coco_backbone_neck.pth")
for phase in stage preflight train; do
    status running
    "$python" -B -u "$root/tools/baselines/run_camera_first_distribution.py" "$phase" \
        "${common[@]}" > "$root/$phase.log" 2>&1
done
if [ -n "$prior" ] && [ "$dependency_mode" = 'compare_parent' ] && \
    grep -q '"status":"completed"' "$prior/launch-status.json"; then
    phase=common_val_parent
    status running
    "$python" -B -u "$root/tools/baselines/evaluate_camera_first_common_val.py" \
        --root "$root" --prior "$prior" --source "$source/data" --repo "$repo" \
        > "$root/common_val_parent.log" 2>&1
fi
phase=complete
status completed
