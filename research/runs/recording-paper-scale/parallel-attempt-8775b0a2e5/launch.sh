#!/usr/bin/env bash
set -euo pipefail
export PATH="/usr/lib/wsl/lib:$PATH" PYTHONDONTWRITEBYTECODE=1
cd /root/wzl/recording-paper-scale
python=/root/pby/code/VSFusionDistill/.venv-gpu/bin/python
repo=/root/wzl/compact_camera_m_teacher/source
paired=/root/wzl/recording-repartition-5890/runs/recording-repartition-5890
runner=tools/baselines/run_recording_paper_scale_teacher.py
manifest=DataSet/reviews/recording-paper-scale/manifest.json
plan=experiment/plans/recording-paper-scale.md
run=runs/recording-paper-scale
phase=$1
shift
mkdir -p "$run"
set -o noclobber
exec > "$run/$phase-launch.log" 2>&1

status() {
    printf '{"status":"%s"}\n' "$1" >| "$run/.$phase-status.tmp"
    mv "$run/.$phase-status.tmp" "$run/$phase-status.json"
}
trap 'status failed' ERR
busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
[[ -z $busy ]] || { status failed; echo 'GPU has an active compute job'; exit 1; }
if [[ $phase == pilot ]]; then
    [[ $# == 0 ]]
    set -- uniform optical-quality quality-coverage
    status staging
    "$python" -B -u "$runner" stage --data "$paired/data" --manifest "$manifest" --output data
elif [[ $phase == continue ]]; then
    [[ $# == 1 && ( $1 == optical-quality || $1 == quality-coverage ) ]]
    set -- uniform "$1"
else
    status failed
    exit 1
fi

common=(--data data --manifest "$manifest" --plan "$plan" --repo "$repo"
        --checkpoint "$paired/assets/yolox_m_coco_backbone_neck.pth")
status preflight
for candidate in "$@"; do
    group="$run/$candidate"
    mkdir -p "$group"
    if [[ $phase == pilot ]]; then
        "$python" -B -u "$runner" preflight "${common[@]}" --candidate "$candidate" \
            --output "$group/preflight" > "$group/preflight.log" 2>&1
    fi
    test -f "$group/preflight/status.json"
done

status training
pids=()
for candidate in "$@"; do
    group="$run/$candidate"
    resume=()
    if [[ $phase == continue ]]; then
        resume=(--resume-from "$group/pilot/epoch_20.pth")
    fi
    "$python" -B -u "$runner" train "${common[@]}" "${resume[@]}" --candidate "$candidate" \
        --preflight "$group/preflight" --output "$group/$phase" > "$group/$phase.log" 2>&1 &
    pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
if [[ $failed == 1 ]]; then
    status failed
    exit 1
fi
status completed
