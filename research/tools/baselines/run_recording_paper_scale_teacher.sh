#!/usr/bin/env bash
set -euo pipefail
export PATH="/usr/lib/wsl/lib:$PATH" PYTHONDONTWRITEBYTECODE=1
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
python=/root/pby/code/VSFusionDistill/.venv-gpu/bin/python
repo=/root/wzl/compact_camera_m_teacher/source
paired=/root/wzl/recording-repartition-5890/runs/recording-repartition-5890
primary=/root/wzl/recording-paper-scale
source_data="$paired/data"
runner=tools/baselines/run_recording_paper_scale_teacher.py
manifest=DataSet/reviews/recording-paper-scale/manifest.json
plan=experiment/plans/recording-paper-scale.md
run=runs/recording-paper-scale
phase=$1
label=$phase
shift
staged=false
reference=()
if [[ $phase == pilot-recovery ]]; then
    phase=pilot
    label=pilot
    staged=true
elif [[ $phase == followup-* ]]; then
    phase=${phase#followup-}
    manifest=DataSet/reviews/recording-paper-scale/followup-manifest.json
    plan=experiment/plans/recording-paper-scale-limited-filter.md
    source_data="$primary/data"
    reference=(--reference-status "$primary/$run/uniform/pilot/status.json")
fi
mkdir -p "$run"
set -o noclobber
exec > "$run/$label-launch.log" 2>&1

status() {
    printf '{"status":"%s"}\n' "$1" >| "$run/.$label-status.tmp"
    mv "$run/.$label-status.tmp" "$run/$label-status.json"
}
trap 'status failed' ERR
busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
[[ -z $busy ]] || { status failed; echo 'GPU has an active compute job'; exit 1; }
if [[ $phase == pilot ]]; then
    [[ $# == 0 ]]
    if [[ $label == followup-pilot ]]; then
        set -- limited-filter
    else
        set -- uniform optical-quality quality-coverage
    fi
    if ! "$staged"; then
        status staging
        "$python" -B -u "$runner" stage --data "$source_data" --manifest "$manifest" --output data
    fi
elif [[ $phase == continue ]]; then
    if [[ $label == followup-continue ]]; then
        [[ $# == 0 ]]
        set -- limited-filter
    else
        [[ $# == 1 && ( $1 == optical-quality || $1 == quality-coverage ) ]]
        set -- uniform "$1"
    fi
else
    status failed
    exit 1
fi

common=(--data data --manifest "$manifest" --plan "$plan" --repo "$repo"
        --checkpoint "$paired/assets/yolox_m_coco_backbone_neck.pth" "${reference[@]}")
status preflight
for candidate in "$@"; do
    group="$run/$candidate"
    mkdir -p "$group"
    if [[ $phase == pilot ]] && ! "$staged"; then
        "$python" -B -u "$runner" preflight "${common[@]}" --candidate "$candidate" \
            --output "$group/preflight" > "$group/preflight.log" 2>&1
    fi
    test -f "$group/preflight/status.json"
done

status training
for candidate in "$@"; do
    group="$run/$candidate"
    resume=()
    if [[ $phase == continue ]]; then
        resume=(--resume-from "$group/pilot/epoch_20.pth")
    fi
    "$python" -B -u "$runner" train "${common[@]}" "${resume[@]}" --candidate "$candidate" \
        --preflight "$group/preflight" --output "$group/$phase" > "$group/$phase.log" 2>&1
done
status completed
