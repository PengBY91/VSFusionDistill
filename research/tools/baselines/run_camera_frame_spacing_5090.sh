#!/usr/bin/env bash
set -Eeuo pipefail
base=/root/wzl/camera-coverage
arm=${1:-frame-spacing-dense}
case "$arm" in
  frame-spacing-dense|recording-coverage-fewer|recording-coverage-fewer-verified|camera-sampling-*-seed1) ;;
  *) exit 2 ;;
esac
run="$base/runs/$arm"
source_data="$base/runs/source-data"
repo=/root/wzl/workflow_baselines/source
runner="$base/tools/baselines/run_camera_coverage_contrast.py"
export PYTHONPATH="$base/tools/baselines:$repo:/root/wzl/envs/site-packages"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$base"
exec > "$run/launcher.log" 2>&1
trap 'code=$?; printf "%s\n" "$code" > "$run/exit-code.tmp"; mv "$run/exit-code.tmp" "$run/exit-code"' EXIT
date -Is
test "$(sha256sum "$runner" | cut -d ' ' -f1)" = 9302919292c6d43642b3eb1dcb93f86335b0d28c487211045900a680dcaa880b
if [[ $arm == *-seed1 ]]; then
  cd "$run"
  sha256sum -c runner-sha256
  runner="$run/train_seed1.py"
  cd "$base"
fi
options=(--root "$run" --source "$source_data" --repo "$repo"
         --checkpoint "$base/assets/yolox_m_coco_backbone_neck.pth" --expected-gpu "NVIDIA GeForce RTX 5090 D v2")
python3 -B -u "$runner" stage "${options[@]}" > "$run/stage.log" 2>&1
python3 -B -u "$runner" preflight "${options[@]}" > "$run/preflight.log" 2>&1
python3 -B -u "$runner" train "${options[@]}" > "$run/train.log" 2>&1
python3 -B -u "$base/tools/maintenance/evaluate_camera_contrast_dev.py" \
  --run "$run" --data "$base/runs/dev-d622" --repo "$repo" \
  --output "$run/dev-d622" --expected-count 622 > "$run/dev-d622.log" 2>&1
date -Is
