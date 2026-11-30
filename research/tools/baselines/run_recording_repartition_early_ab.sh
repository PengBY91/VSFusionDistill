#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export PATH="/usr/lib/wsl/lib:$PATH"
cd /root/wzl/recording-repartition-5890
base=runs/recording-repartition-5890
run="$base/early-ab"
payload="$run/payload"
export PYTHONPATH="$PWD/tools/baselines:$PWD/$payload"
python=/root/pby/code/VSFusionDistill/.venv-gpu/bin/python
repo=/root/wzl/compact_camera_m_teacher/source
teacher="$base/camera-teacher/train"

status() {
  printf '{"status":"%s"}\n' "$1" > "$run/.launch-status.tmp"
  mv "$run/.launch-status.tmp" "$run/launch-status.json"
}
trap 'status failed' ERR
common=(--data "$base/data" --repo "$repo" --checkpoint "$base/assets/yolox_s_coco.pth"
        --manifest "$payload/train-sample.json")
status training_a
"$python" -B -u "$payload/run_recording_repartition_early_ab.py" a "${common[@]}" --output "$run/a" > "$run/a.log" 2>&1
status training_b
"$python" -B -u "$payload/run_recording_repartition_early_ab.py" b "${common[@]}" --output "$run/b" \
  --teacher "$teacher/raw_epoch_50.pth" --teacher-config "$teacher/resolved_config.py" > "$run/b.log" 2>&1
status completed
