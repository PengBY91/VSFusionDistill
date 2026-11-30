#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export PATH="/usr/lib/wsl/lib:$PATH"
cd /root/wzl/recording-repartition-5890
base=runs/recording-repartition-5890
prefix="$base/early-ab"
mode=${1:-resume}
case "$mode" in
  resume) run="$base/resume-ab"; manifest="$prefix/payload/train-sample.json" ;;
  half) run="$base/half-ab"; manifest="$run/train1936.json" ;;
  *) exit 2 ;;
esac
payload="$run/payload"
export PYTHONPATH="$PWD/tools/baselines:$PWD/$prefix/payload"
python=/root/pby/code/VSFusionDistill/.venv-gpu/bin/python
repo=/root/wzl/compact_camera_m_teacher/source
teacher="$base/camera-teacher/train"

status() {
  printf '{"status":"%s","a_exit":%s,"b_exit":%s}\n' "$1" "${2:-null}" "${3:-null}" > "$run/.launch-status.tmp"
  mv "$run/.launch-status.tmp" "$run/launch-status.json"
}

if ! mkdir "$run/.started"; then
  exit 1
fi
trap 'status failed' ERR
common=(--data "$base/data" --repo "$repo" --checkpoint "$base/assets/yolox_s_coco.pth"
        --manifest "$manifest")
a_mode=(--half)
b_mode=(--half)
if [[ $mode == resume ]]; then
  a_mode=(--resume-from "$prefix/a/epoch_10.pth")
  b_mode=(--resume-from "$prefix/b/epoch_10.pth")
fi
status training
"$python" -B -u "$payload/run_recording_repartition_early_ab.py" a "${common[@]}" \
  "${a_mode[@]}" --output "$run/a" > "$run/a.log" 2>&1 &
a=$!
"$python" -B -u "$payload/run_recording_repartition_early_ab.py" b "${common[@]}" \
  "${b_mode[@]}" --output "$run/b" \
  --teacher "$teacher/raw_epoch_50.pth" --teacher-config "$teacher/resolved_config.py" > "$run/b.log" 2>&1 &
b=$!
a_exit=0
b_exit=0
wait "$a" || a_exit=$?
wait "$b" || b_exit=$?
if (( a_exit != 0 || b_exit != 0 )); then
  status failed "$a_exit" "$b_exit"
  exit 1
fi
"$python" -B "$payload/summarize_recording_repartition_resume_ab.py" "$prefix" "$run" "$mode" > "$run/report.log" 2>&1
status completed 0 0
