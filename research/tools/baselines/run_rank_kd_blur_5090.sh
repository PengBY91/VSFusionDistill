#!/usr/bin/env bash
set -euo pipefail
export PATH="/usr/lib/wsl/lib:$PATH"
cd /root/wzl/kd-camera-blur
run=runs/kd-camera-blur
python=/root/pby/code/VSFusionDistill/.venv-gpu/bin/python
sonar=/root/wzl/sonar_s_baseline_4787
camera=/root/wzl/cmhd50_camera_grenade_paired_4787
args=(
  --repo /root/wzl/compact_camera_m_teacher/source
  --checkpoint "$sonar/assets/checkpoints/yolox_s_coco.pth"
  --sonar-data "$sonar/runs/sonar_s_baseline_4787/data"
  --camera-data "$camera/runs/cmhd50_camera_grenade_paired_4787/data"
)

status() {
  printf '{"name":"kd-camera-blur","status":"%s"}\n' "$1" > "$run/.launch-status.tmp"
  mv "$run/.launch-status.tmp" "$run/launch-status.json"
}

trap 'status failed' ERR
status preflight_probe
"$python" -B -u tools/baselines/run_rank_kd_4787.py probe "${args[@]}" --output "$run/probe" > "$run/probe.log" 2>&1
sigma=$("$python" -c 'import json, sys; x=json.load(open(sys.argv[1]))["selected_sigma"]; assert x in (2, 4); print(x)' "$run/probe/blur-strengths.json")
status preflight_gpu
"$python" -B -u tools/baselines/run_rank_kd_4787.py preflight "${args[@]}" --blur-sigma "$sigma" --output "$run/preflight" > "$run/preflight.log" 2>&1
status launching
"$python" -B -u tools/baselines/run_rank_kd_4787.py train "${args[@]}" --blur-sigma "$sigma" --output "$run/train" > "$run/train.log" 2>&1
status completed
