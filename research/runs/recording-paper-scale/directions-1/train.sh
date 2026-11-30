#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export PATH="/usr/lib/wsl/lib:$PATH"
root="$1"
plan_sha="$2"
shift 2
cd "$root"
exec > launch.log 2>&1
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
reference=/root/wzl/recording-paper-scale/sonar-uniform-a-1
teacher=/root/wzl/recording-paper-scale/runs/recording-paper-scale/uniform/continue/raw_epoch_50.pth
base=/root/wzl/recording-repartition-5890
paired="$base/runs/recording-repartition-5890"
export PYTHONPATH="$reference/tools/baselines:$base/tools/baselines"
python=/root/pby/code/VSFusionDistill/.venv-gpu/bin/python
status() {
  printf '{"status":"%s","arm":"%s"}\n' "$1" "${2:-}" > .launch-status.tmp
  mv .launch-status.tmp launch-status.json
}
trap 'status failed "${arm:-setup}"' ERR
if [[ $# == 0 ]]; then
  set -- continued bbox-weight lateral-flip cmhd-grid
fi
for arm in "$@"; do
  status training "$arm"
  "$python" -B -u paper_scale_directions.py "$arm" --output "$root/$arm" \
    --repo /root/wzl/compact_camera_m_teacher/source --data "$paired/data" \
    --checkpoint "$paired/assets/yolox_s_coco.pth" --reference "$reference/a" \
    --manifest "$reference/student-manifest.json" --teacher "$teacher" \
    --plan "$root/plan.md" --plan-sha256 "$plan_sha" > "$arm.log" 2>&1
done
status completed
