#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export PATH="/usr/lib/wsl/lib:$PATH"
root="$1"
plan_sha="$2"
shift 2
cd "$root"
exec > launch.log 2>&1
reference=/root/wzl/recording-paper-scale/sonar-uniform-a-1
teacher=/root/wzl/recording-paper-scale/runs/recording-paper-scale/uniform/continue/raw_epoch_50.pth
base=/root/wzl/recording-repartition-5890
paired="$base/runs/recording-repartition-5890"
export PYTHONPATH="$reference/tools/baselines:$base/tools/baselines"
python=/root/pby/code/VSFusionDistill/.venv-gpu/bin/python
if [[ $# == 1 && ( $1 == normalized-cmhd-grid || $1 == normalized-gt-cmhd-grid || $1 == supervised-repeat ) ]]; then
  "$python" -B - <<'PY' > device-probe.json
import json
from pathlib import Path
import subprocess

device = ['nvidia-smi', '--format=csv,noheader,nounits']
pids = [int(p) for p in subprocess.check_output(
    device + ['--query-compute-apps=pid'], text=True).split()]
free = int(subprocess.check_output(device + ['--query-gpu=memory.free'], text=True).strip())
assert len(pids) <= 1 and free >= 8192
for pid in pids:
    path = Path(f'/proc/{pid}/cmdline')
    if path.exists():
        argv = path.read_bytes().split(bytes([0]))
        assert b'paper_scale_directions.py' in argv
        allowed = ((b'cmhd-grid', b'/root/wzl/recording-paper-scale/directions-1/cmhd-grid'),
                   (b'normalized-cmhd-grid', b'/root/wzl/recording-paper-scale/directions-2/normalized-cmhd-grid'),
                   (b'normalized-gt-cmhd-grid', b'/root/wzl/recording-paper-scale/directions-3/normalized-gt-cmhd-grid'))
        assert any(arm in argv and out in argv for arm, out in allowed)
print(json.dumps({'free_mib': free, 'parallel_pids': pids}))
PY
else
  test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
fi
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
