#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export PATH="/usr/lib/wsl/lib:$PATH"

run="$1"
candidate="$2"
teacher="$3"
reference="${4:-}"
payload="$run/tools/baselines"
base=/root/wzl/recording-repartition-5890
data="$base/runs/recording-repartition-5890/data"
repo=/root/wzl/compact_camera_m_teacher/source
python=/root/pby/code/VSFusionDistill/.venv-gpu/bin/python
export PYTHONPATH="$payload:$base/tools/baselines"

status() {
  printf '{"status":"%s","a_exit":%s,"b_exit":%s}\n' "$1" "${2:-null}" "${3:-null}" > "$run/.launch-status.tmp"
  mv "$run/.launch-status.tmp" "$run/launch-status.json"
}

mkdir "$run/.started"
trap 'status failed' ERR
common=(--data "$data" --repo "$repo" --checkpoint "$base/runs/recording-repartition-5890/assets/yolox_s_coco.pth"
        --manifest "$run/student-manifest.json" --paper-scale "$candidate")
if [[ -n $reference ]]; then
  [[ $candidate == uniform && $teacher == '-' ]]
  "$python" -B - "$reference" <<'PY' > "$run/device-probe.json" 2> "$run/device-probe.log"
import json
from pathlib import Path
import subprocess
import sys

reference = Path(sys.argv[1])
a = json.loads((reference / 'a/status.json').read_bytes())
assert a['status'] == 'completed' and a['updates'] == 11250
free = int(subprocess.check_output(
    ['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).strip())
assert free >= 8192, f'Only {free} MiB of VRAM free'
pids = [int(item) for item in subprocess.check_output(
    ['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).split()]
assert len(pids) <= 1, f'Unexpected GPU compute processes: {pids}'
for pid in pids:
    try:
        command = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
    except FileNotFoundError:
        continue
    script = reference / 'tools/baselines/run_recording_repartition_early_ab.py'
    assert str(script).encode() in command and b'b' in command, f'GPU PID {pid} is not coverage B'
    assert command[command.index(b'--output') + 1] == str(reference / 'b').encode()
print(json.dumps({'free_mib': free, 'compute_pids': pids, 'coverage_a_completed': True}))
PY
  status training
  "$python" -B -u "$payload/run_recording_repartition_early_ab.py" a "${common[@]}" \
    --paper-scale-short --reference-a "$reference/a" --protocol "$run/protocol.md" \
    --output "$run/a" > "$run/a.log" 2>&1
  status completed 0
  exit 0
fi

status training
"$python" -B -u "$payload/run_recording_repartition_early_ab.py" a "${common[@]}" --output "$run/a" > "$run/a.log" 2>&1 &
a=$!
"$python" -B -u "$payload/run_recording_repartition_early_ab.py" b "${common[@]}" --output "$run/b" \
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
status completed 0 0
