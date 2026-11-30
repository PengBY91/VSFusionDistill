#!/usr/bin/env bash
set -Eeuo pipefail
export PYTHONDONTWRITEBYTECODE=1
export PATH="/usr/lib/wsl/lib:$PATH"

root="$1"
base=/root/wzl/recording-repartition-5890
dataset="$base/runs/recording-repartition-5890"
teacher="$dataset/camera-teacher/train"
repo=/root/wzl/compact_camera_m_teacher/source
python=/root/pby/code/VSFusionDistill/.venv-gpu/bin/python
export PYTHONPATH="$root/tools/baselines:$base/tools/baselines"
export TMPDIR="$root/worker-tmp"
mkdir -p "$TMPDIR"
exec > "$root/launch.log" 2>&1

status() {
    printf '{"status":"%s","phase":"%s"}\n' "$1" "$phase" > "$root/.launch-status.tmp"
    mv "$root/.launch-status.tmp" "$root/launch-status.json"
}

phase=initialization
trap 'status failed' ERR
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
mkdir "$root/.started"
common=(--data "$dataset/data" --repo "$repo" --checkpoint "$dataset/assets/yolox_s_coco.pth"
        --schedule "$root/schedule.json.gz")

run_arm() {
    local budget="$1" variant="$2" stage="$3"
    local dest="$root/$stage-$budget-$variant"
    local -a extra=()
    if [[ "$variant" == b ]]; then
        extra=(--teacher "$teacher/raw_epoch_50.pth" --teacher-config "$teacher/resolved_config.py")
    fi
    if [[ "$stage" == train ]]; then
        extra+=(--preflight "$root/check-$budget-$variant")
    fi
    "$python" -B -u "$root/tools/baselines/run_sonar_label_budget.py" "$budget" "$variant" \
        "${common[@]}" "${extra[@]}" --output "$dest" > "$dest.log" 2>&1
}

phase=preflight
status running
for budget in 1800 3872; do
    for variant in a b; do
        run_arm "$budget" "$variant" check
    done
done
"$python" -B - "$root" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
def read(p):
    return json.loads(p.read_bytes())

started = {}
for budget in (1800, 3872):
    a, b = [read(root / f'check-{budget}-{arm}/checks.json') for arm in ('a', 'b')]
    for arm in ('a', 'b'):
        assert read(root / f'check-{budget}-{arm}/status.json')['status'] == 'preflight_passed'
    assert a['initial_student_sha256'] == b['initial_student_sha256']
    assert all(a[key] == b[key] for key in ('batch', 'gpu', 'torch', 'cuda', 'seed', 'schedule_sha256', 'total_updates'))
    assert len(b['teacher_responses']) == 68
    for control, kd in zip(a['batches'], b['batches']):
        assert control['samples'] == kd['samples']
        assert control['detection'].keys() == kd['detection'].keys()
        assert all(abs(control['detection'][k] - kd['detection'][k]) <= 1e-5 for k in control['detection'])
        assert kd['gradient_norm'] > 0
    started[budget] = (a['initial_student_sha256'], b['teacher_sha256'])
assert started[1800] == started[3872]
(root / 'preflight-summary.json').write_text(json.dumps(started, indent=2)+'\n', encoding='utf-8')
PY

for budget in 1800 3872; do
    phase="train-$budget"
    status running
    run_arm "$budget" a train &
    a=$!
    run_arm "$budget" b train &
    b=$!
    a_exit=0
    b_exit=0
    wait "$a" || a_exit=$?
    wait "$b" || b_exit=$?
    if (( a_exit != 0 || b_exit != 0 )); then
        status failed
        exit 1
    fi
done
phase=complete
status completed
