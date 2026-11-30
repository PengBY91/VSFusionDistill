#!/usr/bin/env bash
set -Eeuo pipefail
export PYTHONDONTWRITEBYTECODE=1
export PATH="/usr/lib/wsl/lib:$PATH"

base="$(cd -- "$(dirname -- "$0")/../.." && pwd)"
dataset="$base/runs/recording-repartition-5890"
root="$dataset/sonar-label-budget/$1"
repo="$base/../声呐目标检测/code/VSFusionDistill"
teacher="$dataset/camera-diagnostics/source"
python="$HOME/mycode/VSFusionDistill/.venv-gpu/bin/python"
mkdir "$root"
mkdir "$root/worker-tmp"
export TMPDIR="$root/worker-tmp"
exec > "$root/launch.log" 2>&1

phase=initialization
status() {
    printf '{"status":"%s","phase":"%s"}\n' "$1" "$phase" > "$root/.launch-status.tmp"
    mv "$root/.launch-status.tmp" "$root/launch-status.json"
}
trap 'status failed' ERR
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
common=(--data "$dataset/data" --repo "$repo" --checkpoint "$dataset/assets/yolox_s_coco.pth"
        --schedule "$dataset/sonar-label-budget/schedule.json.gz" --gpu 'NVIDIA GeForce RTX 5060 Ti' --pilot-epochs 2)

run_arm() {
    local arm="$1" mode="$2"
    local variant=b
    local -a extra=(--teacher "$teacher/raw_epoch_50.pth" --teacher-config "$teacher/resolved_config.py" --component "$arm")
    if [[ "$arm" == a ]]; then
        variant=a
        extra=()
    fi
    if [[ "$mode" == train ]]; then
        extra+=(--preflight "$root/check-$arm")
    fi
    "$python" -B -u "$base/tools/baselines/run_sonar_label_budget.py" 1800 "$variant" \
        "${common[@]}" "${extra[@]}" --output "$root/$mode-$arm" > "$root/$mode-$arm.log" 2>&1
}

phase=preflight
status running
for arm in a both cls obj; do
    run_arm "$arm" check
done

"$python" -B - "$root" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
def read(p):
    return json.loads(p.read_bytes())

reference = read(root / 'check-a/checks.json')
for arm in ('both', 'cls', 'obj'):
    got = read(root / f'check-{arm}/checks.json')
    assert all(got[k] == reference[k] for k in ('initial_student_sha256', 'schedule_sha256', 'dataset_sha256'))
    for base, candidate in zip(reference['batches'], got['batches']):
        assert base['samples'] == candidate['samples']
        assert all(abs(base['detection'][k] - candidate['detection'][k]) < 1e-5 for k in base['detection'])
        assert candidate['gradient_norm'] > 0
        assert set(candidate['kd']) == ({'kd/loss_cls', 'kd/loss_obj'} if arm == 'both' else {f'kd/loss_{arm}'})
PY

for arm in a both cls obj; do
    phase="train-$arm"
    status running
    run_arm "$arm" train
done
phase=complete
status completed
