#!/usr/bin/env bash
set -Eeuo pipefail
export PYTHONDONTWRITEBYTECODE=1
export PATH="/usr/lib/wsl/lib:$PATH"

base="$(cd -- "$(dirname -- "$0")/../.." && pwd)"
dataset="$base/runs/recording-repartition-5890"
root="$dataset/sonar-label-budget/components-seed0-1"
repo="$base/../声呐目标检测/code/VSFusionDistill"
teacher="$dataset/camera-diagnostics/source"
python="$HOME/mycode/VSFusionDistill/.venv-gpu/bin/python"
export TMPDIR="$root/worker-tmp"
exec > "$root/launch-gt-query.log" 2>&1

test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
"$python" -B - "$root/launch-status.json" <<'PY'
import json
from pathlib import Path
import sys
assert json.loads(Path(sys.argv[1]).read_bytes())['status'] == 'completed'
PY

common=(--data "$dataset/data" --repo "$repo" --checkpoint "$dataset/assets/yolox_s_coco.pth"
        --teacher "$teacher/raw_epoch_50.pth" --teacher-config "$teacher/resolved_config.py"
        --schedule "$dataset/sonar-label-budget/schedule.json.gz")
entry="$base/tools/baselines/run_sonar_kd_gt_query.py"
"$python" -B -u "$entry" "${common[@]}" --output "$root/check-gt-query" > "$root/check-gt-query.log" 2>&1
"$python" -B - "$root" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
checks = [json.loads((root / f'check-{arm}/checks.json').read_bytes()) for arm in ('both', 'gt-query')]
a, b = checks
assert all(a[key] == b[key] for key in ('initial_student_sha256', 'schedule_sha256', 'dataset_sha256', 'teacher_sha256'))
for control, test in zip(a['batches'], b['batches']):
    assert control['samples'] == test['samples'] and test['gradient_norm'] > 0
    assert all(abs(control['detection'][k] - test['detection'][k]) < 1e-5 for k in control['detection'])
counts = json.loads((root / 'check-gt-query/query-identity.json').read_bytes())['preflight_counts']
assert sum(r['newly_selected_inside'] - r['globally_selected_inside'] for r in counts) > 0
print(counts)
PY
"$python" -B -u "$entry" "${common[@]}" --preflight "$root/check-gt-query" \
  --output "$root/train-gt-query" > "$root/train-gt-query.log" 2>&1
