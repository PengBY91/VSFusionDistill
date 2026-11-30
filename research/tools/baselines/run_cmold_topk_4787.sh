#!/usr/bin/env bash
set -Eeuo pipefail
export PYTHONDONTWRITEBYTECODE=1
export PATH="/usr/lib/wsl/lib:$PATH"

workspace="$(cd -- "$(dirname -- "$0")/../.." && pwd)"
run="$workspace/runs/cmold-topk-4787"
inputs="$HOME/kd-clear-4787-inputs"
python="$HOME/mycode/VSFusionDistill/.venv-gpu/bin/python"
repo="$workspace/../声呐目标检测/code/VSFusionDistill"
init="$HOME/.cache/torch/hub/checkpoints/yolox_s_8x8_300e_coco_20211121_095711-4592a793.pth"
export TMPDIR
TMPDIR="$(mktemp -d)"
trap 'rmdir -- "$TMPDIR" || true' EXIT

copy="$workspace/runs/sonar_s_baseline_4787/data/dataset-freeze.json"
if [[ ! -f "$inputs/sonar/dataset-freeze.json" ]]; then
    cp -- "$copy" "$inputs/sonar/dataset-freeze.json"
fi
cmp -- "$copy" "$inputs/sonar/dataset-freeze.json"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
common=(--repo "$repo" --checkpoint "$init")
a="$workspace/tools/baselines/run_sonar_s_baseline_4787.py"
b="$workspace/tools/baselines/run_rank_kd_4787.py"
b_args=(--cmold-topk --sonar-data "$inputs/sonar" --camera-data "$inputs/camera"
        --teacher "$inputs/teacher_raw_epoch_50.pth")
mode="${1:-all}"
case "$mode" in
    all) b_config="$run/b-cmold/preflight/resolved_config.py" ;;
    control-only) b_config="$run/b-cmold/train/resolved_config.py" ;;
    *) printf 'Usage: %s [all|control-only]\n' "$0" >&2; exit 2 ;;
esac

if [[ "$mode" == all && ! -f "$run/b-cmold/preflight/status.json" ]]; then
    "$python" -Bu "$b" preflight "${common[@]}" "${b_args[@]}" --output "$run/b-cmold/preflight" \
        > "$run/b-cmold/preflight.log" 2>&1
fi
if [[ ! -f "$run/a-sonar/preflight/status.json" ]]; then
    "$python" -Bu "$a" preflight "${common[@]}" --data "$inputs/sonar" --output "$run/a-sonar/preflight" \
        > "$run/a-sonar/preflight.log" 2>&1
fi

"$python" -B - "$run" "$b_config" "$mode" <<'PY'
import json
import sys
from pathlib import Path
from mmengine.config import Config

root = Path(sys.argv[1])
if sys.argv[3] == "control-only":
    status = json.loads((root / "b-cmold/train/status.json").read_bytes())
    assert status["status"] == "completed" and status["total_updates"] == 29950
a, b = (Config.fromfile(str(config), import_custom_modules=False)
        for config in (root / "a-sonar/preflight/resolved_config.py", sys.argv[2]))
for key in ("model", "optim_wrapper", "train_cfg", "randomness", "param_scheduler"):
    if key == "optim_wrapper":
        a[key].clip_grad.pop("error_if_nonfinite", None)
        b[key].clip_grad.pop("error_if_nonfinite", None)
    assert a[key] == b[key], key
dataset = b.train_dataloader.dataset
dataset.pop("camera_dataset")
dataset.type = a.train_dataloader.dataset.type
assert a.train_dataloader == b.train_dataloader, "train_dataloader"
val_a = next(h for h in a.custom_hooks if h.type == "WeakCoverageSonarValHook")
val_b = next(h for h in b.custom_hooks if h.type == "RankKDSonarValHook")
assert val_a.data_root == val_b.data_root
assert [h for h in a.custom_hooks if h.type == "SceneStratifiedLearningRateHook"] == [
    h for h in b.custom_hooks if h.type == "SceneStratifiedLearningRateHook"]
print("Matched A/B student, initialization, train dataloader, optimizer, and LR")
PY

if [[ "$mode" == all ]]; then
    "$python" -Bu "$b" train "${common[@]}" "${b_args[@]}" --output "$run/b-cmold/train" \
        > "$run/b-cmold/train.log" 2>&1
fi
"$python" -Bu "$a" train "${common[@]}" --data "$inputs/sonar" --output "$run/a-sonar/train" \
    > "$run/a-sonar/train.log" 2>&1

"$python" -B - "$run" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
arms = [root / arm / "train" for arm in ("a-sonar", "b-cmold")]
statuses = [json.loads((arm / "status.json").read_bytes()) for arm in arms]
assert all(s["status"] == "completed" and s["total_updates"] == 29950 for s in statuses)
assert statuses[0]["gpu"] == statuses[1]["gpu"]
comparison = {}
for epoch in (10, 20, 30, 40, 50):
    a, b = (json.loads((arm / f"monitor_val_actual_raw_epoch{epoch:03d}/metrics.json").read_bytes())
            for arm in arms)
    row = {}
    for key in ("pooled", "per_class", "per_recording"):
        left, right = a[key], b[key]
        if key == "pooled":
            left, right = {"Val445": left}, {"Val445": right}
        elif key == "per_recording":
            left, right = ({name: item["metrics"] for name, item in records.items()}
                           for records in (left, right))
        assert left.keys() == right.keys()
        row[key] = {name: {"a": left[name], "b": right[name],
                           "mAP_delta_pp": 100 * (right[name]["mAP"] - left[name]["mAP"])}
                    for name in left}
    comparison[epoch] = row
(root / "comparison.json").write_text(json.dumps(comparison, ensure_ascii=False, indent=2) + "\n",
                                     encoding="utf-8")
PY
