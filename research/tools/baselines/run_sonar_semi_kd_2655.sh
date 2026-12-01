#!/usr/bin/env bash
# Label-scarce Train2655 cross-modal KD queue (plan: experiment/plans/sonar-2655-label-scarce-kd.md).
# Order: seed-0 baseline -> room gate -> seed-0 KD arms -> seeds 1, 2 -> summarize.
# Each finished step leaves <step>.ok; rerunning skips finished steps. A step that fails twice stops the queue.
# Progress lives in <root>/<seed>/<arm>/train/status.json (updated every 20 steps), not in stdout.
#
# Required environment:
#   ROOT    output root (fresh or a previous run of this script); protocol.md and split.json are copied in
#   DATA    staged Train2655/Val885 sonar data (run_sonar_teacher_cmold_2655.py stage)
#   CAMERA  Train2655 camera-M teacher run (contains train/status.json, train/raw_epoch_50.pth, data/)
#   REPO    model repository (aodet, configs), INIT  YOLOX-S COCO checkpoint
#   ORACLE  metrics.json of the full-label A+mirror seed-0 run at epoch 50 (gate reference)
#   PY      python of the GPU environment
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
: "${ROOT:?}" "${DATA:?}" "${CAMERA:?}" "${REPO:?}" "${INIT:?}" "${ORACLE:?}" "${PY:?}"
mkdir -p "$ROOT"
test -f "$ROOT/protocol.md" || cp "$here/../../experiment/plans/sonar-2655-label-scarce-kd.md" "$ROOT/protocol.md"
test -f "$ROOT/split.json" || { echo "missing $ROOT/split.json (sonar_label_split_2655.py)"; exit 2; }
cd "$here"

common=(--data "$DATA" --repo "$REPO" --checkpoint "$INIT" --camera "$CAMERA" --split "$ROOT/split.json"
        --plan "$ROOT/protocol.md")

step() {  # step <name> <command...>
  local name="$1"; shift
  local ok="$ROOT/ok/$name.ok"
  mkdir -p "$ROOT/ok" "$ROOT/logs"
  [[ -f "$ok" ]] && return 0
  for attempt in 1 2; do
    echo "$(date -Is) start $name attempt $attempt" | tee -a "$ROOT/logs/queue.log"
    if "$@" >>"$ROOT/logs/$name.log" 2>&1; then
      touch "$ok"; echo "$(date -Is) done $name" | tee -a "$ROOT/logs/queue.log"; return 0
    fi
    echo "$(date -Is) failed $name attempt $attempt" | tee -a "$ROOT/logs/queue.log"
    # a failed attempt keeps its work dir as evidence; the retry uses a fresh one
    for d in "$ROOT"/seed-*/*/preflight "$ROOT"/seed-*/*/train; do
      [[ -d "$d" && ! -f "$d/.kept" && "$(${PY} -c "import json,sys;print(json.load(open(sys.argv[1]))['status'])" "$d/status.json" 2>/dev/null || echo none)" == failed ]] \
        && mv "$d" "$d.failed-$(date +%s)" || true
    done
  done
  echo "$(date -Is) STOP: $name failed twice" | tee -a "$ROOT/logs/queue.log"; exit 1
}

arm_run() {  # arm_run <mode> <seed> <arm>
  "$PY" -B -u run_sonar_semi_kd_2655.py "$1" --arm "$3" --seed "$2" "${common[@]}" \
    --work-dir "$ROOT/seed-$2/$3/$1"
}

preflights() {
  local seed="$1"
  for arm in none paired shuffled; do step "preflight-s$seed-$arm" arm_run preflight "$seed" "$arm"; done
  step "check-s$seed" "$PY" -B -c "
import sys; from pathlib import Path; sys.path.insert(0, '.')
from run_sonar_semi_kd_2655 import check_preflights; print(check_preflights(Path('$ROOT'), $seed))"
}

preflights 0
step train-s0-none arm_run train 0 none
step gate "$PY" -B run_sonar_semi_kd_2655.py gate --root "$ROOT" --oracle "$ORACLE"
if ! "$PY" -B -c "import json,sys; sys.exit(0 if json.load(open('$ROOT/gate.json'))['passed'] else 1)"; then
  echo "$(date -Is) STOP: gate not passed, see $ROOT/gate.json (no KD arm started)" | tee -a "$ROOT/logs/queue.log"
  exit 0
fi
for arm in paired shuffled; do step "train-s0-$arm" arm_run train 0 "$arm"; done
for seed in 1 2; do
  preflights "$seed"
  for arm in none paired shuffled; do step "train-s$seed-$arm" arm_run train "$seed" "$arm"; done
done
step summarize "$PY" -B run_sonar_semi_kd_2655.py summarize --root "$ROOT" --oracle "$ORACLE"
cat "$ROOT/comparison.json" | "$PY" -c "import json,sys; print(json.dumps(json.load(sys.stdin)['verdict'], indent=1))"
