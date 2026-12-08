#!/usr/bin/env bash
# One-click 5-class YOLO11-L full-finetune pipeline (segment split -> train -> eval -> 12-17 v1 gates).
#
# Usage (real 12-14 data):
#   bash tools/run_5class_pipeline.sh \
#     --paired /root/pby/data/pool_5class_paired \
#     --out-data /root/pby/data/pool_5class_external \
#     --out-run /root/pby/code/VSFusionDistill/results/pool-5class-v1-2026-12-15
#
# Usage (synthetic end-to-end smoke test, zero GPU contention):
#   bash tools/run_5class_pipeline.sh --smoke --device cpu --epochs 1 \
#     --out-run /tmp/smoke_5class_run
set -euo pipefail

REPO="/root/pby/code/VSFusionDistill"
PY="$REPO/.venv-gpu/bin/python"
PAIRED=""
OUT_DATA=""
OUT_RUN=""
WEIGHTS="$REPO/yolo11l.pt"
EPOCHS=100
PATIENCE=20
BATCH=16
IMGSZ=640
DEVICE="0"
CONF="0.25"
SEED=0
SMOKE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --paired) PAIRED="$2"; shift 2 ;;
    --out-data) OUT_DATA="$2"; shift 2 ;;
    --out-run) OUT_RUN="$2"; shift 2 ;;
    --weights) WEIGHTS="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --patience) PATIENCE="$2"; shift 2 ;;
    --batch) BATCH="$2"; shift 2 ;;
    --imgsz) IMGSZ="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --conf) CONF="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --smoke) SMOKE=1; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$OUT_RUN" ]]; then
  echo "Must specify --out-run <dir>" >&2
  exit 2
fi
mkdir -p "$OUT_RUN/logs"

cd "$REPO"

if [[ "$SMOKE" -eq 1 ]]; then
  PAIRED="${PAIRED:-$OUT_RUN/synthetic_paired}"
  OUT_DATA="${OUT_DATA:-$OUT_RUN/synthetic_external}"
  echo "[1/4] Generating synthetic 5-class dataset (with 2m lock, multi-target & 4 BK-* segments) + segment split..."
  "$PY" tools/prepare_5class_dataset.py \
    --make-dummy "$PAIRED" \
    --out-external "$OUT_DATA" \
    --resplit --seed "$SEED" --size "$IMGSZ" \
    > "$OUT_RUN/logs/prepare.log" 2>&1
else
  if [[ -z "$PAIRED" || -z "$OUT_DATA" ]]; then
    echo "Must specify --paired and --out-data for real runs" >&2
    exit 2
  fi
  echo "[1/4] Segment-level split (locking *-2000-* and BK-* out of train) + YOLO export..."
  "$PY" tools/prepare_5class_dataset.py \
    --paired "$PAIRED" \
    --out-external "$OUT_DATA" \
    --seed "$SEED" --size "$IMGSZ" \
    > "$OUT_RUN/logs/prepare.log" 2>&1
fi

echo "[2/4] Training single main route: COCO-pretrained YOLO11-L full fine-tune (epochs=$EPOCHS, device=$DEVICE)..."
"$PY" tools/train_external.py \
  --arm camera --ch 3 \
  --weights "$WEIGHTS" \
  --data "$OUT_DATA/camera/data.yaml" \
  --project "$OUT_RUN/runs" --name yolo11l_coco_ft \
  --epochs "$EPOCHS" --patience "$PATIENCE" --batch "$BATCH" \
  --imgsz "$IMGSZ" --workers 0 --device "$DEVICE" --seed "$SEED" \
  > "$OUT_RUN/logs/train.log" 2>&1

BEST_PT="$OUT_RUN/runs/yolo11l_coco_ft/weights/best.pt"
if [[ ! -f "$BEST_PT" ]]; then
  BEST_PT="$OUT_RUN/runs/yolo11l_coco_ft/weights/last.pt"
fi

echo "[3/4] Evaluating held-out val split (per-class AP50 + mAP; test split remains sealed)..."
"$PY" tools/eval_external.py \
  --arm camera --scope val_segment_heldout \
  --weights "$BEST_PT" \
  --data "$OUT_DATA/camera/data.yaml" \
  --imgsz "$IMGSZ" --device "$DEVICE" --batch "$BATCH" \
  --out "$OUT_RUN/eval_val_ap.json" \
  > "$OUT_RUN/logs/eval_ap.log" 2>&1

N_VAL_SEGS=$("$PY" -c "import json; m=json.load(open('$PAIRED/split_manifest.json')); print(sum(1 for v in m['segments'].values() if v=='val'))")

echo "[4/4] Running 12-17 v1 3-gate evaluator (no 0-box class, >=3 IoU>=0.3 frames/class, pure-bg FP <10%)..."
"$PY" tools/eval_5class_v1_gate.py \
  --weights "$BEST_PT" \
  --data "$OUT_DATA/camera/data.yaml" \
  --conf "$CONF" --iou 0.30 --imgsz "$IMGSZ" --device "$DEVICE" \
  --n-segments "$N_VAL_SEGS" \
  --out-json "$OUT_RUN/v1_gate_report.json" \
  --out-csv "$OUT_RUN/v1_gate_per_class.csv" \
  > "$OUT_RUN/logs/eval_gate.log" 2>&1

echo "PIPELINE_OK out_run=$OUT_RUN weights=$BEST_PT val_segments=$N_VAL_SEGS"
