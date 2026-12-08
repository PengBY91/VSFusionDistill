#!/usr/bin/env bash
set -euo pipefail

REPO="/root/pby/code/VSFusionDistill"
PY="${REPO}/.venv-gpu/bin/python"
CFG="${REPO}/configs/f2/e12_frozen_echo_gated_bearing_yoloxs.py"
WDIR="${REPO}/work_dirs/e12_frozen_echo_gated_bearing_yoloxs_seed0"
OUT_DIR="/root/.dsh/bot/workspace/水下声光/03-感知/门控融合头-种子0实测-2026-12-08"

cd "${REPO}"
mkdir -p "${WDIR}" "${OUT_DIR}"

echo "[$(date '+%F %T')] Starting E12 seed0 (150 epochs, frozen backbones + echo gate + modality drop)"
"${PY}" tools/train.py "${CFG}" \
    --work-dir "${WDIR}" \
    --seed 0 \
    > "${WDIR}/train_150ep.stdout" 2>&1

echo "[$(date '+%F %T')] Training 150 epochs finished. Running full 4-tier eval on epoch_150.pth..."
"${PY}" tools/test.py "${CFG}" "${WDIR}/epoch_150.pth" \
    --out-dir "${WDIR}/eval_val_ep150" \
    --levels d0 d2 d4 dinf \
    --split val \
    > "${WDIR}/eval_val_ep150.stdout" 2>&1

echo "[$(date '+%F %T')] E12_SEED0_150EP_ALL_DONE"
