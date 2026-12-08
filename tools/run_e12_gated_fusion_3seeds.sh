#!/usr/bin/env bash
set -euo pipefail

REPO="/root/pby/code/VSFusionDistill"
PY="${REPO}/.venv-gpu/bin/python"
CFG="${REPO}/configs/f2/e12_frozen_echo_gated_bearing_yoloxs.py"
PREFIX="work_dirs/e12_frozen_echo_gated_bearing_yoloxs"
OUT_DIR="/root/.dsh/bot/workspace/水下声光/03-感知/门控融合头-3种子实测-2026-12-08"

cd "${REPO}"
mkdir -p "${OUT_DIR}"

echo "[$(date '+%F %T')] Starting E12 3-seed frozen-backbone echo-gated bearing fusion pipeline"

for SEED in 0 1 2; do
    WDIR="${REPO}/${PREFIX}_seed${SEED}"
    mkdir -p "${WDIR}"
    if [[ ! -f "${WDIR}/epoch_65.pth" ]]; then
        echo "[$(date '+%F %T')] === Training seed ${SEED} (65 epochs) ==="
        "${PY}" tools/train.py "${CFG}" \
            --work-dir "${WDIR}" \
            --seed "${SEED}" \
            --val-interval 10 \
            > "${WDIR}/train.stdout" 2>&1
    else
        echo "[$(date '+%F %T')] Seed ${SEED} epoch_65.pth already exists, skipping train."
    fi

    echo "[$(date '+%F %T')] === Evaluating seed ${SEED} on val (d0/d2/d4/dinf) ==="
    "${PY}" tools/test.py "${CFG}" "${WDIR}/epoch_65.pth" \
        --out-dir "${WDIR}/eval_val" \
        --levels d0 d2 d4 dinf \
        --split val \
        > "${WDIR}/eval_val.stdout" 2>&1
done

echo "[$(date '+%F %T')] === Aggregating 3 seeds + plotting figures ==="
"${PY}" tools/eval_e12_and_plot.py \
    --work-prefix "${PREFIX}" \
    --seeds 0 1 2 \
    --out-dir "${OUT_DIR}" \
    > "${OUT_DIR}/aggregate_plot.log" 2>&1

echo "[$(date '+%F %T')] ALL_E12_3SEEDS_DONE"
