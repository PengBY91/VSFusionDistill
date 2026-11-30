#!/usr/bin/env bash
set -euo pipefail
export PATH="/usr/lib/wsl/lib:$PATH"
export PYTHONDONTWRITEBYTECODE=1
root=/root/wzl/camera-precision-cause-controls
cd "$root"
export TMPDIR="$root/worker-tmp"
python=/root/pby/code/VSFusionDistill/.venv-gpu/bin/python
exec > bn-launch.log 2>&1
for ((check=0; check<90; check++)); do
    if grep -qx completed launch.log && [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then
        for panel in p1 p2; do
            "$python" -B -u experiment-bn.py "$panel" bn > "$panel-bn.log" 2>&1
        done
        echo completed
        exit 0
    fi
    sleep 10
done
exit 1
