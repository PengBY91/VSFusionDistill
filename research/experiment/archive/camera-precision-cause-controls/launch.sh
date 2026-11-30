#!/usr/bin/env bash
set -euo pipefail
export PATH="/usr/lib/wsl/lib:$PATH"
export PYTHONDONTWRITEBYTECODE=1
root=/root/wzl/camera-precision-cause-controls
cd "$root"
mkdir -p "$root/worker-tmp"
export TMPDIR="$root/worker-tmp"
python=/root/pby/code/VSFusionDistill/.venv-gpu/bin/python
exec > launch.log 2>&1
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
for panel in p1 p2; do
    for arm in parent other same inset support; do
        "$python" -B -u experiment.py "$panel" "$arm" > "$panel-$arm.log" 2>&1
    done
done
echo completed
