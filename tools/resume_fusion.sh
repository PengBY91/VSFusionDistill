#!/bin/bash
cd /root/pby/code/VSFusionDistill
.venv-gpu/bin/python - <<'PY'
from ultralytics import YOLO
m = YOLO("/root/pby/code/VSFusionDistill/results/external-2026-12-08/runs/fusion/weights/last.pt")
m.train(resume=True)
PY
echo "RESUME_DONE rc=$?" >> /tmp/resume_fusion.log
