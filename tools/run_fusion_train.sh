#!/bin/bash
cd /root/pby/code/VSFusionDistill
.venv-gpu/bin/python tools/train_external.py --arm fusion --epochs 100 --batch 16 --workers 0 --name fusion > /tmp/train_fusion.log 2>&1
echo "FUSION_DONE rc=$?" >> /tmp/chain_fusion.log
