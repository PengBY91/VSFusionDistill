"""Evaluate an ultralytics detector on one exported UXO arm.

    python tools/eval_external.py --arm camera \
        --weights results/external-2026-12-08/runs/camera/weights/best.pt \
        --data /root/pby/data/uxo_external/camera/data.yaml \
        --out results/external-2026-12-08/eval_camera.json

Reports COCO-style AP50 / mAP50-95 (class-aware, IoU sweep as in the repo's
pycocotools evaluation), per-class AP50, mean inference latency and params.
"""

from __future__ import annotations

import argparse
import json
import os

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    m = model.val(data=args.data, imgsz=args.imgsz, batch=args.batch,
                  device=args.device, conf=args.conf, iou=args.iou,
                  plots=False, verbose=False)
    box = m.box
    names = [m.names[i] for i in sorted(m.names)]
    ap50 = box.ap50.tolist() if hasattr(box, "ap50") else []
    res = {
        "arm": args.arm,
        "weights": args.weights,
        "data": args.data,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "AP50": float(box.map50),
        "AP50_95": float(box.map),
        "AP50_per_class": dict(zip(names, ap50)),
        "precision": float(box.mp),
        "recall": float(box.mr),
        "n_images": int(len(m.speed) if m.speed else 0),
        "speed_ms_per_image": {k: float(v) for k, v in m.speed.items()}
        if isinstance(m.speed, dict) else {},
        "params_m": float(sum(p.numel() for p in model.model.parameters()) / 1e6),
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps({k: v for k, v in res.items()
                      if k not in ("AP50_per_class",)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
