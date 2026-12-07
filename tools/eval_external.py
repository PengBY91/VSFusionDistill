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
import yaml

import torch


def _count_val_frames(data_yaml: str) -> tuple[int, int]:
    """Return (total_images, non_empty_label_images) for the val split."""
    with open(data_yaml) as f:
        cfg = yaml.safe_load(f)
    base = cfg.get("path", os.path.dirname(os.path.abspath(data_yaml)))
    val_rel = cfg["val"]
    img_dir = val_rel if os.path.isabs(val_rel) else os.path.join(base, val_rel)
    if not os.path.isdir(img_dir):
        return 0, 0
    imgs = [fn for fn in os.listdir(img_dir)
            if not fn.startswith(".") and not fn.endswith(".cache")]
    lbl_dir = os.path.join(os.path.dirname(img_dir), "labels")
    n_pos = 0
    if os.path.isdir(lbl_dir):
        for fn in imgs:
            stem = os.path.splitext(fn)[0]
            lp = os.path.join(lbl_dir, stem + ".txt")
            if os.path.exists(lp) and os.path.getsize(lp) > 0:
                with open(lp) as lf:
                    if any(line.strip() for line in lf):
                        n_pos += 1
    return len(imgs), n_pos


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
    ap.add_argument("--scope", default="",
                    help="optional scope tag (e.g. all900, blob528)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from ultralytics import YOLO

    n_images, n_gt_frames = _count_val_frames(args.data)
    model = YOLO(args.weights)
    m = model.val(data=args.data, imgsz=args.imgsz, batch=args.batch,
                  device=args.device, conf=args.conf, iou=args.iou,
                  plots=False, verbose=False)
    box = m.box
    ap50 = box.ap50.tolist() if hasattr(box, "ap50") else []
    ap5095 = box.ap.tolist() if hasattr(box, "ap") else []
    p_cls = box.p.tolist() if hasattr(box, "p") else []
    r_cls = box.r.tolist() if hasattr(box, "r") else []
    ap_idx = [int(i) for i in getattr(box, "ap_class_index", range(len(ap50)))]
    res = {
        "arm": args.arm,
        "scope": args.scope or ("all" if n_images != n_gt_frames else "pos_only"),
        "weights": args.weights,
        "data": args.data,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "n_images": n_images,
        "n_gt_frames": n_gt_frames,
        "AP50": float(box.map50),
        "AP50_95": float(box.map),
        "AP50_per_class": {m.names[c]: float(v) for c, v in zip(ap_idx, ap50)},
        "AP50_95_per_class": {m.names[c]: float(v) for c, v in zip(ap_idx, ap5095)},
        "P_per_class": {m.names[c]: float(v) for c, v in zip(ap_idx, p_cls)},
        "R_per_class": {m.names[c]: float(v) for c, v in zip(ap_idx, r_cls)},
        "precision": float(box.mp),
        "recall": float(box.mr),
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
