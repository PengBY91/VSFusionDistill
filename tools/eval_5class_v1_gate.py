#!/usr/bin/env python3
"""12-17 first-version 5-class detector pass/fail gate evaluator.

Enforces the three hard "runnable v1" gates defined for 12-17 (instead of total mAP):
  1. No class has 0 predicted boxes across the held-out segment validation set.
  2. Every class has >= 3 distinct frames with a matching-class box at IoU >= 0.30.
  3. Pure-background frames have a false-positive frame rate < 10.0%.

Reports per-class recall, per-class false positives, and segment/frame counts
(always in "segments N / valid frames M" form).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Mapping, Sequence

import cv2
import yaml

CLASS_NAMES_5 = {
    0: "dummy",
    1: "sphere",
    2: "cube",
    3: "oil_drum",
    4: "cable",
}


def compute_iou_xyxy(a: Sequence[float], b: Sequence[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def evaluate_v1_gates(
    gt_by_frame: Mapping[str, Sequence[tuple[int, tuple[float, float, float, float]]]],
    pred_by_frame: Mapping[str, Sequence[tuple[int, float, tuple[float, float, float, float]]]],
    *,
    class_names: Mapping[int, str] = CLASS_NAMES_5,
    iou_thresh: float = 0.30,
    min_good_frames: int = 3,
    max_bg_fp_rate: float = 0.10,
    n_segments: int = 0,
) -> dict:
    """Evaluate all three 12-17 v1 gates on pre-extracted GT and predictions."""
    cids = sorted(class_names.keys())
    per_cls = {
        cid: {
            "class_id": cid,
            "class_name": class_names[cid],
            "gt_frames": 0,
            "gt_boxes": 0,
            "pred_boxes": 0,
            "good_frames_iou": 0,
            "tp_boxes": 0,
            "fp_boxes": 0,
            "frame_recall_at_iou": 0.0,
        }
        for cid in cids
    }

    bg_frames_total = 0
    bg_frames_with_fp = 0
    all_frames = sorted(set(gt_by_frame.keys()) | set(pred_by_frame.keys()))

    for fid in all_frames:
        gts = list(gt_by_frame.get(fid, ()))
        preds = list(pred_by_frame.get(fid, ()))

        if not gts:
            bg_frames_total += 1
            if preds:
                bg_frames_with_fp += 1
            for cid, _sc, _box in preds:
                if cid in per_cls:
                    per_cls[cid]["pred_boxes"] += 1
                    per_cls[cid]["fp_boxes"] += 1
            continue

        # Count GT frames & boxes per class
        gt_by_cls: dict[int, list[tuple[float, float, float, float]]] = {c: [] for c in cids}
        for cid, gbox in gts:
            if cid in gt_by_cls:
                gt_by_cls[cid].append(gbox)
        for cid, gboxes in gt_by_cls.items():
            if gboxes:
                per_cls[cid]["gt_frames"] += 1
                per_cls[cid]["gt_boxes"] += len(gboxes)

        # Match predictions per class (greedy by confidence descending)
        pred_by_cls: dict[int, list[tuple[float, tuple[float, float, float, float]]]] = {
            c: [] for c in cids
        }
        for cid, sc, pbox in preds:
            if cid in pred_by_cls:
                pred_by_cls[cid].append((sc, pbox))

        for cid in cids:
            gboxes = gt_by_cls[cid]
            pboxes = sorted(pred_by_cls[cid], key=lambda x: x[0], reverse=True)
            per_cls[cid]["pred_boxes"] += len(pboxes)
            used_gt = [False] * len(gboxes)
            frame_has_good = False
            for _sc, pbox in pboxes:
                best_iou = 0.0
                best_j = -1
                for j, gbox in enumerate(gboxes):
                    if used_gt[j]:
                        continue
                    iou = compute_iou_xyxy(pbox, gbox)
                    if iou > best_iou:
                        best_iou = iou
                        best_j = j
                if best_j >= 0 and best_iou >= iou_thresh:
                    used_gt[best_j] = True
                    per_cls[cid]["tp_boxes"] += 1
                    frame_has_good = True
                else:
                    per_cls[cid]["fp_boxes"] += 1
            if frame_has_good:
                per_cls[cid]["good_frames_iou"] += 1

    for cid in cids:
        gt_f = per_cls[cid]["gt_frames"]
        per_cls[cid]["frame_recall_at_iou"] = (
            round(per_cls[cid]["good_frames_iou"] / gt_f, 4) if gt_f > 0 else 0.0
        )

    zero_box_classes = [per_cls[c]["class_name"] for c in cids if per_cls[c]["pred_boxes"] == 0]
    under_min_good_classes = [
        per_cls[c]["class_name"]
        for c in cids
        if per_cls[c]["good_frames_iou"] < min_good_frames
    ]
    bg_fp_rate = (bg_frames_with_fp / bg_frames_total) if bg_frames_total > 0 else None

    gate1_no_zero_class = len(zero_box_classes) == 0
    gate2_min_good_frames = len(under_min_good_classes) == 0
    gate3_bg_fp_ok = (bg_fp_rate < max_bg_fp_rate) if bg_fp_rate is not None else False
    overall_pass = gate1_no_zero_class and gate2_min_good_frames and gate3_bg_fp_ok

    return {
        "overall_pass": overall_pass,
        "gates": {
            "gate1_no_zero_box_class": gate1_no_zero_class,
            "zero_box_classes": zero_box_classes,
            "gate2_min_good_frames_iou": gate2_min_good_frames,
            "iou_thresh": iou_thresh,
            "min_good_frames": min_good_frames,
            "under_min_good_classes": under_min_good_classes,
            "gate3_bg_fp_rate_lt_10pct": gate3_bg_fp_ok,
            "max_bg_fp_rate": max_bg_fp_rate,
            "bg_frames_total": bg_frames_total,
            "bg_frames_with_fp": bg_frames_with_fp,
            "bg_fp_rate": round(bg_fp_rate, 4) if bg_fp_rate is not None else None,
        },
        "scope": {
            "n_segments": n_segments,
            "n_valid_frames": len(all_frames),
            "n_bg_frames": bg_frames_total,
        },
        "per_class": [per_cls[c] for c in cids],
    }


def _load_yolo_gt(img_dir: Path, lbl_dir: Path) -> dict[str, list[tuple[int, tuple[float, float, float, float]]]]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    gt: dict[str, list[tuple[int, tuple[float, float, float, float]]]] = {}
    for p in sorted(img_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in exts:
            continue
        im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if im is None:
            continue
        h, w = im.shape[:2]
        lp = lbl_dir / f"{p.stem}.txt"
        boxes: list[tuple[int, tuple[float, float, float, float]]] = []
        if lp.exists():
            for line in lp.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cid = int(float(parts[0]))
                cx, cy, bw, bh = [float(v) for v in parts[1:5]]
                x1 = (cx - bw * 0.5) * w
                y1 = (cy - bh * 0.5) * h
                x2 = (cx + bw * 0.5) * w
                y2 = (cy + bh * 0.5) * h
                boxes.append((cid, (x1, y1, x2, y2)))
        gt[p.name] = boxes
    return gt


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate 12-17 5-class v1 runnable gates.")
    ap.add_argument("--weights", required=True, help="YOLO weights path (.pt)")
    ap.add_argument("--data", required=True, help="YOLO data.yaml (uses val split)")
    ap.add_argument("--conf", type=float, default=0.25, help="Operating confidence threshold")
    ap.add_argument("--iou", type=float, default=0.30, help="Gate-2 IoU threshold (default 0.30)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--n-segments", type=int, default=0, help="Number of held-out val segments")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-csv", default="")
    args = ap.parse_args()

    from ultralytics import YOLO

    cfg = yaml.safe_load(open(args.data, encoding="utf-8"))
    base = Path(cfg.get("path", os.path.dirname(os.path.abspath(args.data))))
    val_rel = Path(cfg["val"])
    img_dir = val_rel if val_rel.is_absolute() else base / val_rel
    lbl_dir = img_dir.parent / "labels"

    raw_names = cfg["names"]
    class_names = (
        {i: str(n) for i, n in enumerate(raw_names)}
        if isinstance(raw_names, list)
        else {int(k): str(v) for k, v in raw_names.items()}
    )

    gt_by_frame = _load_yolo_gt(img_dir, lbl_dir)
    model = YOLO(args.weights)
    pred_by_frame: dict[str, list[tuple[int, float, tuple[float, float, float, float]]]] = {}
    for fname in sorted(gt_by_frame.keys()):
        res = model.predict(
            source=str(img_dir / fname),
            imgsz=args.imgsz,
            conf=args.conf,
            device=args.device,
            verbose=False,
        )[0]
        preds = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.detach().cpu().numpy()
            confs = res.boxes.conf.detach().cpu().numpy()
            clss = res.boxes.cls.detach().cpu().numpy()
            for (x1, y1, x2, y2), sc, cid in zip(xyxy, confs, clss):
                preds.append((int(cid), float(sc), (float(x1), float(y1), float(x2), float(y2))))
        pred_by_frame[fname] = preds

    report = evaluate_v1_gates(
        gt_by_frame,
        pred_by_frame,
        class_names=class_names,
        iou_thresh=args.iou,
        n_segments=args.n_segments,
    )
    report["weights"] = args.weights
    report["data"] = args.data
    report["conf"] = args.conf

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.out_csv:
        out_csv = Path(args.out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(report["per_class"][0].keys()))
            w.writeheader()
            w.writerows(report["per_class"])

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
