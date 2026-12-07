"""Prepare a 5-class competition paired dataset (camera + sonar) and export
YOLO 3-arm directories ready for ``tools/train_external.py`` and
``tools/eval_external.py``.

Five competition classes (fixed ID order, matching
``A-5类目标检测第一版计划-2026-11-28.md:24-30,69`` and
``2026-national-underwater-robotics-competition-rules-analysis.md:38-42``):
  - COCO category_id 1 -> YOLO id 0: ``dummy`` (假人)
  - COCO category_id 2 -> YOLO id 1: ``sphere`` (球体)
  - COCO category_id 3 -> YOLO id 2: ``cube`` (方块)
  - COCO category_id 4 -> YOLO id 3: ``oil_drum`` (空油桶)
  - COCO category_id 5 -> YOLO id 4: ``cable`` (海底线缆)
  - COCO category_id 0 (or iscrowd=1): ignored

Expected raw directory layout (once pool recordings are annotated in CVAT):
    <raw_dir>/
      camera.json          # COCO format, categories id 1..5 (optional 0=ignore)
      sonar.json           # COCO format, same image stems or paired via pairs.csv
      frame_meta.csv       # sample_id,recording,camera_image_id,sonar_image_id[,split]
      images/
        camera/<sample_id>.jpg|.png
        sonar/<sample_id>.png|.jpg|.pgm

If ``frame_meta.csv`` has no ``split`` column (or ``--resplit`` is passed),
this script performs a deterministic **recording-level** stratified split
(default 60% train / 20% val / 20% test, zero recording leakage across splits)
and writes ``split_manifest.json`` + updated ``frame_meta.csv``.

Smoke-test mode (no real pool data needed):
    python tools/prepare_5class_dataset.py --make-dummy /tmp/dummy_5class_paired \\
        --out-external /tmp/dummy_5class_external
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import subprocess
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np

COMPETITION_5_CLASSES = [
    {"id": 1, "name": "dummy", "zh": "假人"},
    {"id": 2, "name": "sphere", "zh": "球体"},
    {"id": 3, "name": "cube", "zh": "方块"},
    {"id": 4, "name": "oil_drum", "zh": "空油桶"},
    {"id": 5, "name": "cable", "zh": "海底线缆"},
]

ZH_TO_EN = {c["zh"]: c["name"] for c in COMPETITION_5_CLASSES}
EN_TO_ID = {c["name"]: c["id"] for c in COMPETITION_5_CLASSES}


def validate_categories(coco_dict: dict, side: str) -> None:
    cats = {int(c["id"]): c["name"] for c in coco_dict.get("categories", [])}
    missing = []
    for spec in COMPETITION_5_CLASSES:
        cid = spec["id"]
        if cid not in cats:
            missing.append(f"{cid}:{spec['name']}({spec['zh']})")
            continue
        actual = cats[cid]
        if actual not in (spec["name"], spec["zh"]):
            raise SystemExit(
                f"[{side}] category id {cid} expected {spec['name']}/{spec['zh']}, "
                f"got {actual!r}"
            )
    if missing:
        raise SystemExit(f"[{side}] missing competition categories: {missing}")


def recording_level_split(rows: list[dict], seed: int = 0,
                          ratios=(0.6, 0.2, 0.2)) -> dict[str, str]:
    """Assign each recording to train / val / test with zero cross-split leakage."""
    recs = sorted({r["recording"] for r in rows})
    if len(recs) < 3:
        raise SystemExit(
            f"Need at least 3 recordings for train/val/test split, got {len(recs)}"
        )
    rng = random.Random(seed)
    recs_shuf = list(recs)
    rng.shuffle(recs_shuf)
    n = len(recs_shuf)
    n_test = max(1, int(round(n * ratios[2])))
    n_val = max(1, int(round(n * ratios[1])))
    if n_test + n_val >= n:
        n_test = 1
        n_val = 1
    n_train = n - n_val - n_test
    mapping = {}
    for i, rec in enumerate(recs_shuf):
        if i < n_train:
            mapping[rec] = "train"
        elif i < n_train + n_val:
            mapping[rec] = "val"
        else:
            mapping[rec] = "test"
    return mapping


def audit_split(rows: list[dict]) -> dict:
    rec_splits = defaultdict(set)
    split_counts = Counter()
    for r in rows:
        sp = r.get("split", "").strip()
        if sp not in ("train", "val", "test"):
            raise SystemExit(f"Invalid split {sp!r} for sample {r.get('sample_id')}")
        rec_splits[r["recording"]].add(sp)
        split_counts[sp] += 1
    leaked = {rec: sorted(sps) for rec, sps in rec_splits.items() if len(sps) > 1}
    if leaked:
        raise SystemExit(f"Recording leakage detected across splits: {leaked}")
    return {
        "n_recordings": len(rec_splits),
        "frames_per_split": dict(split_counts),
        "recordings_per_split": dict(Counter(
            next(iter(sps)) for sps in rec_splits.values()
        )),
    }


def make_dummy_paired(dst_dir: str, n_recs: int = 5, frames_per_rec: int = 4) -> None:
    """Create a tiny synthetic 5-class paired dataset for offline smoke testing."""
    os.makedirs(os.path.join(dst_dir, "images/camera"), exist_ok=True)
    os.makedirs(os.path.join(dst_dir, "images/sonar"), exist_ok=True)
    cats = [{"id": c["id"], "name": c["name"]} for c in COMPETITION_5_CLASSES]
    cam = {"images": [], "annotations": [], "categories": cats}
    son = {"images": [], "annotations": [], "categories": cats}
    meta_rows = []

    rng = np.random.default_rng(0)
    ann_id_c = 1
    ann_id_s = 1
    img_id = 1
    for r_idx in range(n_recs):
        rec = f"2026-12-14_rec{r_idx:02d}"
        for f_idx in range(frames_per_rec):
            sid = f"{rec}_{f_idx:04d}"
            W_c, H_c = 640, 360
            W_s, H_s = 864, 432
            c_img = rng.integers(20, 80, size=(H_c, W_c, 3), dtype=np.uint8)
            s_img = rng.integers(10, 40, size=(H_s, W_s), dtype=np.uint8)
            cid = ((r_idx * frames_per_rec + f_idx) % 5) + 1
            x, y, w, h = 120 + 40 * cid, 80, 90, 90
            cv2.rectangle(c_img, (x, y), (x + w, y + h), (40 * cid, 180, 220), -1)
            cv2.imwrite(os.path.join(dst_dir, "images/camera", sid + ".jpg"), c_img)
            cam["images"].append({"id": img_id, "file_name": sid + ".jpg",
                                  "width": W_c, "height": H_c})
            cam["annotations"].append({
                "id": ann_id_c, "image_id": img_id, "category_id": cid,
                "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0,
            })
            ann_id_c += 1

            # Leave 1 frame per recording without sonar echo to test all vs blob split
            has_echo = (f_idx != frames_per_rec - 1)
            if has_echo:
                sx, sy, sw, sh = 180 + 80 * cid, 140, 60, 48
                cv2.rectangle(s_img, (sx, sy), (sx + sw, sy + sh), 220, -1)
                son["annotations"].append({
                    "id": ann_id_s, "image_id": img_id, "category_id": cid,
                    "bbox": [sx, sy, sw, sh], "area": sw * sh, "iscrowd": 0,
                    "source": "blob",
                })
                ann_id_s += 1
            cv2.imwrite(os.path.join(dst_dir, "images/sonar", sid + ".png"), s_img)
            son["images"].append({"id": img_id, "file_name": sid + ".png",
                                  "width": W_s, "height": H_s})
            meta_rows.append({
                "sample_id": sid, "recording": rec,
                "camera_image_id": img_id, "sonar_image_id": img_id,
            })
            img_id += 1

    with open(os.path.join(dst_dir, "camera.json"), "w") as f:
        json.dump(cam, f, indent=2)
    with open(os.path.join(dst_dir, "sonar.json"), "w") as f:
        json.dump(son, f, indent=2)
    with open(os.path.join(dst_dir, "frame_meta.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sample_id", "recording",
                                          "camera_image_id", "sonar_image_id"])
        w.writeheader()
        w.writerows(meta_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paired", default="",
                    help="5-class paired dataset dir (camera.json, sonar.json, "
                         "frame_meta.csv, images/)")
    ap.add_argument("--make-dummy", default="",
                    help="optional: generate a synthetic 5-class paired dataset "
                         "here for smoke testing, then process it")
    ap.add_argument("--out-external", required=True,
                    help="output dir for exported YOLO 3-arm datasets")
    ap.add_argument("--resplit", action="store_true",
                    help="re-generate recording-level 6:2:2 split even if split "
                         "column already exists")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--sonar-transpose", action="store_true",
                    help="transpose sonar (use only for UXO-style (range,beam) "
                         "matrices; omit for pool SV1213A fan images)")
    args = ap.parse_args()

    paired_dir = args.paired
    if args.make_dummy:
        make_dummy_paired(args.make_dummy)
        paired_dir = args.make_dummy
    if not paired_dir:
        raise SystemExit("Must provide --paired or --make-dummy")

    cam = json.load(open(os.path.join(paired_dir, "camera.json")))
    son = json.load(open(os.path.join(paired_dir, "sonar.json")))
    validate_categories(cam, "camera")
    validate_categories(son, "sonar")

    meta_path = os.path.join(paired_dir, "frame_meta.csv")
    rows = list(csv.DictReader(open(meta_path)))
    need_split = args.resplit or any(not r.get("split", "").strip() for r in rows)
    if need_split:
        rec_map = recording_level_split(rows, seed=args.seed)
        for r in rows:
            r["split"] = rec_map[r["recording"]]
        fieldnames = list(rows[0].keys())
        with open(meta_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)
        with open(os.path.join(paired_dir, "split_manifest.json"), "w") as f:
            json.dump({"seed": args.seed, "recordings": rec_map}, f, indent=2)

    audit = audit_split(rows)
    print("Split audit OK:", json.dumps(audit, ensure_ascii=False))

    export_script = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "export_external_data.py")
    cmd = [
        sys.executable, export_script,
        "--paired", paired_dir,
        "--out", args.out_external,
        "--size", str(args.size),
        "--arms", "camera,sonar,fusion",
    ]
    if not args.sonar_transpose:
        cmd.append("--no-sonar-transpose")
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
