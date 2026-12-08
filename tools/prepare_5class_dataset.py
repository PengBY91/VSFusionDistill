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


def _segment_key(row: dict) -> str:
    seg = (row.get("segment_id") or "").strip()
    if seg:
        return seg
    return (row.get("recording") or "").strip()


def is_pure_bg_segment(seg_id: str, seg_type: str = "") -> bool:
    """Pure-background threshold segments (BK-*) must not enter training."""
    s_up = seg_id.upper()
    t_low = seg_type.strip().lower()
    if s_up.startswith("BK-"):
        return True
    if t_low in ("pure_bg", "pure_background", "纯背景段"):
        return True
    return False


def is_eval_only_2m_segment(seg_id: str, seg_type: str = "") -> bool:
    """2.0 m segments (T*-ON-2000-*) are reserved for detection eval by default."""
    s_up = seg_id.upper()
    t_low = seg_type.strip().lower()
    if "-2000-" in s_up or s_up.endswith("-2000"):
        return True
    if t_low in ("eval_2m", "detect_eval_only", "检测专用"):
        return True
    return False


def _segment_class_group(seg_id: str) -> str:
    """Group key for stratified segment split (e.g. T1..T5, MULTI, BG)."""
    head = seg_id.upper().split("-")[0]
    if head in ("T1", "T2", "T3", "T4", "T5", "MULTI", "BG", "BK"):
        return head
    return "OTHER"


def recording_level_split(
    rows: list[dict],
    seed: int = 0,
    ratios=(0.7, 0.2, 0.1),
    lock_2m_eval: bool = True,
    lock_bk_eval: bool = True,
) -> dict[str, str]:
    """Assign each segment to train / val / test with zero cross-split leakage.

    - ``*-2000-*`` ("检测专用") segments are locked to ``test`` by default so
      they never enter training.
    - ``BK-*`` ("纯背景段") segments are locked to ``val`` by default so they
      serve threshold calibration & background FP gating without entering train.
    - Remaining segments are split per class group (T1..T5, MULTI, BG) so every
      class keeps at least 1 segment in val when >=2 trainable segments exist.
    """
    seg_types: dict[str, str] = {}
    for r in rows:
        seg = _segment_key(r)
        if not seg:
            raise SystemExit(f"Missing segment_id/recording for sample {r.get('sample_id')}")
        seg_types.setdefault(seg, (r.get("segment_type") or "").strip())

    mapping: dict[str, str] = {}
    trainable_by_grp: dict[str, list[str]] = defaultdict(list)
    for seg in sorted(seg_types):
        st = seg_types[seg]
        if lock_2m_eval and is_eval_only_2m_segment(seg, st):
            mapping[seg] = "test"
        elif lock_bk_eval and is_pure_bg_segment(seg, st):
            mapping[seg] = "val"
        else:
            trainable_by_grp[_segment_class_group(seg)].append(seg)

    total_trainable = sum(len(v) for v in trainable_by_grp.values())
    if total_trainable < 2:
        raise SystemExit(
            f"Need at least 2 trainable segments for train/val split, got {total_trainable}"
        )

    rng = random.Random(seed)
    val_ratio = ratios[1] / max(1e-9, ratios[0] + ratios[1] + ratios[2])
    test_ratio = ratios[2] / max(1e-9, ratios[0] + ratios[1] + ratios[2])

    for grp in sorted(trainable_by_grp):
        segs = list(trainable_by_grp[grp])
        rng.shuffle(segs)
        n = len(segs)
        if n == 1:
            mapping[segs[0]] = "train"
            continue
        n_val = max(1, int(round(n * val_ratio)))
        n_test = int(round(n * test_ratio)) if test_ratio > 0 else 0
        if n_val + n_test >= n:
            n_val = 1
            n_test = 0 if n == 2 else min(n_test, n - 2)
        n_train = n - n_val - n_test
        for i, seg in enumerate(segs):
            if i < n_train:
                mapping[seg] = "train"
            elif i < n_train + n_val:
                mapping[seg] = "val"
            else:
                mapping[seg] = "test"
    return mapping


def audit_split(
    rows: list[dict],
    allow_2m_in_train: bool = False,
    allow_bk_in_train: bool = False,
) -> dict:
    seg_splits = defaultdict(set)
    split_frames = Counter()
    eval_2m_in_train = []
    bk_in_train = []
    for r in rows:
        seg = _segment_key(r)
        st = (r.get("segment_type") or "").strip()
        sp = r.get("split", "").strip()
        if sp not in ("train", "val", "test"):
            raise SystemExit(f"Invalid split {sp!r} for sample {r.get('sample_id')}")
        seg_splits[seg].add(sp)
        split_frames[sp] += 1
        if not allow_2m_in_train and sp == "train" and is_eval_only_2m_segment(seg, st):
            eval_2m_in_train.append(seg)
        if not allow_bk_in_train and sp == "train" and is_pure_bg_segment(seg, st):
            bk_in_train.append(seg)
    leaked = {seg: sorted(sps) for seg, sps in seg_splits.items() if len(sps) > 1}
    if leaked:
        raise SystemExit(f"Segment leakage detected across splits: {leaked}")
    if eval_2m_in_train:
        raise SystemExit(
            f"2.0 m eval-only segments placed in train (pass --allow-2m-in-train to override): "
            f"{sorted(set(eval_2m_in_train))}"
        )
    if bk_in_train:
        raise SystemExit(
            f"Pure-background segments (BK-*) placed in train: {sorted(set(bk_in_train))}"
        )
    segs_per_split = dict(Counter(next(iter(sps)) for sps in seg_splits.values()))
    return {
        "n_segments": len(seg_splits),
        "n_recordings": len(seg_splits),
        "segments_per_split": segs_per_split,
        "recordings_per_split": segs_per_split,
        "valid_frames_per_split": dict(split_frames),
        "frames_per_split": dict(split_frames),
    }


def make_dummy_paired(dst_dir: str, frames_per_seg: int = 3) -> None:
    """Create a synthetic 5-class paired dataset covering:
    - 5 classes x 3 trainable segments (R1 0.75/1.0m + S1 60s WRAP)
    - 5 classes x 1 eval-only 2.0m segment (T*-ON-2000-01, locked to sealed test)
    - 2 multi-target-in-frame segments (MULTI-ON-1000-01 / 02)
    - 4 pure-background segments (BK-ON/OFF/BUBBLE/WALL-01, locked out of train)
    """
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

    seg_specs = []
    for cid in range(1, 6):
        seg_specs.append((f"T{cid}-ON-0750-01", "正式", [cid]))
        seg_specs.append((f"T{cid}-ON-1000-01", "正式", [cid]))
        seg_specs.append((f"T{cid}-ON-WRAP-01", "补充", [cid]))
        seg_specs.append((f"T{cid}-ON-2000-01", "检测专用", [cid]))
    seg_specs.append(("MULTI-ON-1000-01", "多目标同框", [1, 2, 3]))
    seg_specs.append(("MULTI-ON-1500-01", "多目标同框", [3, 4, 5]))
    for bk in ("BK-ON-01", "BK-OFF-01", "BK-BUBBLE-01", "BK-WALL-01"):
        seg_specs.append((bk, "纯背景段", []))

    for seg_id, seg_type, cids in seg_specs:
        for f_idx in range(frames_per_seg):
            sid = f"{seg_id}_{f_idx:04d}"
            W_c, H_c = 640, 360
            W_s, H_s = 864, 432
            c_img = rng.integers(20, 70, size=(H_c, W_c, 3), dtype=np.uint8)
            s_img = rng.integers(10, 35, size=(H_s, W_s), dtype=np.uint8)
            for k, cid in enumerate(cids):
                x, y, w, h = 60 + 100 * ((cid - 1 + k) % 5), 70 + 35 * k, 80, 80
                cv2.rectangle(c_img, (x, y), (x + w, y + h), (40 * cid, 180, 220), -1)
                cam["annotations"].append({
                    "id": ann_id_c, "image_id": img_id, "category_id": cid,
                    "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0,
                })
                ann_id_c += 1
                has_echo = (f_idx != frames_per_seg - 1)
                if has_echo:
                    sx, sy, sw, sh = 100 + 120 * ((cid - 1 + k) % 5), 140, 56, 44
                    cv2.rectangle(s_img, (sx, sy), (sx + sw, sy + sh), 220, -1)
                    son["annotations"].append({
                        "id": ann_id_s, "image_id": img_id, "category_id": cid,
                        "bbox": [sx, sy, sw, sh], "area": sw * sh, "iscrowd": 0,
                        "source": "blob",
                    })
                    ann_id_s += 1
            cv2.imwrite(os.path.join(dst_dir, "images/camera", sid + ".jpg"), c_img)
            cam["images"].append({"id": img_id, "file_name": sid + ".jpg",
                                  "width": W_c, "height": H_c})
            cv2.imwrite(os.path.join(dst_dir, "images/sonar", sid + ".png"), s_img)
            son["images"].append({"id": img_id, "file_name": sid + ".png",
                                  "width": W_s, "height": H_s})
            meta_rows.append({
                "sample_id": sid,
                "segment_id": seg_id,
                "recording": seg_id,
                "segment_type": seg_type,
                "camera_image_id": img_id,
                "sonar_image_id": img_id,
            })
            img_id += 1

    with open(os.path.join(dst_dir, "camera.json"), "w") as f:
        json.dump(cam, f, indent=2)
    with open(os.path.join(dst_dir, "sonar.json"), "w") as f:
        json.dump(son, f, indent=2)
    with open(os.path.join(dst_dir, "frame_meta.csv"), "w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "sample_id", "segment_id", "recording", "segment_type",
                "camera_image_id", "sonar_image_id",
            ],
        )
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
    ap.add_argument("--allow-2m-in-train", action="store_true",
                    help="explicitly allow T*-ON-2000-* segments in train "
                         "(disabled by default per 12-14 eval-only rule)")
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
        seg_map = recording_level_split(
            rows,
            seed=args.seed,
            lock_2m_eval=not args.allow_2m_in_train,
        )
        for r in rows:
            r["split"] = seg_map[_segment_key(r)]
        fieldnames = list(rows[0].keys())
        if "split" not in fieldnames:
            fieldnames.append("split")
        with open(meta_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)
        with open(os.path.join(paired_dir, "split_manifest.json"), "w") as f:
            json.dump(
                {
                    "seed": args.seed,
                    "lock_2m_eval": not args.allow_2m_in_train,
                    "segments": seg_map,
                    "recordings": seg_map,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )

    audit = audit_split(rows, allow_2m_in_train=args.allow_2m_in_train)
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
