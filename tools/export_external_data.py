"""Export the paired UXO split to YOLO-format data for external baselines.

Three arms, one shared split (frame_meta ``split``: train=1650, val=900):

* ``camera``  640x640 stretched camera frames + camera GT boxes
* ``sonar``   640x640 stretched sonar frames (range horizontal) + blob GT
* ``fusion``  640x640x4 .npy: sonar grey (3ch) + camera grey as 4th channel,
               labels in sonar space (blob GT)

Frames without a measured echo get an empty label file (they are
backgrounds in training; evaluation only scores frames with blob boxes).

Read-only over ``data/paired/uxo_full``; writes to ``--out``.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os

import cv2
import numpy as np


def _resolve_image(base_dir: str, sid: str, exts: tuple[str, ...]) -> str | None:
    for ext in exts:
        p = os.path.join(base_dir, sid + ext)
        if os.path.exists(p):
            return p
    return None


def _write_yaml(path: str, root: str, val_sub: str, names: list[str],
                channels: int | None = None) -> None:
    lines = [
        f"path: {root}",
        "train: train/images",
        f"val: {val_sub}/images",
    ]
    if channels is not None:
        lines.append(f"channels: {channels}")
    lines.append(f"nc: {len(names)}")
    lines.append(f"names: {json.dumps(names, ensure_ascii=False)}")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def to_yolo(x, y, w, h, W, H):
    return (x + w / 2) / W, (y + h / 2) / H, w / W, h / H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paired", default="data/paired/uxo_full")
    ap.add_argument("--out", default="/root/pby/data/uxo_external")
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--arms", default="camera,sonar,fusion")
    ap.add_argument("--no-sonar-transpose", action="store_true",
                    help="keep sonar orientation as-is (use for Cartesian fan "
                         "images such as pool SV1213A; omit for UXO polar "
                         "(range, beam) matrices)")
    ap.add_argument("--sonar-gt-source", default="auto",
                    choices=["auto", "blob", "all"],
                    help="filter sonar annotations by source=='blob' ('auto' "
                         "uses 'blob' if present in sonar.json else 'all')")
    args = ap.parse_args()

    meta = list(csv.DictReader(open(os.path.join(args.paired, "frame_meta.csv"))))
    cam = json.load(open(os.path.join(args.paired, "camera.json")))
    son = json.load(open(os.path.join(args.paired, "sonar.json")))

    cats_sorted = sorted(cam["categories"], key=lambda c: int(c["id"]))
    cat_map = {int(c["id"]): idx for idx, c in enumerate(cats_sorted)}
    names = [str(c["name"]) for c in cats_sorted]

    cam_img = {int(im["id"]): im for im in cam["images"]}
    cam_ann = {}
    for a in cam["annotations"]:
        if int(a.get("iscrowd", 0)) or int(a["category_id"]) not in cat_map:
            continue
        cam_ann.setdefault(int(a["image_id"]), []).append(a)
    son_img = {int(im["id"]): im for im in son["images"]}
    has_blob_tag = any(a.get("source") == "blob" for a in son["annotations"])
    use_blob = (args.sonar_gt_source == "blob") or (
        args.sonar_gt_source == "auto" and has_blob_tag)
    son_gt = {}
    for a in son["annotations"]:
        if int(a.get("iscrowd", 0)) or int(a["category_id"]) not in cat_map:
            continue
        if use_blob and a.get("source") != "blob":
            continue
        son_gt.setdefault(int(a["image_id"]), []).append(a)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    S = args.size
    for arm in arms:
        arm_root = os.path.join(args.out, arm)
        os.makedirs(arm_root, exist_ok=True)
        ch = 4 if arm == "fusion" else None
        _write_yaml(os.path.join(arm_root, "data.yaml"), arm_root, "val",
                    names, channels=ch)
        if arm in ("sonar", "fusion"):
            _write_yaml(os.path.join(arm_root, "data_blob.yaml"), arm_root,
                        "val_blob", names, channels=ch)

    counts = {a: {"train": 0, "val": 0, "val_blob": 0} for a in arms}
    for r in meta:
        split = r["split"]
        if split not in ("train", "val"):
            continue
        sid = r["sample_id"]
        cid, nid = int(r["camera_image_id"]), int(r["sonar_image_id"])

        cam_path = _resolve_image(os.path.join(args.paired, "images/camera"),
                                  sid, (".jpg", ".png", ".jpeg"))
        son_path = _resolve_image(os.path.join(args.paired, "images/sonar"),
                                  sid, (".pgm", ".png", ".jpg"))
        cam_bgr = cv2.imread(cam_path) if cam_path else None
        son_gray = (cv2.imread(son_path, cv2.IMREAD_GRAYSCALE)
                    if son_path else None)
        if cam_bgr is None or son_gray is None:
            raise SystemExit(f"missing image for {sid}")
        cam640 = cv2.resize(cam_bgr, (S, S), interpolation=cv2.INTER_AREA)
        son_in = son_gray if args.no_sonar_transpose else np.transpose(son_gray)
        son640 = cv2.resize(son_in, (S, S), interpolation=cv2.INTER_AREA)

        cam_lines = []
        for a in cam_ann.get(cid, []):
            W, H = cam_img[cid]["width"], cam_img[cid]["height"]
            xc, yc, wn, hn = to_yolo(*a["bbox"], W, H)
            cam_lines.append(f"{cat_map[int(a['category_id'])]} {xc:.6f} "
                             f"{yc:.6f} {wn:.6f} {hn:.6f}")
        son_lines = []
        for a in son_gt.get(nid, []):
            W, H = son_img[nid]["width"], son_img[nid]["height"]
            x, y, w, h = a["bbox"]
            if args.no_sonar_transpose:
                xc, yc, wn, hn = to_yolo(x, y, w, h, W, H)
            else:
                X, Y, WW, HH = y, x, H, W      # transposed space
                xc, yc, wn, hn = to_yolo(X, Y, h, w, WW, HH)
            son_lines.append(f"{cat_map[int(a['category_id'])]} {xc:.6f} "
                             f"{yc:.6f} {wn:.6f} {hn:.6f}")

        four = None
        if "fusion" in arms:
            # ch0..2 = camera BGR, ch3 = sonar gray (matches trained YOLO11-L 4ch)
            four = np.ascontiguousarray(np.dstack([cam640, son640]))

        for arm in arms:
            targets = [split]
            if split == "val" and arm in ("sonar", "fusion") and son_lines:
                targets.append("val_blob")
            lines = cam_lines if arm == "camera" else son_lines
            txt = ("\n".join(lines) + "\n") if lines else ""
            for sub in targets:
                d = os.path.join(args.out, arm, sub)
                os.makedirs(os.path.join(d, "images"), exist_ok=True)
                os.makedirs(os.path.join(d, "labels"), exist_ok=True)
                with open(os.path.join(d, "labels", sid + ".txt"), "w") as f:
                    f.write(txt)
                if arm == "camera":
                    cv2.imwrite(os.path.join(d, "images", sid + ".jpg"),
                                cam640, [cv2.IMWRITE_JPEG_QUALITY, 95])
                elif arm == "sonar":
                    cv2.imwrite(os.path.join(d, "images", sid + ".png"),
                                son640)
                else:
                    cv2.imwrite(os.path.join(d, "images", sid + ".png"), four)
                counts[arm][sub] += 1
        if counts[arms[0]]["train"] and counts[arms[0]]["train"] % 200 == 0:
            print("progress", counts[arms[0]])

    print("done", {"nc": len(names), "names": names, "counts": counts})


if __name__ == "__main__":
    main()
