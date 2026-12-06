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
import json
import os

import cv2
import numpy as np

CATS = {1: 0, 2: 1, 3: 2}
NAMES = ["100lbs_aircraft_bomb", "incindiary_grenade", "mortar_shell"]


def to_yolo(x, y, w, h, W, H):
    return (x + w / 2) / W, (y + h / 2) / H, w / W, h / H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paired", default="data/paired/uxo_full")
    ap.add_argument("--out", default="/root/pby/data/uxo_external")
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--arms", default="camera,sonar,fusion")
    args = ap.parse_args()

    meta = list(csv.DictReader(open(os.path.join(args.paired, "frame_meta.csv"))))
    cam = json.load(open(os.path.join(args.paired, "camera.json")))
    son = json.load(open(os.path.join(args.paired, "sonar.json")))
    cam_img = {int(im["id"]): im for im in cam["images"]}
    cam_ann = {}
    for a in cam["annotations"]:
        cam_ann.setdefault(int(a["image_id"]), []).append(a)
    son_img = {int(im["id"]): im for im in son["images"]}
    son_blob = {}
    for a in son["annotations"]:
        if a.get("source") == "blob":
            son_blob.setdefault(int(a["image_id"]), []).append(a)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    S = args.size
    for arm in arms:
        with open(os.path.join(args.out, arm, "data.yaml") if os.makedirs(
                os.path.join(args.out, arm), exist_ok=True) is None else
                os.path.join(args.out, arm, "data.yaml"), "w") as f:
            f.write(f"path: {os.path.join(args.out, arm)}\n"
                    "train: train/images\nval: val/images\n"
                    f"nc: {len(NAMES)}\nnames: {NAMES}\n")

    counts = {a: {"train": 0, "val": 0} for a in arms}
    for r in meta:
        split = r["split"]
        if split not in ("train", "val"):
            continue
        sid = r["sample_id"]
        cid, nid = int(r["camera_image_id"]), int(r["sonar_image_id"])

        cam_bgr = cv2.imread(os.path.join(args.paired,
                                          "images/camera", sid + ".jpg"))
        son_gray = cv2.imread(os.path.join(args.paired,
                                           "images/sonar", sid + ".pgm"),
                              cv2.IMREAD_GRAYSCALE)
        if cam_bgr is None or son_gray is None:
            raise SystemExit(f"missing image for {sid}")
        cam640 = cv2.resize(cam_bgr, (S, S), interpolation=cv2.INTER_AREA)
        son_t = np.transpose(son_gray)  # (beam, range) -> landscape
        son640 = cv2.resize(son_t, (S, S), interpolation=cv2.INTER_AREA)

        cam_lines = []
        for a in cam_ann.get(cid, []):
            W, H = cam_img[cid]["width"], cam_img[cid]["height"]
            xc, yc, wn, hn = to_yolo(*a["bbox"], W, H)
            cam_lines.append(f"{CATS[int(a['category_id'])]} {xc:.6f} {yc:.6f} "
                             f"{wn:.6f} {hn:.6f}")
        son_lines = []
        for a in son_blob.get(nid, []):
            W, H = son_img[nid]["width"], son_img[nid]["height"]
            x, y, w, h = a["bbox"]        # (col, row, w, h) in W x H
            X, Y, WW, HH = y, x, H, W      # transposed space
            xc, yc, wn, hn = to_yolo(X, Y, h, w, WW, HH)
            son_lines.append(f"{CATS[int(a['category_id'])]} {xc:.6f} {yc:.6f} "
                             f"{wn:.6f} {hn:.6f}")

        for arm in arms:
            d = os.path.join(args.out, arm, split)
            os.makedirs(os.path.join(d, "images"), exist_ok=True)
            os.makedirs(os.path.join(d, "labels"), exist_ok=True)
            with open(os.path.join(d, "labels", sid + ".txt"), "w") as f:
                f.write("\n".join(cam_lines if arm == "camera" else son_lines)
                        + "\n")
            if arm == "camera":
                cv2.imwrite(os.path.join(d, "images", sid + ".jpg"), cam640,
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
            elif arm == "sonar":
                cv2.imwrite(os.path.join(d, "images", sid + ".png"), son640)
            else:
                four = np.dstack([son640, son640, son640,
                                  cv2.resize(cam640, (S, S),
                                             interpolation=cv2.INTER_AREA)
                                  .mean(axis=2).astype(np.uint8)])
                np.save(os.path.join(d, "images", sid + ".npy"),
                        np.ascontiguousarray(four))
            counts[arm][split] += 1
        if counts[arms[0]]["train"] % 200 == 0:
            print("progress", counts[arms[0]])

    print("done", counts)


if __name__ == "__main__":
    main()
