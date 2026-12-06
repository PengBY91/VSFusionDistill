#!/usr/bin/env python
"""Qualitative detection panels: camera vs fused / non-fused / sonar-only.

Reads only the E11 evaluation artifacts (no training, no re-inference):

  work_dirs/<run>/eval_val/pred.<branch>.<level>.json   (COCO-style dets)
  data/paired/uxo_full/{camera,sonar}.json              (GT; sonar GT has `source`)
  data/paired/uxo_full/frame_meta.csv                   (split, recording)

and writes one PNG (one row per case, four columns) plus per-case and
val-level tables.  Selection is rule based so the figure cannot be hand
picked; every chosen id is printed and written to per-case.csv.

Usage:
  python tools/qualitative_panels.py --out results/qual-panels-2026-12-10
"""
import argparse
import collections
import csv
import json
import os
import sys

import cv2
import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from aodet.datasets.transforms.camera_degradation import degrade_camera

RUNS = {
    "b2": "e11_b2_cross_attn_nominal_yoloxs_seed0",
    "b0": "e11_b0_sonar_only_yoloxs_seed0",
}
ARMS = [
    # key, legend label, run, branch, GT space
    ("cam", "camera head (B2 ckpt)", "b2", "camera", "camera"),
    ("fus", "fused sonar head (B2 ckpt)", "b2", "sonar", "sonar"),
    ("unc", "non-fused sonar head (same ckpt)", "b2", "sonar_uncoupled", "sonar"),
    ("b0", "sonar-only B0 (separate ckpt)", "b0", "sonar_uncoupled", "sonar"),
]
COLORS = {"cam": "#2f6fd0", "fus": "#d62828", "unc": "#e08a00", "b0": "#2a9d8f"}
STRONG = 0.30  # display solid; also the "detected" threshold of the tables
WEAK = 0.10  # display thin


def load_meta(paired):
    meta = {}
    with open(os.path.join(paired, "frame_meta.csv")) as f:
        for r in csv.DictReader(f):
            if r["split"] != "val":
                continue
            meta[int(r["camera_image_id"])] = r
    return meta


def load_gt(paired, meta):
    son = json.load(open(os.path.join(paired, "sonar.json")))
    cam = json.load(open(os.path.join(paired, "camera.json")))
    names = {c["id"]: c["name"] for c in son["categories"]}
    gts, gta = collections.defaultdict(list), collections.defaultdict(list)
    for a in son["annotations"]:
        if a.get("source") == "blob" and a["image_id"] in meta:
            gts[a["image_id"]].append(a)
    for a in cam["annotations"]:
        if a["image_id"] in meta:
            gta[a["image_id"]].append(a)
    sonar_img = {im["id"]: im["file_name"] for im in son["images"]}
    cam_img = {im["id"]: im["file_name"] for im in cam["images"]}
    return names, gts, gta, sonar_img, cam_img


def load_pred(run, branch, level):
    path = os.path.join(REPO, "work_dirs", RUNS[run], "eval_val", f"pred.{branch}.{level}.json")
    if not os.path.exists(path):
        raise SystemExit(f"missing pred file: {path}")
    dets = json.load(open(path)) or []
    out = collections.defaultdict(list)
    for d in dets:
        out[d["image_id"]].append(d)
    return out


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    iw, ih = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = iw * ih
    return inter / (aw * ah + bw * bh - inter + 1e-9)


def top_det(dets, thr=0.0):
    ds = [d for d in dets if d["score"] >= thr]
    return max(ds, key=lambda d: d["score"]) if ds else None


def hit(dets, gts, class_aware=True, thr=0.0):
    for d in dets:
        if d["score"] < thr:
            continue
        for g in gts:
            if iou(d["bbox"], g["bbox"]) >= 0.5 and (
                not class_aware or d["category_id"] == g["category_id"]
            ):
                return True
    return False


def best_match(dets, gts):
    """Return (iou, det, gt) of the class-correct best match."""
    best = (0.0, None, None)
    for d in dets:
        for g in gts:
            if d["category_id"] != g["category_id"]:
                continue
            v = iou(d["bbox"], g["bbox"])
            if v > best[0]:
                best = (v, d, g)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paired", default=os.path.join(REPO, "data/paired/uxo_full"))
    ap.add_argument("--out", default=os.path.join(REPO, "results/qual-panels-2026-12-10"))
    ap.add_argument("--dpi", type=int, default=170)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    meta = load_meta(args.paired)
    names, gts, gta, sonar_img, cam_img = load_gt(args.paired, meta)
    ids = sorted(meta)
    P = {}  # (level, arm) -> dets by image
    for level in ("d0", "d3", "d4"):
        for key, _, run, branch, _ in ARMS:
            P[(level, key)] = load_pred(run, branch, level)

    def dets(level, key, i):
        return P[(level, key)].get(i, [])

    def space(key):
        return "camera" if key == "cam" else "sonar"

    def gt_of(key, i):
        return gta.get(i, []) if space(key) == "camera" else gts.get(i, [])

    # ---------------- selection ----------------
    cases = []

    # A: D0, all four arms correct at >= 0.5 (two cases, different recordings)
    pool_a = []
    for i in ids:
        if not gts.get(i) or not gta.get(i):
            continue
        ok = True
        for key, *_ in ARMS:
            t = top_det(dets("d0", key, i))
            if not (t and t["score"] >= 0.5 and hit(dets("d0", key, i), gt_of(key, i))):
                ok = False
                break
        if ok:
            pool_a.append(i)
    pool_a.sort(key=lambda i: -min(top_det(dets("d0", k, i))["score"] for k, *_ in ARMS))
    for i in pool_a:
        if len([c for c in cases if c["tag"] == "A"]) >= 2:
            break
        if any(c["recording"] == meta[i]["recording"] and c["tag"] == "A" for c in cases):
            continue
        cls = tuple(sorted(g["category_id"] for g in gts[i]))
        if any(tuple(sorted(g["category_id"] for g in gts[c["image_id"]])) == cls for c in cases if c["tag"] == "A"):
            continue
        cases.append(dict(tag="A", level="d0", image_id=i, recording=meta[i]["recording"]))

    # B: camera top < 0.05 while fused head is correct at >= 0.5 (2 x D3, 1 x D4)
    for level, want in (("d3", 2), ("d4", 1)):
        pool = []
        for i in ids:
            if not gts.get(i):
                continue
            c = top_det(dets(level, "cam", i))
            f = top_det(dets(level, "fus", i))
            if (c is None or c["score"] < 0.05) and f and f["score"] >= 0.5:
                if hit(dets(level, "fus", i), gts[i]):
                    pool.append((i, f["score"]))
        pool.sort(key=lambda z: -z[1])
        taken = 0
        for i, _ in pool:
            if taken >= want:
                break
            if any(c["image_id"] == i for c in cases):
                continue
            if any(c["recording"] == meta[i]["recording"] and c["level"] == level and c["tag"] == "B" for c in cases):
                continue
            cases.append(dict(tag="B", level=level, image_id=i, recording=meta[i]["recording"]))
            taken += 1

    # C: fused head top >= 0.5 but not a correct hit.  One wrong-class (IoU>=0.5)
    # and one localisation miss / false positive (best IoU<0.5).
    wrong, fp, fp_dist = None, None, -1.0
    for i in ids:
        if not gts.get(i):
            continue
        f = top_det(dets("d0", "fus", i))
        if not f or f["score"] < 0.5:
            continue
        best_cls = max(((iou(f["bbox"], g["bbox"]), g) for g in gts[i]), default=(0.0, None), key=lambda z: z[0])
        if best_cls[0] >= 0.5 and f["category_id"] != best_cls[1]["category_id"] and wrong is None:
            wrong = i
        if best_cls[0] < 0.05:
            g = best_cls[1]
            fx, fy = f["bbox"][0] + f["bbox"][2] / 2, f["bbox"][1] + f["bbox"][3] / 2
            gx, gy = g["bbox"][0] + g["bbox"][2] / 2, g["bbox"][1] + g["bbox"][3] / 2
            dist = ((fx - gx) ** 2 + (fy - gy) ** 2) ** 0.5
            if dist > fp_dist:
                fp, fp_dist = i, dist
    for i, tag in ((wrong, "C-class"), (fp, "C-fp")):
        if i is not None:
            cases.append(dict(tag=tag, level="d0", image_id=i, recording=meta[i]["recording"]))

    # D: sonar GT present and bright, no sonar arm has a correct hit at any score.
    pool_d = []
    for i in ids:
        if not gts.get(i):
            continue
        tops = [top_det(dets("d0", k, i)) for k in ("fus", "unc", "b0")]
        if any(t is not None and t["score"] >= 0.2 for t in tops):
            continue
        busy = any(
            iou(d["bbox"], g["bbox"]) >= 0.3 and d["score"] >= WEAK
            for k in ("fus", "unc", "b0")
            for d in dets("d0", k, i)
            for g in gts[i]
        )
        if busy:
            continue
        img = np.array(Image.open(os.path.join(args.paired, sonar_img[i])).convert("L"))
        vals = []
        for g in gts[i]:
            x, y, w, h = [int(v) for v in g["bbox"]]
            box = img[max(0, y):y + h, max(0, x):x + w]
            vals.append(float(box.mean()) if box.size else 0.0)
        pool_d.append((max(vals) - float(np.percentile(img, 90)), i))
    pool_d.sort(reverse=True)
    if pool_d:
        cases.append(dict(tag="D", level="d0", image_id=pool_d[0][1], recording=meta[pool_d[0][1]]["recording"]))

    # ---------------- figure ----------------
    n = len(cases)
    top_in = 0.95  # fraction of figure height left for headers/legend
    fig = plt.figure(figsize=(17.0, 3.15 * n + 1.1), dpi=args.dpi)
    gs = fig.add_gridspec(
        n, 4, width_ratios=[5.3, 3.5, 3.5, 3.5], wspace=0.05, hspace=0.38,
        left=0.03, right=0.99, top=0.90, bottom=0.015,
    )
    heads = ["(1) camera image + camera head", "(2) sonar + fused sonar head",
             "(3) sonar + non-fused head (same ckpt)", "(4) sonar + sonar-only B0"]
    for j, h in enumerate(heads):
        fig.text(0.03 + 0.96 * (j + 0.5) / 4, 0.975, h, ha="center", va="top", fontsize=10.5, weight="bold")

    for r, case in enumerate(cases):
        level, i = case["level"], case["image_id"]
        cam_raw = np.array(Image.open(os.path.join(args.paired, cam_img[i])).convert("RGB"))
        # show exactly what the model was fed: 640x640 stretch, then this level
        # sampled with the same (sample_id, level, seed=0) draw as the dataset.
        bgr = cv2.cvtColor(cam_raw, cv2.COLOR_RGB2BGR)
        bgr = cv2.resize(bgr, (640, 640), interpolation=cv2.INTER_LINEAR)
        bgr = degrade_camera(bgr, sample_id=meta[i]["sample_id"], level=level, seed=0, jitter=0.08)
        cam = cv2.cvtColor(cv2.resize(bgr, (1920, 1080), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        son = np.array(Image.open(os.path.join(args.paired, sonar_img[i])).convert("L"))
        boxes = [g["bbox"] for g in gts[i]]
        boxes += [d["bbox"] for k in ("fus", "unc", "b0") for d in dets(level, k, i) if d["score"] >= WEAK]
        if not boxes:
            boxes = [[0, 340, 40, 60]]
        y0 = min(b[1] for b in boxes)
        y1 = max(b[1] + b[3] for b in boxes)
        pad = 170
        lo = int(max(0, min(780 - 120, y0 - pad)))
        hi = int(min(780, max(lo + 260, y1 + pad)))

        ax = fig.add_subplot(gs[r, 0])
        ax.imshow(cam)
        for g in gta.get(i, []):
            x, y, w, h = g["bbox"]
            ax.add_patch(Rectangle((x, y), w, h, fill=False, ec="#39d353", ls="--", lw=1.4))
        for d in sorted(dets(level, "cam", i), key=lambda z: z["score"]):
            if d["score"] < WEAK:
                continue
            x, y, w, h = d["bbox"]
            strong = d["score"] >= STRONG
            ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=COLORS["cam"],
                                   lw=1.8 if strong else 0.9, ls="-" if strong else ":"))
            ax.text(x, max(10, y - 8), f"{names[d['category_id']]} {d['score']:.2f}",
                    color="white", fontsize=8, va="bottom",
                    bbox=dict(fc="black", ec="none", alpha=0.55, pad=1.2))
        ax.set_xticks([]); ax.set_yticks([])
        ct = top_det(dets(level, "cam", i))
        ax.text(0.012, 0.02, f"camera top: {ct['score']:.2f}" if ct else "camera: no detection (>0.01)",
                transform=ax.transAxes, color="white", fontsize=8.5,
                bbox=dict(fc="black", ec="none", alpha=0.6, pad=2))
        ax.set_xlabel(f"img {i} | {level} | {case['recording']}", fontsize=8.5, labelpad=2)
        ax.text(0, -0.17, case_note(case), transform=ax.transAxes, fontsize=8.5,
                va="top", ha="left", clip_on=False)

        for j, key in enumerate(("fus", "unc", "b0")):
            ax = fig.add_subplot(gs[r, 1 + j])
            ax.imshow(son[lo:hi, :].T, origin="lower", cmap="gray", aspect="auto",
                      extent=(lo, hi, 0, 128))
            for g in gts.get(i, []):
                x, y, w, h = g["bbox"]
                ax.add_patch(Rectangle((y, x), h, w, fill=False, ec="#39d353", ls="--", lw=1.5))
            for d in sorted(dets(level, key, i), key=lambda z: z["score"]):
                if d["score"] < WEAK:
                    continue
                x, y, w, h = d["bbox"]
                strong = d["score"] >= STRONG
                ax.add_patch(Rectangle((y, x), h, w, fill=False, ec=COLORS[key],
                                       lw=1.8 if strong else 0.9, ls="-" if strong else ":"))
                ax.text(min(hi - 4, y + h + 5), x + w / 2, f"{names[d['category_id']]} {d['score']:.2f}",
                        color="white", fontsize=7.5, va="center",
                        bbox=dict(fc="black", ec="none", alpha=0.6, pad=1.0))
            ax.set_xlim(lo, hi); ax.set_ylim(0, 128)
            ax.set_xticks([]); ax.set_yticks([])
            t = top_det(dets(level, key, i))
            ax.text(0.012, 0.05, f"top: {t['score']:.2f}" if t else "top: none",
                    transform=ax.transAxes, color="white", fontsize=8.5,
                    bbox=dict(fc="black", ec="none", alpha=0.6, pad=2))

    handles = [
        Line2D([0], [0], color=COLORS["cam"], lw=2, label="camera head"),
        Line2D([0], [0], color=COLORS["fus"], lw=2, label="fused sonar head"),
        Line2D([0], [0], color=COLORS["unc"], lw=2, label="non-fused sonar head"),
        Line2D([0], [0], color=COLORS["b0"], lw=2, label="sonar-only B0"),
        Line2D([0], [0], color="#39d353", lw=1.5, ls="--", label="GT (sonar=blob, camera=all)"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=5, fontsize=9,
               bbox_to_anchor=(0.5, 0.945), frameon=False)
    out_png = os.path.join(args.out, "panels.png")
    fig.savefig(out_png, bbox_inches="tight")
    print("wrote", out_png)

    # ---------------- per-case table ----------------
    rows = []
    for case in cases:
        level, i = case["level"], case["image_id"]
        row = dict(case=case["tag"], level=level, image_id=i, recording=case["recording"],
                   note=case_note(case))
        for key, *_ in ARMS:
            t = top_det(dets(level, key, i))
            ok = hit(dets(level, key, i), gt_of(key, i), thr=0.3)
            row[f"{key}_top"] = round(t["score"], 3) if t else 0.0
            row[f"{key}_class"] = names[t["category_id"]] if t else ""
            row[f"{key}_hit@0.3"] = int(ok)
        rows.append(row)
    fields = ["case", "level", "image_id", "recording", "cam_top", "cam_class", "cam_hit@0.3",
              "fus_top", "fus_class", "fus_hit@0.3", "unc_top", "unc_class", "unc_hit@0.3",
              "b0_top", "b0_class", "b0_hit@0.3", "note"]
    with open(os.path.join(args.out, "per-case.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fields})

    # ---------------- val-level TP/FP/FN ----------------
    stats = []
    for key, label, run, branch, space in ARMS:
        for thr in (0.3, 0.05):
            TP = FP = FN = 0
            for i in ids:
                G = gta.get(i, []) if space == "camera" else gts.get(i, [])
                ds = [d for d in dets("d0", key, i) if d["score"] >= thr]
                used = set()
                for g in G:
                    found = False
                    for k, d in enumerate(ds):
                        if k in used:
                            continue
                        if d["category_id"] == g["category_id"] and iou(d["bbox"], g["bbox"]) >= 0.5:
                            used.add(k); found = True; break
                    if found:
                        TP += 1
                    else:
                        FN += 1
                FP += len(ds) - len(used)
            prec = TP / (TP + FP) if TP + FP else 0.0
            rec = TP / (TP + FN) if TP + FN else 0.0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            stats.append(dict(arm=label, gt=space, score_thr=thr, TP=TP, FP=FP, FN=FN,
                              precision=round(prec, 4), recall=round(rec, 4), f1=round(f1, 4)))
    with open(os.path.join(args.out, "val-stats.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(stats[0]))
        w.writeheader()
        w.writerows(stats)

    print(json.dumps(rows, ensure_ascii=False, indent=1))
    for s in stats:
        print(s)


def case_note(case):
    notes = {
        "A": "A: all four arms hit the same target at D0 (reference row).",
        "B": "B: camera head misses the target while the sonar heads still detect it.",
        "C-class": "C: fused head localises the target but assigns the wrong class.",
        "C-fp": "C: fused head fires on a location without a matching GT box.",
        "D": "D: GT echo visible in the sonar image, every sonar arm misses it.",
    }
    return notes.get(case["tag"], "")


if __name__ == "__main__":
    main()
