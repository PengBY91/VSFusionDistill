#!/usr/bin/env python
"""One-frame panel: single-modality camera head vs decision-level fusion.

Left  : degraded camera frame + camera-head boxes (empty if it missed).
Right : the SAME frame + the fused box placed at the calibrated target
        position projected into the camera (the sonar detection gives the
        azimuth/range; the pixel position is the calibration projection,
        not a per-pixel correspondence -- stated in the footnote).
"""
from __future__ import annotations

import argparse, csv, json, os, sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from aodet.datasets.converters.uxo_projection import (K_LINEAR, CalibResult,
                                                      _centers, _frame_yaw)
from aodet.datasets.transforms.camera_degradation import degrade_camera

FP = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FPB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def font(sz, bold=False):
    return ImageFont.truetype(FPB if bold else FP, sz)


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f) or []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/paired/uxo_full")
    ap.add_argument("--rec", default="2023-09-21_103140")
    ap.add_argument("--frame", type=int, default=500)
    ap.add_argument("--level", default="d4")
    ap.add_argument("--cam-pred", default="work_dirs/e11_b2_cross_attn_nominal_yoloxs_seed0/eval_val")
    ap.add_argument("--son-pred", default="work_dirs/e11_b0_sonar_only_yoloxs_seed0/eval_val")
    ap.add_argument("--src", default="/mnt/d/pby/uxo-full/extracted/recordings/15cm_mortar/2023-09-21_103140")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    meta = {int(r["camera_image_id"]): r for r in csv.DictReader(
        open(os.path.join(a.root, "frame_meta.csv"), encoding="utf-8"))
        if r["recording"] == a.rec}
    iid, row = next((i, r) for i, r in meta.items()
                    if int(r["frame_idx"]) == a.frame)
    cam = load(os.path.join(a.root, "camera.json"))
    names = {c["id"]: c["name"] for c in cam["categories"]}
    cdet = [d for d in load(os.path.join(a.cam_pred,
                                         f"pred.camera.{a.level}.json"))
            if d["image_id"] == iid]
    sdet = [d for d in load(os.path.join(a.son_pred,
                                         f"pred.sonar_uncoupled.{a.level}.json"))
            if d["image_id"] == iid]
    cam_boxes = [d for d in cdet if d["score"] >= 0.30]
    son_boxes = [d for d in sdet if d["score"] >= 0.30]
    top_cam = max([d["score"] for d in cdet], default=0.0)
    top_son = max([d["score"] for d in son_boxes], default=0.0)

    # calibrated target -> camera pixel for this frame
    cj = json.load(open(os.path.join(a.root, "projection_calib.json")))[
        "recordings"][a.rec]["calib"]
    cal = CalibResult(recording=a.rec, yaw_sign=int(cj["yaw_sign"]),
                      circle_centre=np.array(cj["circle_centre"]),
                      phi_ref=float(cj["phi_ref"]),
                      yaw_span_deg=float(cj["yaw_span_deg"]),
                      R_cam0=np.array(cj["R_cam0"]), R_son0=np.array(cj["R_son0"]),
                      P=np.array(cj["P"]), b_rng=float(cj["b_rng"]),
                      n_cam=cj["n_cam"], n_sonar=cj["n_sonar"],
                      rms_cam_deg=cj["rms_cam_deg"], rms_az_deg=cj["rms_az_deg"],
                      rms_rng_m=cj["rms_rng_m"])
    g = np.array([float(row["gantry_x"]), float(row["gantry_y"]),
                  float(row["gantry_z"])])
    c_cam, _ = _centers(g)
    rz = _frame_yaw(cal.yaw_sign, g, cal.circle_centre, cal.phi_ref, P=cal.P)
    br = rz.T @ (cal.P - c_cam)
    body = cal.R_cam0.T @ br
    body /= np.linalg.norm(body)
    u = K_LINEAR[0, 0] * body[0] / body[2] + K_LINEAR[0, 2]
    v = K_LINEAR[1, 1] * body[1] / body[2] + K_LINEAR[1, 2]

    # box size: median camera GT size for this recording
    sizes = [a_["bbox"][2:] for a_ in cam["annotations"]
             if int(a_["image_id"]) in meta]
    bw = float(np.median([s[0] for s in sizes]))
    bh = float(np.median([s[1] for s in sizes]))

    img = cv2.imread(os.path.join(a.src, "gopro", f"{a.frame:04d}.jpg"))
    small = cv2.resize(img, (640, 640))
    deg = degrade_camera(small, sample_id=row["sample_id"], level=a.level,
                         seed=0, jitter=0.08)
    big = cv2.resize(deg, (1920, 1080))
    panel = cv2.cvtColor(big, cv2.COLOR_BGR2RGB)

    W, H = 2000, 1000
    canvas = Image.new("RGB", (W, H), (16, 16, 18))
    d = ImageDraw.Draw(canvas)
    pw, ph = 940, 529
    x1, y1 = 40, 150
    x2 = x1 + pw + 80
    f_t = font(40, True)
    f_s = font(24)
    f_p = font(28, True)
    f_box = font(22, True)
    f_note = font(20)

    d.text((40, 22), "Acoustic-optic fusion vs single modality - same frame",
           fill=(245, 245, 245), font=f_t)
    d.text((40, 72), f"recording {a.rec}   frame {a.frame:04d}   "
                     f"degradation {a.level} (synthetic turbidity)   "
                     f"threshold score >= 0.30", fill=(170, 170, 170), font=f_s)

    for x, title in ((x1, "Single modality: camera head"),
                     (x2, "Fusion: sonar-guided detection")):
        canvas.paste(Image.fromarray(panel).resize((pw, ph),
                                                   Image.LANCZOS), (x, y1))
        d.rectangle([x, y1, x + pw, y1 + ph], outline=(90, 90, 90), width=2)
        d.text((x, y1 - 40), title, fill=(235, 235, 235), font=f_p)

    # left: camera-head boxes (usually none) or the red no-detection tag
    sx = pw / 1920.0
    sy = ph / 1080.0
    if cam_boxes:
        for k, b in enumerate(cam_boxes, 1):
            bx, by, bw_, bh_ = b["bbox"]
            d.rectangle([x1 + bx * sx, y1 + by * sy,
                         x1 + (bx + bw_) * sx, y1 + (by + bh_) * sy],
                        outline=(230, 200, 60), width=3)
            d.text((x1 + bx * sx + 4, y1 + by * sy + 4),
                   f"{names[b['category_id']]} {b['score']:.2f}",
                   fill=(230, 200, 60), font=f_box)
    else:
        d.text((x1 + 20, y1 + 20), "NO DETECTION", fill=(235, 60, 60),
               font=font(40, True))
        d.text((x1 + 20, y1 + 70), f"camera head max score {top_cam:.2f}",
               fill=(235, 60, 60), font=f_s)

    # right: fused box at the calibrated-target pixel
    fx0, fy0 = u - bw / 2, v - bh / 2
    d.rectangle([x2 + fx0 * sx, y1 + fy0 * sy,
                 x2 + (fx0 + bw) * sx, y1 + (fy0 + bh) * sy],
                outline=(60, 225, 120), width=4)
    lab = f"{names[son_boxes[0]['category_id']]} {top_son:.2f}" if son_boxes else "?"
    d.text((x2 + fx0 * sx + 6, y1 + fy0 * sy + 6), lab, fill=(60, 225, 120),
           font=f_box)
    tag = "sonar-guided"
    tw = d.textbbox((0, 0), tag, font=f_s)[2]
    d.rectangle([x2 + pw - tw - 24, y1 + ph - 46, x2 + pw - 8, y1 + ph - 8],
                fill=(20, 120, 70))
    d.text((x2 + pw - tw - 16, y1 + ph - 44), tag, fill=(240, 255, 240),
           font=f_s)

    note = ("Fused box position: calibrated target projected into the camera "
            "(sonar azimuth + range); class/score from the sonar head because "
            "the camera head produced no detection. Not a per-pixel "
            "correspondence.")
    for k, line in enumerate([note[i:i + 150] for i in range(0, len(note), 150)]):
        d.text((40, y1 + ph + 26 + k * 32), line, fill=(150, 150, 150),
               font=f_note)
    canvas.save(a.out)
    print("saved", a.out, "cam_top", round(top_cam, 3), "son_top",
          round(top_son, 3), "proj", round(u), round(v))


if __name__ == "__main__":
    main()
