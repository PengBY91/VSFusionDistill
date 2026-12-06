"""Grid of same-frame "camera panel over sonar panel" cells.

Each cell stacks the camera view (degraded input as fed to the model)
above the sonar view, both at the same width.  Camera boxes are drawn
only when asked for and only from the camera head's own predictions;
sonar boxes are the sonar head's own predictions.  Nothing here is
projected, resized from ground truth, or derived from calibration.

Read-only over a paired UXO root plus prediction JSON files.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from aodet.datasets.transforms.camera_degradation import degrade_camera  # noqa: E402

FONT_PATH = ("/root/.dsh/bot/workspace/水下声光/08-协作/fonts/"
             "NotoSansSC-Regular.otf")
BG = (18, 18, 18)
FG = (238, 238, 238)
MUTED = (155, 155, 155)
RED = (228, 78, 78)
ORANGE = (240, 152, 62)
SEP = (58, 58, 58)

CAT_NAMES = {1: "100lbs_aircraft_bomb", 2: "incindiary_grenade",
             3: "mortar_shell"}


def _font(size):
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except OSError:
        return ImageFont.load_default()


def camera_panel(path, sample_id, level, w, h, dets):
    raw = cv2.imread(path)
    if raw is None:
        raise FileNotFoundError(path)
    oh, ow = raw.shape[:2]  # boxes live in the original image space
    bgr = cv2.resize(raw, (640, 640), interpolation=cv2.INTER_AREA)
    bgr = degrade_camera(bgr, sample_id=sample_id, level=level, seed=0,
                         jitter=0.08)
    rgb = cv2.cvtColor(cv2.resize(bgr, (w, h), interpolation=cv2.INTER_CUBIC),
                       cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img)
    sx, sy = w / ow, h / oh
    for (x, y, bw, bh), name, score in dets:
        draw.rectangle([x * sx, y * sy, (x + bw) * sx, (y + bh) * sy],
                       outline=RED, width=3)
        label = f"{name} {score:.2f}"
        f = _font(18)
        tw = draw.textlength(label, font=f)
        ty = y * sy - 24 if y * sy - 24 > 2 else (y + bh) * sy + 4
        draw.rectangle([x * sx, ty - 2, x * sx + tw + 10, ty + 20],
                       fill=(0, 0, 0))
        draw.text((x * sx + 5, ty), label, font=f, fill=RED)
    return img


def sonar_panel(path, boxes, w, h):
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(path)
    gh, gw = gray.shape[:2]  # (range, beam)
    img = cv2.resize(np.transpose(gray), (w, h), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB).astype(np.float32)
    lo, hi = np.percentile(rgb, 2), np.percentile(rgb, 99.5)
    if hi > lo:
        rgb = (rgb - lo) / (hi - lo) * 255.0
    pic = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(pic)
    for k, ((x, y, bw, bh), name, score) in enumerate(boxes):
        x0, x1 = y * w / gh, (y + bh) * w / gh
        y0, y1 = x * h / gw, (x + bw) * h / gw
        draw.rectangle([x0, y0, x1, y1], outline=ORANGE, width=3)
        label = f"{name} {score:.2f}"
        f = _font(19)
        tw = draw.textlength(label, font=f)
        lx = x1 + 6
        if lx + tw + 10 > w:
            lx = max(2, x0 - tw - 12)
        ly = min(h - 26, max(2, y0 + k * 26))
        draw.rectangle([lx, ly - 2, lx + tw + 10, ly + 21], fill=(0, 0, 0))
        draw.text((lx + 5, ly), label, font=f, fill=ORANGE)
    return pic


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paired", default="data/paired/uxo_full")
    ap.add_argument("--rec", default="2023-09-21_103140")
    ap.add_argument("--level", default="d3")
    ap.add_argument("--cam-pred",
                    default="work_dirs/e11_b2_cross_attn_nominal_yoloxs_seed0/eval_val")
    ap.add_argument("--son-pred",
                    default="work_dirs/e11_b0_sonar_only_yoloxs_seed0/eval_val")
    ap.add_argument("--son-branch", default="sonar_uncoupled")
    ap.add_argument("--frames", required=True)
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--width", type=int, default=2400)
    ap.add_argument("--cam-boxes", action="store_true")
    ap.add_argument("--title", default="同一帧：相机未检出，声呐检出")
    ap.add_argument("--subtitle", default="")
    ap.add_argument("--caption", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    frames = [int(f) for f in args.frames.split(",")]
    meta = {int(r["frame_idx"]): r for r in
            csv.DictReader(open(os.path.join(args.paired, "frame_meta.csv")))
            if r["recording"] == args.rec}
    cam, son = {}, {}
    for r in json.load(open(os.path.join(
            args.cam_pred, f"pred.camera.{args.level}.json"))):
        cam.setdefault(r["image_id"], []).append(r)
    for r in json.load(open(os.path.join(
            args.son_pred, f"pred.{args.son_branch}.{args.level}.json"))):
        son.setdefault(r["image_id"], []).append(r)

    margin, gap = 34, 26
    cell_w = (args.width - 2 * margin - (args.cols - 1) * gap) // args.cols
    cam_w = cell_w
    cam_h = int(round(cam_w * 9 / 16))
    son_w = cell_w
    son_h = int(round(son_w * 228 / 780))  # sonar aspect 780x228 after transpose
    cell_h = 30 + cam_h + 14 + son_h + 30
    rows = (len(frames) + args.cols - 1) // args.cols
    header = 116
    caption_h = 54 if args.caption else 0
    H = header + rows * cell_h + (rows - 1) * gap + caption_h + 20
    canvas = Image.new("RGB", (args.width, H), BG)
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 20), args.title, font=_font(46), fill=FG)
    if args.subtitle:
        draw.text((margin, 80), args.subtitle, font=_font(24), fill=MUTED)

    for k, fr in enumerate(frames):
        m = meta[fr]
        iid = int(m["camera_image_id"])
        sid = m["sample_id"]
        cappath = os.path.join(args.paired, "images/camera", sid + ".jpg")
        sonpath = os.path.join(args.paired, "images/sonar", sid + ".pgm")
        cam_dets = sorted(cam.get(iid, []), key=lambda d: -d["score"])
        cam_top = max((d["score"] for d in cam_dets), default=0.0)
        son_dets = sorted([d for d in son.get(iid, []) if d["score"] >= 0.30],
                          key=lambda d: -d["score"])
        cboxes = [((d["bbox"]), CAT_NAMES[int(d["category_id"])],
                   float(d["score"])) for d in cam_dets if d["score"] >= 0.30]
        sboxes = [((d["bbox"]), CAT_NAMES[int(d["category_id"])],
                   float(d["score"])) for d in son_dets]

        col, row = k % args.cols, k // args.cols
        x0 = margin + col * (cell_w + gap)
        y0 = header + row * (cell_h + gap)
        draw.text((x0 + cell_w // 2, y0), f"frame {fr}", font=_font(22),
                  fill=MUTED, anchor="ma")
        cy0 = y0 + 30
        cimg = camera_panel(cappath, sid, args.level, cam_w, cam_h,
                            cboxes if args.cam_boxes else [])
        canvas.paste(cimg, (x0, cy0))
        draw.text((x0 + 8, cy0 + 8), "仅相机", font=_font(21), fill=(255, 255, 255))
        draw.text((x0 + cam_w - 8, cy0 + 8), f"最高分 {cam_top:.2f}",
                  font=_font(20), fill=RED, anchor="ra")
        if not cboxes:
            f = _font(int(cam_h * 0.11))
            tw = draw.textlength("未检出", font=f)
            cx, cy = x0 + cam_w / 2, cy0 + cam_h / 2
            for dx, dy in ((2, 2), (-2, -2)):
                draw.text((cx + dx, cy + dy), "未检出", font=f, fill=(0, 0, 0),
                          anchor="mm")
            draw.text((cx, cy), "未检出", font=f, fill=RED, anchor="mm")
        sy0 = cy0 + cam_h + 14
        simg = sonar_panel(sonpath, sboxes, son_w, son_h)
        canvas.paste(simg, (x0, sy0))
        draw.text((x0 + 8, sy0 + 6), "声呐支路", font=_font(20), fill=ORANGE)

        if col:
            draw.line([x0 - gap // 2, y0, x0 - gap // 2, y0 + cell_h - 10],
                      fill=SEP, width=1)

    if args.caption:
        draw.text((margin, H - 44), args.caption, font=_font(22), fill=MUTED)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    canvas.save(args.out)
    print("saved", args.out, canvas.size)


if __name__ == "__main__":
    main()
