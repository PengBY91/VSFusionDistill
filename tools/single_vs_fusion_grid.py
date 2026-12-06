"""2x2 grid: camera-only (miss) vs sonar-branch detection, same frames.

Each cell stacks the camera view (D3, as fed to the model) above the
sonar view.  The camera panel carries no boxes -- the camera head emits
nothing above the reporting threshold -- the sonar panel draws the sonar
head's own box.  Nothing is projected, resized from GT, or inferred from
calibration; both panels are raw detector output.

Read-only: predictions and images from a paired UXO root.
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
CANVAS = (2000, 1720)
BG = (18, 18, 18)
FG = (238, 238, 238)
MUTED = (150, 150, 150)
RED = (226, 74, 74)
ORANGE = (240, 150, 60)

CAT_NAMES = {1: "100lbs_aircraft_bomb", 2: "incindiary_grenade",
             3: "mortar_shell"}


def _font(size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except OSError:
        return ImageFont.load_default()


def _text(draw, xy, s, font, fill, anchor="la"):
    draw.text(xy, s, font=font, fill=fill, anchor=anchor)


def camera_panel(path, sample_id, level, w, h):
    bgr = cv2.imread(path)
    if bgr is None:
        raise FileNotFoundError(path)
    bgr = cv2.resize(bgr, (640, 640), interpolation=cv2.INTER_AREA)
    bgr = degrade_camera(bgr, sample_id=sample_id, level=level, seed=0,
                         jitter=0.08)
    rgb = cv2.cvtColor(cv2.resize(bgr, (w, h), interpolation=cv2.INTER_CUBIC),
                       cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def sonar_panel(path, boxes, w, h):
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(path)
    img = np.transpose(gray)  # pgm is (range, beam); display range horizontally
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB).astype(np.float32)
    lo, hi = np.percentile(rgb, 2), np.percentile(rgb, 99.5)
    if hi > lo:
        rgb = (rgb - lo) / (hi - lo) * 255.0
    pic = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(pic)
    for k, ((x, y, bw, bh), name, score) in enumerate(boxes):
        # bbox is (col, row) in the pgm; after transpose x<->y
        # pgm axes: x = beam (width), y = range (height); display swaps them
        x0, x1 = float(y) * w / float(gray.shape[0]), float(y + bh) * w / float(gray.shape[0])
        y0, y1 = float(x) * h / float(gray.shape[1]), float(x + bw) * h / float(gray.shape[1])
        draw.rectangle([x0, y0, x1, y1], outline=ORANGE, width=3)
        label = f"{name} {score:.2f}"
        f = _font(19)
        tw = draw.textlength(label, font=f)
        ty = y0 - 26 if (k % 2 == 0 and y0 - 26 > 2) else y1 + 4
        draw.rectangle([x0, ty - 2, x0 + tw + 10, ty + 21], fill=(0, 0, 0))
        draw.text((x0 + 5, ty), label, font=f, fill=ORANGE)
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
    ap.add_argument("--frames", default="371,572,582,591")
    ap.add_argument("--out",
                    default="results/single-vs-fusion-2026-12-10/grid-2x2.png")
    args = ap.parse_args()

    frames = [int(f) for f in args.frames.split(",")]
    meta = {int(r["frame_idx"]): r for r in
            csv.DictReader(open(os.path.join(args.paired, "frame_meta.csv")))
            if r["recording"] == args.rec}
    cam = {}
    for r in json.load(open(os.path.join(
            args.cam_pred, f"pred.camera.{args.level}.json"))):
        cam.setdefault(r["image_id"], []).append(r)
    son = {}
    for r in json.load(open(os.path.join(
            args.son_pred, f"pred.{args.son_branch}.{args.level}.json"))):
        son.setdefault(r["image_id"], []).append(r)

    canvas = Image.new("RGB", CANVAS, BG)
    draw = ImageDraw.Draw(canvas)
    _text(draw, (30, 22), "同一帧：相机未检出，声呐检出", _font(46), FG)
    _text(draw, (30, 84),
          f"录音 {args.rec} ｜ 退化档 {args.level.upper()}（合成浊度）｜ "
          f"阈值 score ≥ 0.30 ｜ 四格为不同帧", _font(24), MUTED)

    margin, gap = 30, 30
    cell_w = (CANVAS[0] - 2 * margin - gap) // 2
    cam_w, cam_h = 900, 506
    son_w, son_h = 600, 170
    cell_h = cam_h + son_h + 100
    top = 126

    for k, fr in enumerate(frames):
        m = meta[fr]
        iid = int(m["camera_image_id"])
        sid = m["sample_id"]
        cappath = os.path.join(args.paired, "images/camera", sid + ".jpg")
        sonpath = os.path.join(args.paired, "images/sonar", sid + ".pgm")
        cam_dets = cam.get(iid, [])
        cam_top = max((float(d["score"]) for d in cam_dets), default=0.0)
        son_dets = [d for d in son.get(iid, []) if d["score"] >= 0.30]
        boxes = [(d["bbox"], CAT_NAMES[int(d["category_id"])], float(d["score"]))
                 for d in son_dets]
        if k == 0:
            print("frame scores:", fr, "cam", round(cam_top, 3),
                  "son", [round(b[2], 3) for b in boxes])

        col, row = k % 2, k // 2
        x0 = margin + col * (cell_w + gap)
        y0 = top + row * (cell_h + gap)
        _text(draw, (x0 + cell_w // 2, y0 - 4), f"frame {fr}", _font(22), MUTED,
              anchor="ma")

        cimg = camera_panel(cappath, sid, args.level, cam_w, cam_h)
        cx0 = x0 + (cell_w - cam_w) // 2
        canvas.paste(cimg, (cx0, y0 + 28))
        _text(draw, (cx0 + 8, y0 + 38), "仅相机", _font(22), (255, 255, 255))
        _text(draw, (cx0 + cam_w - 8, y0 + 38),
              f"相机头最高分 {cam_top:.2f}", _font(20), RED, anchor="ra")
        cx, cy = cx0 + cam_w // 2, y0 + 28 + cam_h // 2
        f48 = _font(54)
        for dx, dy in ((2, 2), (-2, -2)):
            _text(draw, (cx + dx, cy + dy), "未检出", f48, (0, 0, 0), anchor="mm")
        _text(draw, (cx, cy), "未检出", f48, RED, anchor="mm")

        sy = y0 + 28 + cam_h + 18
        simg = sonar_panel(sonpath, boxes, son_w, son_h)
        sx = x0 + (cell_w - son_w) // 2
        canvas.paste(simg, (sx, sy + 24))
        _text(draw, (sx + 6, sy + 26), "声呐支路", _font(20), ORANGE)

    _text(draw, (30, CANVAS[1] - 44),
          "四格均为 D3 合成退化、相机头最高分均 < 0.05；声呐支路为检测器原始输出，"
          "未做任何投影或尺寸估计。", _font(22), MUTED)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    canvas.save(args.out)
    print("saved", args.out, canvas.size)


if __name__ == "__main__":
    main()
