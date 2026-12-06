#!/usr/bin/env python
"""Decision-level fusion demo (W53).

B0 sonar boxes + B2 camera boxes -> ``fused`` / ``sonar-only`` /
``camera-only``, rendered as a same-frame dual-view video and stills.

The continuous-segment predictions are produced by ``tools/test.py`` on a
temporary paired root (see ``results/decision-fusion-2026-12-10/README.md``);
this script only *reads* those JSONs and the raw recording images and never
trains or re-infers.

Association (the only geometric step):

* a sonar box centre gives a beam angle via ``aodet.geometry.aris_beam_table``
  and a direction ``R_son0 @ u(theta)``;
* a camera box centre gives a ray via the linear GoPro intrinsics
  (``K_LINEAR``, same model as ``uxo_projection.py``) and a direction
  ``R_cam0 @ ray``;
* both rotations are per-recording constants from ``projection_calib.json``;
  the per-frame head rotation is common to both sides and cancels.  The
  residual constant boresight offset is computed from the two rotations
  (no GT is used for it);
* one-to-one greedy match by score inside a +-3 deg azimuth window.

Pixel-level projection is NOT done: the calibration closes the geometry with
the fitted target position ``P``, and predicted boxes have no depth.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from aodet.datasets.converters.uxo_projection import K_LINEAR  # noqa: E402
from aodet.datasets.transforms.camera_degradation import degrade_camera  # noqa: E402
from aodet.geometry.aris_beam_table import beam_center_deg  # noqa: E402

AZ_WIN_DEG = 3.0
STRONG = 0.30
WEAK = 0.10

C_FUSED = (46, 204, 113)
C_SONAR = (230, 126, 34)
C_CAM = (52, 152, 219)
C_WEAK = (190, 190, 190)
C_GT = (200, 255, 200)

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_BOLD if bold else FONT_PATH, size)


def load_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f) or []


def group_by_image(rows: Sequence[dict]) -> Dict[int, List[dict]]:
    out: Dict[int, List[dict]] = {}
    for r in rows:
        out.setdefault(int(r["image_id"]), []).append(r)
    for v in out.values():
        v.sort(key=lambda r: -float(r.get("score", 0.0)))
    return out


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    iw, ih = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = iw * ih
    return inter / (aw * ah + bw * bh - inter + 1e-9)


@dataclass
class Calib:
    R_cam: np.ndarray
    R_son: np.ndarray
    offset_deg: float


def load_calib(paired_root: str, recording: str) -> Calib:
    cal = load_json(os.path.join(paired_root, "projection_calib.json"))
    c = cal["recordings"][recording]["calib"]
    rc = np.asarray(c["R_cam0"], dtype=float)
    rs = np.asarray(c["R_son0"], dtype=float)
    ax_c = rc @ np.array([0.0, 0.0, 1.0])
    ax_s = rs @ np.array([1.0, 0.0, 0.0])
    off = np.degrees(np.arctan2(ax_c[1], ax_c[0])
                     - np.arctan2(ax_s[1], ax_s[0]))
    return Calib(R_cam=rc, R_son=rs, offset_deg=float(off))


def azimuth_camera(bbox: Sequence[float], cal: Calib) -> float:
    x, y, w, h = bbox
    u, v = x + w / 2.0, y + h / 2.0
    ray = np.array([(u - K_LINEAR[0, 2]) / K_LINEAR[0, 0],
                    (v - K_LINEAR[1, 2]) / K_LINEAR[1, 1], 1.0])
    ray /= np.linalg.norm(ray)
    d = cal.R_cam @ ray
    return float(np.degrees(np.arctan2(d[1], d[0])))


def azimuth_sonar(bbox: Sequence[float], cal: Calib) -> float:
    col = bbox[0] + bbox[2] / 2.0
    th = np.radians(beam_center_deg(col))
    d = cal.R_son @ np.array([np.cos(th), np.sin(th), 0.0])
    return float(np.degrees(np.arctan2(d[1], d[0])))


def associate(cams: List[dict], sons: List[dict], cal: Calib):
    """One-to-one greedy match inside the azimuth window (strong pairs)."""
    used: set = set()
    pairs: List[Tuple[dict, dict]] = []
    for s in sons:
        best = None
        az_s = azimuth_sonar(s["bbox"], cal)
        for k, c in enumerate(cams):
            if k in used:
                continue
            d = (azimuth_camera(c["bbox"], cal) - az_s - cal.offset_deg
                 + 180.0) % 360.0 - 180.0
            if abs(d) <= AZ_WIN_DEG and (best is None or
                                         c["score"] > cams[best]["score"]):
                best = k
        if best is not None:
            used.add(best)
            pairs.append((s, cams[best]))
    sonar_only = [s for s in sons if all(s is not p[0] for p in pairs)]
    camera_only = [c for k, c in enumerate(cams) if k not in used]
    return pairs, sonar_only, camera_only


def degrade_camera_for_display(img_bgr: np.ndarray, sample_id: str,
                               level: str) -> np.ndarray:
    """Reproduce the eval-time camera view: 640x640 stretch then degrade."""
    small = cv2.resize(img_bgr, (640, 640), interpolation=cv2.INTER_LINEAR)
    deg = degrade_camera(small, sample_id=sample_id, level=level,
                         seed=0, jitter=0.08)
    return deg


def draw_box(draw: ImageDraw.ImageDraw, xyxy: Sequence[float],
             color: Tuple[int, int, int], label: str, font,
             width: int = 2, placed: Optional[List[list]] = None) -> None:
    x0, y0, x1, y1 = xyxy
    draw.rectangle([x0, y0, x1, y1], outline=color, width=width)
    if not label:
        return
    bbox = draw.textbbox((0, 0), label, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    ty = max(0, y0 - th - 6)
    if placed is not None:
        rect = [x0, ty, x0 + tw + 6, ty + th + 6]
        for _ in range(12):
            if not any(_overlap(rect, r) for r in placed):
                break
            ty = max(0, ty - th - 8)
            rect = [x0, ty, x0 + tw + 6, ty + th + 6]
        placed.append(rect)
    draw.rectangle([x0, ty, x0 + tw + 6, ty + th + 6], fill=color)
    draw.text((x0 + 3, ty + 2), label, fill=(10, 10, 10), font=font)


def _overlap(a: Sequence[float], b: Sequence[float]) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def render_frame(cam_img: np.ndarray, son_img: np.ndarray, rec: dict,
                 cal: Calib, crop: Tuple[float, float],
                 class_name: Dict[int, str], title: Optional[str] = None,
                 gt_boxes: Optional[List[dict]] = None) -> Image.Image:
    W, H = 1280, 720
    header_h, bar_h = 46, 74
    pad = 14
    panel_w = (W - 3 * pad) // 2
    panel_h = H - header_h - bar_h - 2 * pad

    canvas = Image.new("RGB", (W, H), (18, 18, 20))
    d = ImageDraw.Draw(canvas)
    f_head = _font(17, True)
    f_box = _font(15, True)
    f_small = _font(14)
    f_big = _font(26, True)

    # ---- camera panel ---------------------------------------------------
    deg = degrade_camera_for_display(cam_img, rec["sample_id"], rec["level"])
    big = cv2.resize(deg, (1920, 1080), interpolation=cv2.INTER_LINEAR)
    cam_panel = cv2.resize(big, (panel_w, panel_h))
    x_cam, y_cam = pad, header_h + pad
    canvas.paste(Image.fromarray(cv2.cvtColor(cam_panel, cv2.COLOR_BGR2RGB)),
                 (x_cam, y_cam))
    d.rectangle([x_cam, y_cam, x_cam + panel_w, y_cam + panel_h],
                outline=(70, 70, 70), width=1)

    # ---- sonar panel ----------------------------------------------------
    son = son_img.T  # (beams, range)
    r0, r1 = crop
    s = min(panel_w / (r1 - r0), panel_h / son.shape[0])
    sw, sh = int((r1 - r0) * s), int(son.shape[0] * s)
    sub = son[:, int(r0):int(r0) + max(1, int(r1 - r0))]
    sub = cv2.resize(sub, (sw, sh), interpolation=cv2.INTER_NEAREST)
    # display-only contrast stretch (the model sees the raw pgm)
    lo_p, hi_p = np.percentile(sub, 2), np.percentile(sub, 99.5)
    sub = np.clip((sub.astype(np.float32) - lo_p) / max(1.0, hi_p - lo_p),
                  0, 1)
    sub = (sub * 255).astype(np.uint8)
    sub3 = cv2.applyColorMap(sub, cv2.COLORMAP_BONE)
    x_son = x_cam + panel_w + pad + (panel_w - sw) // 2
    y_son = y_cam + (panel_h - sh) // 2
    canvas.paste(Image.fromarray(cv2.cvtColor(sub3, cv2.COLOR_BGR2RGB)),
                 (x_son, y_son))
    d.rectangle([x_son - 1, y_son - 1, x_son + sw, y_son + sh],
                outline=(70, 70, 70), width=1)

    # ---- boxes ----------------------------------------------------------
    placed: List[list] = []
    for k, (sbox, cbox) in enumerate(rec["fused"], start=1):
        x, y, w, h = sbox["bbox"]
        sx0, sy0 = x_son + (y - r0) * s, y_son + x * s
        draw_box(d, [sx0, sy0, sx0 + h * s, sy0 + w * s], C_FUSED,
                 f"F{k} {class_name[sbox['category_id']]} "
                 f"{sbox['score']:.2f}", f_box, 3, placed)
        cx, cy, cw, ch = cbox["bbox"]
        ccx = x_cam + cx * panel_w / 1920.0
        ccy = y_cam + cy * panel_h / 1080.0
        draw_box(d, [ccx, ccy, ccx + cw * panel_w / 1920.0,
                     ccy + ch * panel_h / 1080.0], C_FUSED,
                 f"F{k} {class_name[cbox['category_id']]} "
                 f"{cbox['score']:.2f}", f_box, 2)
    for k, sbox in enumerate(rec["sonar_only"], start=1):
        x, y, w, h = sbox["bbox"]
        sx0, sy0 = x_son + (y - r0) * s, y_son + x * s
        draw_box(d, [sx0, sy0, sx0 + h * s, sy0 + w * s], C_SONAR,
                 f"S{k} {class_name[sbox['category_id']]} "
                 f"{sbox['score']:.2f}", f_box, 3, placed)
    for k, cbox in enumerate(rec["camera_only"], start=1):
        cx, cy, cw, ch = cbox["bbox"]
        ccx = x_cam + cx * panel_w / 1920.0
        ccy = y_cam + cy * panel_h / 1080.0
        draw_box(d, [ccx, ccy, ccx + cw * panel_w / 1920.0,
                     ccy + ch * panel_h / 1080.0], C_CAM,
                 f"C{k} {class_name[cbox['category_id']]} "
                 f"{cbox['score']:.2f}", f_box, 2)
    if gt_boxes:
        for g in gt_boxes:
            x, y, w, h = g["bbox"]
            sx0, sy0 = x_son + (y - r0) * s, y_son + x * s
            for dx in range(0, int(h * s), 8):
                d.line([sx0 + dx, sy0, min(sx0 + dx + 4, sx0 + h * s), sy0],
                       fill=C_GT, width=1)
                d.line([sx0 + dx, sy0 + w * s,
                        min(sx0 + dx + 4, sx0 + h * s), sy0 + w * s],
                       fill=C_GT, width=1)
            for dy in range(0, int(w * s), 8):
                d.line([sx0, sy0 + dy, sx0, min(sy0 + dy + 4, sy0 + w * s)],
                       fill=C_GT, width=1)
                d.line([sx0 + h * s, sy0 + dy, sx0 + h * s,
                        min(sy0 + dy + 4, sy0 + w * s)], fill=C_GT, width=1)

    # ---- header / counter ----------------------------------------------
    if title:
        d.text((pad, 10), title, fill=(255, 235, 150), font=f_big)
    else:
        d.text((pad, 12), "D4 synthetic turbidity  |  dual view, "
               "bearing-window association (no pixel-level projection)",
               fill=(220, 220, 220), font=f_small)
    d.text((pad, header_h + panel_h + pad + 4),
           f"frame {rec['frame_idx']:04d}  ({rec['sample_id']})",
           fill=(200, 200, 200), font=f_small)
    d.text((x_son, header_h + panel_h + pad + 4),
           f"sonar range {int(r0)}-{int(r1)} samples ->", fill=(140, 140, 140),
           font=f_small)
    counts = f"fused {len(rec['fused'])}   sonar-only " \
             f"{len(rec['sonar_only'])}   camera-only " \
             f"{len(rec['camera_only'])}"
    d.text((pad, H - bar_h + 6), counts, fill=(240, 240, 240), font=f_big)
    d.text((W - 420, H - bar_h + 10),
           "green=fused   orange=sonar-only", fill=(150, 150, 150),
           font=f_small)
    d.text((W - 420, H - bar_h + 30),
           "blue=camera-only   (GT dashed: stills only)",
           fill=(150, 150, 150), font=f_small)
    return canvas


def build_records(args) -> Tuple[List[dict], Dict[int, dict], Dict[int, List[dict]]]:
    meta_rows = [r for r in csv.DictReader(
        open(os.path.join(args.root, "frame_meta.csv"), encoding="utf-8"))]
    meta = {int(r["camera_image_id"]): r for r in meta_rows}
    cam_pred = group_by_image(load_json(os.path.join(
        args.cam_pred, f"pred.camera.{args.level}.json")))
    son_pred = group_by_image(load_json(os.path.join(
        args.son_pred, f"pred.sonar_uncoupled.{args.level}.json")))
    cal = load_calib(args.paired, args.recording)

    records = []
    for iid in sorted(meta):
        row = meta[iid]
        fidx = int(row["frame_idx"])
        if fidx < args.start or fidx > args.end:
            continue
        cams = [d for d in cam_pred.get(iid, []) if d["score"] >= STRONG]
        sons = [d for d in son_pred.get(iid, []) if d["score"] >= STRONG]
        pairs, son_only, cam_only = associate(cams, sons, cal)
        records.append({
            "frame_idx": fidx, "image_id": iid, "sample_id": row["sample_id"],
            "level": args.level, "fused": pairs, "sonar_only": son_only,
            "camera_only": cam_only,
            "weak_sonar": [d for d in son_pred.get(iid, [])
                           if WEAK <= d["score"] < STRONG],
        })
    return records, meta, load_json(os.path.join(args.paired, "sonar.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paired", required=True, help="original paired root (GT)")
    ap.add_argument("--root", required=True, help="continuous paired root")
    ap.add_argument("--cam-pred", required=True, help="B2 out-dir")
    ap.add_argument("--son-pred", required=True, help="B0 out-dir")
    ap.add_argument("--recording", default="2023-09-21_103140")
    ap.add_argument("--src", required=True, help="raw recording dir")
    ap.add_argument("--level", default="d4")
    ap.add_argument("--start", type=int, default=404)
    ap.add_argument("--end", type=int, default=653)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stills", nargs="+", type=int,
                    default=[647, 648, 651, 500, 543, 630])
    ap.add_argument("--stills-names", nargs="+",
                    default=["fused-1", "fused-2", "fused-3",
                             "sonar-only-1", "sonar-only-2", "error-wrong-class"])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(os.path.join(args.out, "stills"), exist_ok=True)

    records, meta, son_gt_json = build_records(args)
    class_name = {c["id"]: c["name"] for c in son_gt_json["categories"]}
    gt_by_img = group_by_image([a for a in son_gt_json["annotations"]
                                if a.get("source") == "blob"])
    by_fidx = {r["frame_idx"]: r for r in records}

    # fixed sonar range crop for the whole video
    # crop over the RANGE axis (bbox y in sonar.json; rows of the pgm)
    ys, ye = [], []
    for r in records:
        for sbox in ([s for s, _ in r["fused"]] + r["sonar_only"]):
            y, h = float(sbox["bbox"][1]), float(sbox["bbox"][3])
            ys.append(y)
            ye.append(y + h)
    lo = max(0.0, min(ys) - 60.0)
    hi = min(441.0, max(ye) + 60.0)
    if hi - lo < 220.0:
        mid = (lo + hi) / 2.0
        lo, hi = max(0.0, mid - 110.0), min(441.0, mid + 110.0)
    crop = (lo, hi)

    with open(os.path.join(args.out, "fusion-per-frame.csv"), "w",
              newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame_idx", "image_id", "n_fused", "n_sonar_only",
                    "n_camera_only", "fused", "sonar_only", "camera_only"])
        for r in records:
            w.writerow([r["frame_idx"], r["image_id"], len(r["fused"]),
                        len(r["sonar_only"]), len(r["camera_only"]),
                        "; ".join(f"{class_name[s['category_id']]}"
                                  f":{s['score']:.2f}" for s, _ in r["fused"]),
                        "; ".join(f"{class_name[s['category_id']]}"
                                  f":{s['score']:.2f}" for s in r["sonar_only"]),
                        "; ".join(f"{class_name[c['category_id']]}"
                                  f":{c['score']:.2f}" for c in r["camera_only"])])

    stats = {
        "frames": len(records),
        "fused_boxes": sum(len(r["fused"]) for r in records),
        "sonar_only_boxes": sum(len(r["sonar_only"]) for r in records),
        "camera_only_boxes": sum(len(r["camera_only"]) for r in records),
        "frames_with_fused": sum(1 for r in records if r["fused"]),
        "sonar_boxes": sum(len(r["fused"]) + len(r["sonar_only"])
                           for r in records),
        "avg_sonar_only_per_frame": round(
            sum(len(r["sonar_only"]) for r in records) / len(records), 3),
        "azimuth_window_deg": AZ_WIN_DEG,
    }
    stats["association_rate"] = round(
        stats["fused_boxes"] / max(1, stats["sonar_boxes"]), 4)
    with open(os.path.join(args.out, "fusion-stats.json"), "w",
              encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    font_title = _font(24, True)
    title = "Decision-level fusion: camera through D4 turbidity, " \
            "sonar still detects"
    cal = load_calib(args.paired, args.recording)
    video_path = os.path.join(args.out, "fusion-demo.mp4")
    writer = None
    for k, r in enumerate(records):
        cam_bgr = cv2.imread(os.path.join(args.src, "gopro",
                                          f"{r['frame_idx']:04d}.jpg"))
        son = cv2.imread(os.path.join(args.src, "aris_raw",
                                      f"{r['frame_idx']:04d}.pgm"),
                         cv2.IMREAD_UNCHANGED)
        if cam_bgr is None or son is None:
            continue
        img = render_frame(cam_bgr, son, r, cal, crop, class_name,
                           title=title if k < 12 else None, gt_boxes=None)
        if writer is None:
            writer = cv2.VideoWriter(video_path,
                                     cv2.VideoWriter_fourcc(*"mp4v"),
                                     args.fps, (img.width, img.height))
        writer.write(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))
    if writer is not None:
        writer.release()

    for fidx, name in zip(args.stills, args.stills_names):
        r = by_fidx.get(fidx)
        if r is None:
            continue
        cam_bgr = cv2.imread(os.path.join(args.src, "gopro",
                                          f"{fidx:04d}.jpg"))
        son = cv2.imread(os.path.join(args.src, "aris_raw",
                                      f"{fidx:04d}.pgm"),
                         cv2.IMREAD_UNCHANGED)
        gt = gt_by_img.get(r["image_id"], [])
        img = render_frame(cam_bgr, son, r, cal, crop, class_name,
                           gt_boxes=gt or None)
        img.save(os.path.join(args.out, "stills", f"{name}.png"))
    print(json.dumps(stats, indent=2))
    print("video:", video_path)


if __name__ == "__main__":
    main()
