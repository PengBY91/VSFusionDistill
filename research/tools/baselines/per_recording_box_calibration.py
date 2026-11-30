"""Per-recording box calibration scored on held-out frames.

Protocol is frozen in experiment/plans/per-recording-box-calibration.md.
Frames inside each recording are split by evenly spaced sample_id order, not by any
prediction score. Fitting and scoring never see each other's frames.

Usage:
  python3 per_recording_box_calibration.py --pred A.json --gt coco.json --rows dataset.json \
      --output out.json [--ks 3 5 10] [--records-only]
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import io
import json
import math
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

SCORE_MIN = 0.3
MATCH_IOU = 0.5
MIN_PAIRS = 3
ROUNDS = 2


def iou(a, b):
    ax2, ay2 = a[0] + a[2], a[1] + a[3]
    bx2, by2 = b[0] + b[2], b[1] + b[3]
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def evaluate(preds, gt_path, img_ids):
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(gt_path)
        tmp = Path(gt_path).parent / '_pred_tmp.json'
        tmp.write_text(json.dumps(preds))
        cdt = coco.loadRes(str(tmp))
        e = COCOeval(coco, cdt, 'bbox')
        e.params.imgIds = sorted(img_ids)
        e.params.maxDets = [1, 10, 100]
        e.evaluate()
        e.accumulate()
    P = e.eval['precision']  # [T, R, K, A, M]
    area = list(e.params.areaRngLbl).index('all')
    cats = {c['id']: c['name'] for c in coco.cats.values()} if hasattr(coco, 'cats') else {}
    names = {c['id']: c['name'] for c in json.loads(Path(gt_path).read_text())['categories']}

    def ap(t):
        v = P[t, :, :, area, 2].ravel()
        return float(np.mean(v[v >= 0])) if (v >= 0).any() else -1.0

    per_class = {}
    for k, cid in enumerate(e.params.catIds):
        v = P[:, :, k, area, 2].ravel()
        per_class[names[cid]] = float(np.mean(v[v >= 0])) if (v >= 0).any() else -1.0
    overall = P[:, :, :, area, 2].ravel()
    return {
        'mAP': float(np.mean(overall[overall >= 0])),
        'AP50': ap(0), 'AP75': ap(5), 'AP90': ap(8), 'AP95': ap(9),
        'per_class': per_class,
        'images': len(img_ids),
    }


def match_pairs(preds, gt_anns, rec_of, recording):
    """Best same-class match per GT inside one recording (score >= 0.3, IoU >= 0.5)."""
    by_img = collections.defaultdict(list)
    for p in preds:
        if p['score'] >= SCORE_MIN:
            by_img[p['image_id']].append(p)
    pairs = []
    for a in gt_anns:
        if rec_of[a['image_id']] != recording:
            continue
        cands = [p for p in by_img.get(a['image_id'], []) if p['category_id'] == a['category_id']]
        if not cands:
            continue
        p = max(cands, key=lambda q: iou(a['bbox'], q['bbox']))
        if iou(a['bbox'], p['bbox']) >= MATCH_IOU:
            pairs.append((a['bbox'], p['bbox']))
    return pairs


def fit_params(preds, gt_anns, rec_of, recording):
    """Four parameters: width ratio, height ratio, x shift, y shift (pixels)."""
    aw = ah = 1.0
    bx = by = 0.0
    used = 0
    for _ in range(ROUNDS):
        cur = correct(preds, {recording: (aw, ah, bx, by)})
        pairs = match_pairs(cur, gt_anns, rec_of, recording)
        used = len(pairs)
        if used < MIN_PAIRS:
            return None, used
        gw = np.array([t[0][2] for t in pairs])
        gh = np.array([t[0][3] for t in pairs])
        pw = np.array([t[1][2] for t in pairs])
        ph = np.array([t[1][3] for t in pairs])
        dw = float(np.median(pw / gw))
        dh = float(np.median(ph / gh))
        dx = float(np.median((np.array([t[1][0] for t in pairs]) + pw / 2)
                             - (np.array([t[0][0] for t in pairs]) + gw / 2)))
        dy = float(np.median((np.array([t[1][1] for t in pairs]) + ph / 2)
                             - (np.array([t[0][1] for t in pairs]) + gh / 2)))
        aw *= dw
        ah *= dh
        bx += dx
        by += dy
    return (aw, ah, bx, by), used


def correct(preds, params):
    out = []
    for p in preds:
        r = params.get(p['_rec'])
        if r is None:
            out.append({k: v for k, v in p.items() if k != '_rec'})
            continue
        aw, ah, bx, by = r
        x, y, w, h = p['bbox']
        cx, cy = x + w / 2, y + h / 2
        w2, h2 = w / aw, h / ah
        cx2, cy2 = cx - bx, cy - by
        q = {k: v for k, v in p.items() if k != '_rec'}
        q['bbox'] = [cx2 - w2 / 2, cy2 - h2 / 2, w2, h2]
        out.append(q)
    return out


def split_frames(rows, k):
    """Evenly spaced sample_id-sorted frames per recording become the fitting set."""
    by_rec = collections.defaultdict(list)
    for row in rows:
        by_rec[row['recording']].append(row)
    fit_ids, score_ids = set(), set()
    for rec, items in by_rec.items():
        items = sorted(items, key=lambda r: r['sample_id'])
        n = len(items)
        take = min(k, max(1, n // 2))
        idx = set()
        for j in range(take):
            i = min(n - 1, int(j * n / take + 0.5))
            while i in idx:
                i = (i + 1) % n
            idx.add(i)
        for i, row in enumerate(items):
            (fit_ids if i in idx else score_ids).add(row['coco_camera_image_id'])
    return fit_ids, score_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', required=True, type=Path)
    ap.add_argument('--gt', required=True, type=Path)
    ap.add_argument('--rows', required=True, type=Path)
    ap.add_argument('--output', required=True, type=Path)
    ap.add_argument('--ks', type=int, nargs='+', default=[3, 5, 10])
    ap.add_argument('--label', default='')
    args = ap.parse_args()

    gt = json.loads(args.gt.read_text())
    rows = json.loads(args.rows.read_text())
    rec_of = {r['coco_camera_image_id']: r['recording'] for r in rows}
    raw = json.loads(args.pred.read_text())
    preds = [dict(p, _rec=rec_of.get(p['image_id'])) for p in raw]
    anns = gt['annotations']

    result = {'label': args.label, 'pred': str(args.pred), 'gt': str(args.gt), 'protocol': 'k-frame fit, held-out score'}

    all_ids = {r['coco_camera_image_id'] for r in rows}
    base_all = evaluate([{k: v for k, v in p.items() if k != '_rec'} for p in preds], str(args.gt), all_ids)
    result['baseline_all_frames'] = base_all

    # In-sample upper bound (diagnostic only; uses every annotated frame of each recording).
    params_full, used_full = {}, {}
    for rec in sorted({r['recording'] for r in rows}):
        prm, n = fit_params(preds, anns, rec_of, rec)
        if prm is not None:
            params_full[rec] = prm
        used_full[rec] = n
    result['insample_upper_bound'] = evaluate(correct(preds, params_full), str(args.gt), all_ids)
    result['insample_params'] = {r: list(v) for r, v in params_full.items()}
    result['insample_pairs'] = used_full

    for k in args.ks:
        fit_ids, score_ids = split_frames(rows, k)
        base = evaluate([{x: v for x, v in p.items() if x != '_rec'} for p in preds], str(args.gt), score_ids)
        params, used = {}, {}
        # fit using only frames in fit_ids
        preds_fit = [p for p in preds if p['image_id'] in fit_ids]
        for rec in sorted({r['recording'] for r in rows}):
            prm, n = fit_params(preds_fit, anns, rec_of, rec)
            if prm is not None:
                params[rec] = prm
            used[rec] = n
        cal = evaluate(correct(preds, params), str(args.gt), score_ids)
        per_rec = {}
        for rec in sorted({r['recording'] for r in rows}):
            ids = {i for i in score_ids if rec_of[i] == rec}
            if not ids:
                continue
            b = evaluate([{x: v for x, v in p.items() if x != '_rec'} for p in preds], str(args.gt), ids)
            c = evaluate(correct(preds, params), str(args.gt), ids)
            per_rec[rec] = {'baseline': b['mAP'], 'calibrated': c['mAP'], 'delta': c['mAP'] - b['mAP'],
                            'images': len(ids), 'fit_pairs': used.get(rec),
                            'params': list(params[rec]) if params.get(rec) else None}
        result[f'k{k}'] = {
            'baseline': base, 'calibrated': cal, 'delta_mAP': cal['mAP'] - base['mAP'],
            'per_recording': per_rec,
            'fit_frames': len(fit_ids), 'score_frames': len(score_ids),
        }
        print(f"k={k:2d}  fit {len(fit_ids):3d} / score {len(score_ids):3d}  "
              f"baseline {base['mAP']*100:6.2f}  calibrated {cal['mAP']*100:6.2f}  "
              f"delta {100*(cal['mAP']-base['mAP']):+6.2f}  AP90 {base['AP90']*100:5.2f}->{cal['AP90']*100:5.2f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1, ensure_ascii=False) + '\n')
    print('in-sample upper bound %.2f (baseline all %.2f) -> %s'
          % (result['insample_upper_bound']['mAP'] * 100, base_all['mAP'] * 100, args.output))


if __name__ == '__main__':
    main()
