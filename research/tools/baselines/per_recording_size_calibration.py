"""Per-recording box calibration, scored on held-out frames.

Includes the M8 width-height affine map (mat22) and its diagonal restriction
(diag22) alongside the earlier calibration models.

Usage:
  python3 per_recording_size_calibration.py --pred P.json --gt C.json --rows D.json \
      --output out.json [--ks 3 10]
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import io
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

SCORE_MIN = 0.3
MATCH_IOU = 0.5
MIN_PAIRS = 3
ROUNDS = 2
N_BINS = 3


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


def evaluate(preds, gt_path, img_ids, names, *, report_iou_grid=False):
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(gt_path)
        cdt = coco.loadRes([dict(p) for p in preds])
        e = COCOeval(coco, cdt, 'bbox')
        e.params.imgIds = sorted(img_ids)
        e.params.maxDets = [1, 10, 100]
        e.evaluate()
        e.accumulate()
    P = e.eval['precision']
    area = list(e.params.areaRngLbl).index('all')

    def ap(t):
        v = P[t, :, :, area, 2].ravel()
        return float(np.mean(v[v >= 0])) if (v >= 0).any() else -1.0

    per_class = {}
    for k, cid in enumerate(e.params.catIds):
        v = P[:, :, k, area, 2].ravel()
        per_class[names[cid]] = float(np.mean(v[v >= 0])) if (v >= 0).any() else -1.0
    overall = P[:, :, :, area, 2].ravel()
    result = {'mAP': float(np.mean(overall[overall >= 0])),
              'AP50': ap(0), 'AP75': ap(5), 'AP90': ap(8), 'AP95': ap(9),
              'per_class': per_class, 'images': len(img_ids)}
    if report_iou_grid:
        result['iou_grid'] = [ap(i) for i in range(len(e.params.iouThrs))]
    return result


def matched_detections(preds, gt_anns, rec_of, recording, ids=None):
    by_img = collections.defaultdict(list)
    for p in preds:
        if p['score'] >= SCORE_MIN:
            by_img[p['image_id']].append(p)
    pairs = []
    for a in gt_anns:
        if rec_of.get(a['image_id']) != recording:
            continue
        if ids is not None and a['image_id'] not in ids:
            continue
        cands = [p for p in by_img.get(a['image_id'], []) if p['category_id'] == a['category_id']]
        if not cands:
            continue
        p = max(cands, key=lambda q: iou(a['bbox'], q['bbox']))
        if iou(a['bbox'], p['bbox']) >= MATCH_IOU:
            pairs.append((a, p))
    return pairs


def match_pairs(preds, gt_anns, rec_of, recording, ids=None):
    return [(a['bbox'], p['bbox']) for a, p in matched_detections(preds, gt_anns, rec_of, recording, ids)]


def _med(a):
    return float(np.median(a))


def fit_scale4(pairs):
    gw = np.array([t[0][2] for t in pairs])
    gh = np.array([t[0][3] for t in pairs])
    pw = np.array([t[1][2] for t in pairs])
    ph = np.array([t[1][3] for t in pairs])
    return {
        'kind': 'scale4',
        'aw': _med(pw / gw), 'ah': _med(ph / gh),
        'dx': _med((np.array([t[1][0] for t in pairs]) + pw / 2)
                   - (np.array([t[0][0] for t in pairs]) + gw / 2)),
        'dy': _med((np.array([t[1][1] for t in pairs]) + ph / 2)
                   - (np.array([t[0][1] for t in pairs]) + gh / 2)),
    }


def fit_pixel6(pairs):
    gw = np.array([t[0][2] for t in pairs])
    gh = np.array([t[0][3] for t in pairs])
    pw = np.array([t[1][2] for t in pairs])
    ph = np.array([t[1][3] for t in pairs])
    bw = _med(gw / pw)
    bh = _med(gh / ph)
    aw = _med(gw - bw * pw)
    ah = _med(gh - bh * ph)
    return {
        'kind': 'pixel6',
        'bw': bw, 'aw': aw, 'bh': bh, 'ah': ah,
        'dx': _med((np.array([t[1][0] for t in pairs]) + pw / 2)
                   - (np.array([t[0][0] for t in pairs]) + gw / 2)),
        'dy': _med((np.array([t[1][1] for t in pairs]) + ph / 2)
                   - (np.array([t[0][1] for t in pairs]) + gh / 2)),
    }


def fit_mat22(pairs, shrink=10.0, *, diagonal=False):
    """2x2 coupling matrix + intercept, shrunk toward the M4 diagonal solution."""
    gw = np.array([t[0][2] for t in pairs])
    gh = np.array([t[0][3] for t in pairs])
    pw = np.array([t[1][2] for t in pairs])
    ph = np.array([t[1][3] for t in pairs])
    n = len(pairs)
    sw = _med(gw / pw)
    sh = _med(gh / ph)
    prior_w = np.array([sw, 0.0, 0.0])
    prior_h = np.array([0.0, sh, 0.0])
    X = np.column_stack([pw, ph, np.ones(n)])
    reg = 1e-6 * max(1.0, float((X ** 2).sum())) * np.eye(3)
    normal, rhs_w, rhs_h = X.T @ X + reg, X.T @ gw, X.T @ gh
    if diagonal:
        width_cols, height_cols = [0, 2], [1, 2]
        ols_w, ols_h = np.zeros(3), np.zeros(3)
        ols_w[width_cols] = np.linalg.solve(normal[np.ix_(width_cols, width_cols)], rhs_w[width_cols])
        ols_h[height_cols] = np.linalg.solve(normal[np.ix_(height_cols, height_cols)], rhs_h[height_cols])
    else:
        ols_w = np.linalg.solve(normal, rhs_w)
        ols_h = np.linalg.solve(normal, rhs_h)
    s = n / (n + shrink)
    cw = prior_w + s * (ols_w - prior_w)
    ch = prior_h + s * (ols_h - prior_h)
    return {
        'kind': 'diag22' if diagonal else 'mat22',
        'm11': float(cw[0]), 'm12': float(cw[1]), 'c1': float(cw[2]),
        'm21': float(ch[0]), 'm22': float(ch[1]), 'c2': float(ch[2]),
        'shrink': float(s), 'n': int(n),
        'dx': _med((np.array([t[1][0] for t in pairs]) + pw / 2)
                   - (np.array([t[0][0] for t in pairs]) + gw / 2)),
        'dy': _med((np.array([t[1][1] for t in pairs]) + ph / 2)
                   - (np.array([t[0][1] for t in pairs]) + gh / 2)),
    }


def apply_mat22(w, h, prm):
    """Forward map: prediction size -> corrected size."""
    wt = prm['m11'] * w + prm['m12'] * h + prm['c1']
    ht = prm['m21'] * w + prm['m22'] * h + prm['c2']
    return wt, ht


def invert_mat22(w, h, prm):
    """Solve the forward map for the input that lands on GT given the residual map.

    The fit gives pred->gt; to apply it we need gt as a function of pred, which is
    the forward map itself, so the correction is applied directly.
    """
    return apply_mat22(w, h, prm)


def bin_edges(preds_fit, keys, n=N_BINS):
    vals = [p['bbox'][2] for p in preds_fit if p['_rec'] is not None]
    if not vals:
        return [0.0, 1e9]
    q = np.quantile(vals, np.linspace(0, 1, n + 1))
    edges = sorted(set(float(x) for x in q))
    return edges


def apply_params(preds, params, model):
    out = []
    for p in preds:
        rec = p['_rec']
        prm = params.get(rec)
        if prm is None:
            out.append({k: v for k, v in p.items() if k != '_rec'})
            continue
        x, y, w, h = p['bbox']
        cx, cy = x + w / 2, y + h / 2
        if model == 'scale4':
            w2, h2 = w / prm['aw'], h / prm['ah']
        elif model == 'pixel6':
            w2 = (w - prm['aw']) / prm['bw']
            h2 = (h - prm['ah']) / prm['bh']
        elif model == 'bin4':
            idx = np.searchsorted(prm['edges'], w, side='right') - 1
            idx = max(0, min(len(prm['aw']) - 1, int(idx)))
            w2, h2 = w / prm['aw'][idx], h / prm['ah'][idx]
        elif model in ('mat22', 'diag22'):
            w2, h2 = apply_mat22(w, h, prm)
        else:
            raise ValueError(model)
        w2 = max(1e-3, w2)
        h2 = max(1e-3, h2)
        cx2, cy2 = cx - prm['dx'], cy - prm['dy']
        q = {k: v for k, v in p.items() if k != '_rec'}
        q['bbox'] = [cx2 - w2 / 2, cy2 - h2 / 2, w2, h2]
        out.append(q)
    return out


def initial_params(model, nbin=1, edges=None):
    if model == 'scale4':
        return {'kind': 'scale4', 'aw': 1.0, 'ah': 1.0, 'dx': 0.0, 'dy': 0.0}
    if model in ('mat22', 'diag22'):
        return {'kind': model, 'm11': 1.0, 'm12': 0.0, 'c1': 0.0,
                'm21': 0.0, 'm22': 1.0, 'c2': 0.0, 'dx': 0.0, 'dy': 0.0}
    if model == 'pixel6':
        return {'kind': 'pixel6', 'bw': 1.0, 'aw': 0.0, 'bh': 1.0, 'ah': 0.0,
                'dx': 0.0, 'dy': 0.0}
    if model == 'bin4':
        return {'kind': 'bin4', 'aw': [1.0] * nbin, 'ah': [1.0] * nbin, 'dx': 0.0, 'dy': 0.0,
                'edges': list(edges or [0.0, 1e9])}
    raise ValueError(model)


def compose(model, base, delta):
    """Compose a second correction (fitted on already-corrected boxes) onto the base."""
    in_px = lambda a: 1.0
    dx = base['dx'] + delta['dx']
    dy = base['dy'] + delta['dy']
    if model == 'scale4':
        return {'kind': 'scale4', 'aw': base['aw'] * delta['aw'], 'ah': base['ah'] * delta['ah'],
                'dx': dx, 'dy': dy}
    if model == 'pixel6':
        # w_gt = a_d + b_d * ((w - A)/B)  ->  w_new = (w - A')/B'
        rw = base['bw'] / delta['bw']
        rh = base['bh'] / delta['bh']
        return {'kind': 'pixel6',
                'bw': rw, 'aw': base['aw'] - rw * delta['aw'],
                'bh': rh, 'ah': base['ah'] - rh * delta['ah'],
                'dx': dx, 'dy': dy}
    if model in ('mat22', 'diag22'):
        A1 = np.array([[base['m11'], base['m12']], [base['m21'], base['m22']]], float)
        c1 = np.array([base['c1'], base['c2']], float)
        A2 = np.array([[delta['m11'], delta['m12']], [delta['m21'], delta['m22']]], float)
        c2 = np.array([delta['c1'], delta['c2']], float)
        A = A2 @ A1
        c = A2 @ c1 + c2
        return {'kind': model,
                'm11': float(A[0, 0]), 'm12': float(A[0, 1]), 'c1': float(c[0]),
                'm21': float(A[1, 0]), 'm22': float(A[1, 1]), 'c2': float(c[1]),
                'dx': dx, 'dy': dy}
    if model == 'bin4':
        return {'kind': 'bin4',
                'aw': [b * d for b, d in zip(base['aw'], delta['aw'])],
                'ah': [b * d for b, d in zip(base['ah'], delta['ah'])],
                'dx': dx, 'dy': dy, 'edges': list(base['edges'])}
    raise ValueError(model)


def fit_recording(preds_fit, gt_anns, rec_of, recording, model, edges=None, ids=None):
    nbin = max(1, len(edges) - 1)
    params = initial_params(model, nbin, edges)
    used = 0
    first = None
    for _ in range(ROUNDS):
        cur = apply_params(preds_fit, {recording: params}, model)
        pairs = match_pairs(cur, gt_anns, rec_of, recording, ids)
        used = len(pairs)
        if used < MIN_PAIRS:
            return None, used
        if model == 'scale4':
            delta = fit_scale4(pairs)
        elif model == 'pixel6':
            delta = fit_pixel6(pairs)
        elif model in ('mat22', 'diag22'):
            delta = fit_mat22(pairs, diagonal=model == 'diag22')
            if _ == 0:
                first = dict(delta)
        elif model == 'bin4':
            base = fit_scale4(pairs)
            aws, ahs, counts = [], [], []
            for i in range(nbin):
                lo, hi = edges[i], edges[i + 1]
                sub = [t for t in pairs if lo <= t[1][2] < hi or (i == nbin - 1 and t[1][2] >= hi)]
                counts.append(len(sub))
                if len(sub) >= MIN_PAIRS:
                    f = fit_scale4(sub)
                    aws.append(f['aw'])
                    ahs.append(f['ah'])
                else:
                    aws.append(1.0)
                    ahs.append(1.0)
            delta = {'kind': 'bin4', 'aw': aws, 'ah': ahs,
                     'dx': base['dx'], 'dy': base['dy'], 'counts': counts}
        else:
            raise ValueError(model)
        params = compose(model, params, delta)
    params['edges'] = list(edges)
    if model == 'bin4':
        params['counts'] = delta.get('counts')
    if model in ('mat22', 'diag22'):
        params['raw'] = first
    return params, used


def split_frames(rows, k):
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
    ap.add_argument('--ks', type=int, nargs='+', default=[3, 10])
    ap.add_argument('--models', nargs='+', default=['identity', 'scale4', 'pixel6', 'bin4'])
    ap.add_argument('--label', default='')
    args = ap.parse_args()

    gt = json.loads(args.gt.read_text())
    names = {c['id']: c['name'] for c in gt['categories']}
    rows = json.loads(args.rows.read_text())
    rec_of = {r['coco_camera_image_id']: r['recording'] for r in rows}
    raw = json.loads(args.pred.read_text())
    preds = [dict(p, _rec=rec_of.get(p['image_id'])) for p in raw]
    anns = gt['annotations']

    result = {'label': args.label, 'pred': str(args.pred), 'gt': str(args.gt),
              'protocol': 'per-recording / size-bin, k-frame fit, held-out score'}
    strip = lambda ps: [{k: v for k, v in p.items() if k != '_rec'} for p in ps]
    all_ids = {r['coco_camera_image_id'] for r in rows}

    for k in args.ks:
        fit_ids, score_ids = split_frames(rows, k)
        preds_fit = [p for p in preds if p['image_id'] in fit_ids]
        edges = bin_edges(preds_fit, None)
        recs = sorted({x['recording'] for x in rows})
        kres = {'fit_frames': len(fit_ids), 'score_frames': len(score_ids),
                'bin_edges': edges, 'models': {}, 'fit_pairs': {}, 'params': {}}
        print(f"\n--- k={k}  fit {len(fit_ids)} / score {len(score_ids)}  edges={[round(e,1) for e in edges]}")

        params_by_model, pairs_by_model = {}, {}
        for model in args.models:
            if model == 'identity':
                params_by_model[model] = {r: None for r in recs}
                pairs_by_model[model] = {}
                continue
            pms, used = {}, {}
            for rec in recs:
                prm, n = fit_recording(preds_fit, anns, rec_of, rec, model, edges, fit_ids)
                pms[rec] = prm
                used[rec] = n
            params_by_model[model] = pms
            pairs_by_model[model] = used
            kres['fit_pairs'][model] = used

        for model in args.models:
            cal_preds = strip(preds) if model == 'identity' else apply_params(preds, params_by_model[model], model)
            ev = evaluate(cal_preds, str(args.gt), score_ids, names)
            kres['models'][model] = ev
            print(f"  {model:9s} mAP {ev['mAP']*100:6.2f}  AP50 {ev['AP50']*100:6.2f} "
                  f"AP75 {ev['AP75']*100:6.2f} AP90 {ev['AP90']*100:6.2f} AP95 {ev['AP95']*100:6.2f}")

        base = kres['models']['identity']['mAP']
        s4 = kres['models'].get('scale4', {}).get('mAP', base)
        for model in args.models:
            kres['models'][model]['delta_vs_identity'] = kres['models'][model]['mAP'] - base
            kres['models'][model]['delta_vs_scale4'] = kres['models'][model]['mAP'] - s4

        for model in ('pixel6', 'bin4', 'mat22', 'diag22'):
            if model not in args.models or 'scale4' not in args.models:
                continue
            per_rec = {}
            for rec in recs:
                ids = {i for i in score_ids if rec_of[i] == rec}
                if not ids:
                    continue
                a = evaluate(apply_params(preds, {rec: params_by_model['scale4'][rec]}, 'scale4'),
                             str(args.gt), ids, names)
                b = evaluate(apply_params(preds, {rec: params_by_model[model][rec]}, model),
                             str(args.gt), ids, names)
                per_rec[rec] = {'scale4': a['mAP'], model: b['mAP'], 'delta': b['mAP'] - a['mAP'],
                                'images': len(ids), 'identity': params_by_model['scale4'][rec] is None}
            kres.setdefault('per_recording_vs_scale4', {})[model] = per_rec
        kres['params'] = {m: {r: v for r, v in params_by_model[m].items()} for m in args.models}
        result[f'k{k}'] = kres

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1, ensure_ascii=False, default=float) + '\n')
    print(f'\nwrote {args.output}')


if __name__ == '__main__':
    main()
