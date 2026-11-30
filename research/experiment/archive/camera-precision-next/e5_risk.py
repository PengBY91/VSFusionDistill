"""Assess single-feature AP95 risk predictors in leave-one-recording-out folds."""

from collections import defaultdict
import sys

import numpy as np
from pycocotools.coco import COCO

from inputs import DATA, OUTPUT, ROOT, RUN, digest, dump, read

sys.path.insert(0, str(ROOT / 'experiment/archive/recording-camera-diagnostics'))
from diagnose import iou, score


FEATURES = ('confidence', 'short_side', 'mirror_iou', 'mirror_size_change')


def feature_rows(gt, original, mirrored):
    predictions, flips = defaultdict(list), defaultdict(list)
    for row in original:
        predictions[row['image_id']].append(row)
    for row in mirrored:
        flips[row['image_id'], row['category_id']].append(row)
    rows = []
    for ann in gt.anns.values():
        im = gt.imgs[ann['image_id']]
        candidates = predictions[im['id']]
        best_iou = max((iou(p['bbox'], ann['bbox']) for p in candidates
                        if p['category_id'] == ann['category_id']), default=0.0)
        top = max(candidates, key=lambda p: p['score'], default=None)
        overlap, size_change = 0.0, 1.0
        matched = False
        if top:
            same_class = flips[im['id'], top['category_id']]
            mirror = max(same_class, key=lambda p: iou(top['bbox'], p['bbox']), default=None)
            if mirror:
                overlap = iou(top['bbox'], mirror['bbox'])
                matched = overlap >= .5
                if matched:
                    size_change = max(abs(a-b) / max(a, b)
                                      for a, b in zip(top['bbox'][2:], mirror['bbox'][2:]))
        rows.append(dict(sample=im['sample'], recording=im['recording'],
                         source=im['source_group'], category_id=ann['category_id'],
                         best_same_class_iou=best_iou, failure=int(best_iou < .95),
                         confidence=top['score'] if top else 0.0,
                         short_side=min(top['bbox'][2:]) if top else 0.0, mirror_iou=overlap,
                         mirror_size_change=size_change, mirror_matched=matched))
    return rows


def logistic(values, labels, weights, holdout):
    center = np.average(values, weights=weights)
    scale = np.sqrt(np.average((values - center) ** 2, weights=weights)) or 1.0
    design = np.column_stack((np.ones(len(values)), (values - center) / scale))
    params = np.zeros(2)
    penalty = np.diag([.00001, .01])
    for _ in range(60):
        z = np.clip(design @ params, -35, 35)
        probs = 1 / (1 + np.exp(-z))
        gradient = design.T @ (weights * (probs - labels)) + penalty @ params
        hessian = (design.T * (weights * probs * (1 - probs))) @ design + penalty
        change = np.linalg.solve(hessian, gradient)
        params -= change
        if np.max(abs(change)) < 1e-9:
            break
    else:
        raise RuntimeError('Logistic fit did not converge')
    z = np.clip(params[0] + params[1] * (holdout - center) / scale, -35, 35)
    return 1 / (1 + np.exp(-z)), dict(center=float(center), scale=float(scale),
                                      intercept=float(params[0]), coefficient=float(params[1]))


def rank_correlation(a, b):
    def rank(values):
        return np.array([sum(v < value for v in values) + .5 * sum(v == value for v in values)
                         for value in values])
    aa, bb = rank(a), rank(b)
    return float(np.corrcoef(aa, bb)[0, 1]) if aa.std() and bb.std() else None


def metrics(prob, labels, weights):
    positive, negative = labels == 1, labels == 0
    diff = prob[positive, None] - prob[None, negative]
    pair_weights = weights[positive, None] * weights[None, negative]
    auc = np.sum((np.sign(diff) + 1) * .5 * pair_weights) / pair_weights.sum()
    return {'auroc': float(auc), 'brier': float(np.average((prob-labels)**2, weights=weights))}


def assess(rows, ap95):
    sizes = defaultdict(int)
    for row in rows:
        sizes[row['recording']] += 1
    rec = np.array([r['recording'] for r in rows])
    labels = np.array([r['failure'] for r in rows])
    weights = np.array([1 / sizes[r] for r in rec])
    values = {f: np.array([r[f] for r in rows]) for f in FEATURES}
    probs = {f: np.empty(len(rows)) for f in (*FEATURES, 'fold_prevalence')}
    fold_parameters = {}
    for recording in sorted(sizes):
        hold = rec == recording
        fit = ~hold
        fit_weights = weights[fit] / weights[fit].sum()
        probs['fold_prevalence'][hold] = np.average(labels[fit], weights=fit_weights)
        fold_parameters[recording] = {}
        for f in FEATURES:
            probs[f][hold], fold_parameters[recording][f] = logistic(
                values[f][fit], labels[fit], fit_weights, values[f][hold])
    per_recording = {}
    for recording, count in sorted(sizes.items()):
        use = rec == recording
        per_recording[recording] = dict(count=count, hits=int((1 - labels[use]).sum()),
            ap95=ap95[recording], models={f: dict(risk=float(p[use].mean()),
                brier=float(np.mean((p[use] - labels[use]) ** 2)),
                auroc=metrics(p[use], labels[use], weights[use])['auroc'] if np.unique(labels[use]).size == 2 else None)
                for f, p in probs.items()})
    pooled = {}
    for f, prob in probs.items():
        risks = [r['models'][f]['risk'] for r in per_recording.values()]
        within = [r['models'][f]['auroc'] for r in per_recording.values()
                  if r['models'][f]['auroc'] is not None]
        pooled[f] = dict(recording_equal_weight=metrics(prob, labels, weights),
                        frame_equal_weight=metrics(prob, labels, np.ones(len(rows))),
                        within_recording_mean_auroc=float(np.mean(within)),
                        within_recording_auroc_recordings=len(within),
                        risk_vs_recording_ap95_spearman=rank_correlation(risks,
                            [r['ap95'] for r in per_recording.values()]),
                        risk_vs_recording_failure_spearman=rank_correlation(risks,
                            [1 - r['hits'] / r['count'] for r in per_recording.values()]))
    return dict(pooled=pooled, per_recording=per_recording, fold_parameters=fold_parameters), probs


def main():
    flip = RUN / 'camera-localization-followup/flip'
    gt_path = DATA / 'camera-val-coco.json'
    original_path, mirror_path = [flip / f'{side}/predictions.json' for side in ('original', 'mirror')]
    meta = read(flip / 'metrics.json')
    assert digest(gt_path) == meta['gt_sha256']
    assert meta['raw_sha256'] == digest(RUN / 'camera-diagnostics/source/raw_epoch_50.pth')
    gt = COCO(str(gt_path))
    original, mirrored = read(original_path), read(mirror_path)
    assert all(r['image_id'] in gt.imgs for r in original + mirrored)
    ap = score(gt, original)
    ap95 = {r: v['AP95'] for r, v in ap['per_recording'].items()}
    rows = feature_rows(gt, original, mirrored)
    results, probabilities = assess(rows, ap95)
    baseline = results['pooled']['confidence']['recording_equal_weight']
    sensitivity = {}
    for rec in sorted(ap95):
        reduced, _ = assess([r for r in rows if r['recording'] != rec], ap95)
        sensitivity[rec] = {f: r['recording_equal_weight'] for f, r in reduced['pooled'].items()}
    decisions = {}
    for f in FEATURES[1:]:
        best_rec = max(results['per_recording'], key=lambda rec:
            results['per_recording'][rec]['models']['confidence']['brier'] -
            results['per_recording'][rec]['models'][f]['brier'])
        current = results['pooled'][f]['recording_equal_weight']
        reduced = sensitivity[best_rec]
        decisions[f] = dict(best_contribution_removed=best_rec, passed=(
            current['auroc'] > baseline['auroc'] and current['brier'] < baseline['brier'] and
            reduced[f]['auroc'] > reduced['confidence']['auroc'] and
            reduced[f]['brier'] < reduced['confidence']['brier']))
    for i, row in enumerate(rows):
        row['held_out_risk'] = {f: float(p[i]) for f, p in probabilities.items()}
    class_coverage = {}
    for cat in sorted(gt.cats):
        group = [r for r in rows if r['category_id'] == cat]
        class_coverage[gt.cats[cat]['name']] = dict(
            frames=len(group), recordings=len({r['recording'] for r in group}),
            sources=sorted({r['source'] for r in group}), hits=sum(1-r['failure'] for r in group),
            mirror_matches=sum(r['mirror_matched'] for r in group),
            pooled_ap95=ap['per_class'][gt.cats[cat]['name']]['AP95'])
    dump(OUTPUT / 'E5-risk.json', dict(raw_sha256=meta['raw_sha256'], gt_sha256=digest(gt_path),
        predictions_sha256={p.parent.name: digest(p) for p in (original_path, mirror_path)},
        class_coverage=class_coverage, decisions=decisions,
        drop_one_recording_refitted=sensitivity, **results, frames=rows))


if __name__ == '__main__':
    main()
