"""Evaluate the M8 horizontal-position term and the frozen holdout checks."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/baselines'))
from per_recording_size_calibration import (
    MIN_PAIRS, apply_params, bin_edges, evaluate, fit_recording, iou, matched_detections, split_frames,
)


MODELS = ('identity', 'scale4', 'diag22', 'mat22', 'mat22_x')
SHARED_RECORDING = '2023-09-21_121124'


def read(path):
    return json.loads(path.read_bytes())


def position_params(pairs):
    n = len(pairs)
    if n < MIN_PAIRS:
        return None
    x = np.array([p['relative_x'] for _, p in pairs])
    center = float(x.mean())
    x -= center
    sum_squared = float(x @ x)
    if sum_squared < 1e-12:
        return None
    ratio_error = np.array([a['bbox'][2] / p['bbox'][2] - 1 for a, p in pairs])
    slope = float(x @ ratio_error) / sum_squared * n / (n + 10)
    return {'center': center, 'slope': slope, 'pairs': n}


class Evaluation:
    def __init__(self, root, key):
        self.key = key
        arm = root / 'box-calibration' / key
        if key == 'val600-a':
            data = root / 'a-matched/data/camera-val'
        else:
            data = root / 'dev-d622/camera-dev'
        self.gt_path = data.with_name(data.name + '-coco.json')
        rows_path = data.with_name(data.name + '-dataset.json')
        source = root / 'a-matched/dev-d622-oracle' if key == 'd622-a' else arm
        pred_path = source / 'predictions.json'
        completion = source / ('completion.json' if key == 'd622-a' else 'inference-completion.json')
        identity = read(completion)
        self.hashes = {name: sha256(path.read_bytes()).hexdigest() for name, path in
                       [('dataset', rows_path), ('coco', self.gt_path), ('predictions', pred_path)]}
        for field, fingerprint in self.hashes.items():
            if fingerprint != identity[f'{field}_sha256']:
                raise ValueError(f'{key} {field} fingerprint mismatch')
        gt = read(self.gt_path)
        self.rows = read(rows_path)
        self.names = {c['id']: c['name'] for c in gt['categories']}
        widths = {image['id']: image['width'] for image in gt['images']}
        self.rec_of = {row['coco_camera_image_id']: row['recording'] for row in self.rows}
        self.ids = set(self.rec_of)
        if self.ids != widths.keys() or len(self.ids) != len(self.rows) or len(self.ids) != identity['processed_once']:
            raise ValueError(f'{key} dataset image IDs differ from COCO')
        self.anns = gt['annotations']
        self.raw = read(pred_path)
        self.preds = [dict(p, _rec=self.rec_of[p['image_id']]) for p in self.raw]
        self.relative_x = [(p['bbox'][0] + p['bbox'][2] / 2) / widths[p['image_id']] for p in self.raw]
        self.reference = read(arm / 'calibration.json')['k10']

    def fit_models(self, fit_ids, models):
        preds_fit = [p for p in self.preds if p['image_id'] in fit_ids]
        anns_fit = [a for a in self.anns if a['image_id'] in fit_ids]
        edges = bin_edges(preds_fit, None)
        recordings = sorted({self.rec_of[image_id] for image_id in fit_ids})
        return {model: {rec: fit_recording(preds_fit, anns_fit, self.rec_of, rec, model, edges, fit_ids)[0]
                        for rec in recordings} for model in models}

    def corrected(self, fit_ids):
        fits = self.fit_models(fit_ids, MODELS[1:-1])
        out = {'identity': self.raw}
        out.update({model: apply_params(self.preds, params, model) for model, params in fits.items()})
        anns_fit = [a for a in self.anns if a['image_id'] in fit_ids]
        width_fits = [dict(p, relative_x=x) for p, x in zip(out['mat22'], self.relative_x, strict=True)
                      if p['image_id'] in fit_ids]
        position = {
            rec: position_params(matched_detections(width_fits, anns_fit, self.rec_of, rec))
            for rec, params in fits['mat22'].items() if params is not None
        }
        shifted = []
        for p, relative_x in zip(out['mat22'], self.relative_x, strict=True):
            model = position.get(self.rec_of[p['image_id']])
            if model is None:
                shifted.append(p)
                continue
            x, y, w, h = p['bbox']
            width = max(1e-3, w * (1 + model['slope'] * (relative_x - model['center'])))
            corrected = dict(p, bbox=[x + (w - width) / 2, y, width, h])
            if not all(math.isfinite(v) for v in corrected['bbox']):
                raise ValueError(f'{self.key} has a non-finite position-adjusted box')
            shifted.append(corrected)
        out['mat22_x'] = shifted
        return out, position

    def score(self, preds, ids, *, report_iou_grid=False):
        classes = {a['category_id'] for a in self.anns if a['image_id'] in ids}
        if classes != self.names.keys():
            raise ValueError(f'{self.key} missing class on scored subset')
        return {name: evaluate(pred, str(self.gt_path), ids, self.names, report_iou_grid=report_iou_grid)
                for name, pred in preds.items()}

    def fixed_split(self):
        fit, score = split_frames(self.rows, 10)
        if fit & score or fit | score != self.ids:
            raise ValueError(f'{self.key} invalid fixed split')
        preds, params = self.corrected(fit)
        scores = self.score(preds, score)
        for model in MODELS[:-1]:
            for metric in ('mAP', 'AP90', 'AP95'):
                if abs(scores[model][metric] - self.reference['models'][model][metric]) > 1e-12:
                    raise ValueError(f'{self.key} failed baseline replay for {model} {metric}')
        without_shared = {i for i in score if self.rec_of[i] != SHARED_RECORDING}
        # Every correction is fitted per recording. Excluding a recording leaves all other fits identical.
        full = {'fit_frames': len(fit), 'score_frames': len(score), 'position': params, 'models': scores}
        exclusive = {'fit_frames': sum(self.rec_of[i] != SHARED_RECORDING for i in fit),
                     'score_frames': len(without_shared), 'models': self.score(preds, without_shared)}
        return {'inputs_sha256': self.hashes, 'k10': full, 'without_shared_recording': exclusive}

    def phase_ids(self):
        by_recording = defaultdict(list)
        for row in self.rows:
            by_recording[row['recording']].append(row)
        phases = [set() for _ in range(10)]
        for items in by_recording.values():
            if len(items) != 100:
                raise ValueError('Val600 phases require 100 frames in each recording')
            for index, row in enumerate(sorted(items, key=lambda row: row['sample_id'])):
                phases[index % 10].add(row['coco_camera_image_id'])
        if len(self.ids) != 600 or sum(map(len, phases)) != len(self.ids) or set.union(*phases) != self.ids:
            raise ValueError('Phase sets do not partition Val600')
        if phases[0] != split_frames(self.rows, 10)[0]:
            raise ValueError('Phase zero must equal the original fitting frames')
        return phases

    def phases(self, *, evaluate_holdouts):
        phases = self.phase_ids()
        reports, crossfit = [], {model: [] for model in MODELS}
        for index, fit in enumerate(phases):
            preds, params = self.corrected(fit)
            if evaluate_holdouts:
                scores = self.score(preds, self.ids - fit)
                reports.append({'phase': index, 'fit_frames': len(fit), 'score_frames': len(self.ids - fit),
                                'position': params, 'models': scores})
            score_phase = phases[(index + 1) % len(phases)]
            for model, adjusted in preds.items():
                crossfit[model].extend(p for p in adjusted if p['image_id'] in score_phase)
        for model, adjusted in crossfit.items():
            adjusted.sort(key=lambda p: p['image_id'])
            identity = [(p['image_id'], p['category_id'], p['score']) for p in adjusted]
            raw_identity = [(p['image_id'], p['category_id'], p['score']) for p in self.raw]
            if identity != sorted(raw_identity, key=lambda row: row[0]):
                raise ValueError(f'{model} cross-fitted prediction identity changed')
        return reports, crossfit

    def score_order(self, crossfit):
        gt_by_image = {a['image_id']: a for a in self.anns}
        if len(gt_by_image) != len(self.anns) or gt_by_image.keys() != self.ids:
            raise ValueError('The ranking bound requires one object per image')
        if any(a.get('iscrowd') or a.get('ignore') for a in self.anns):
            raise ValueError('The ranking bound requires ordinary GT boxes')
        thresholds = np.linspace(.5, .95, 10)
        recall_points = np.linspace(0, 1, 101)
        reports = {}
        for model in ('identity', 'mat22', 'mat22_x'):
            preds = crossfit[model]
            if max(Counter(p['image_id'] for p in preds).values()) > 100:
                raise ValueError('The ranking bound requires all candidates within maxDets')
            quality = [iou(p['bbox'], gt_by_image[p['image_id']]['bbox'])
                       if p['category_id'] == gt_by_image[p['image_id']]['category_id'] else 0.0 for p in preds]
            scores = self.score({'frozen': preds,
                                 'short_edge': [dict(p, score=min(p['bbox'][2:])) for p in preds],
                                 'gt_iou': [dict(p, score=q) for p, q in zip(preds, quality, strict=True)]},
                                self.ids, report_iou_grid=True)
            best = dict.fromkeys(self.ids, 0.0)
            for p, q in zip(preds, quality, strict=True):
                image_id = p['image_id']
                best[image_id] = max(best[image_id], q)
            ap_ceiling = []
            recall_matrix = {}
            for category, name in self.names.items():
                best_class = np.array([best[a['image_id']] for a in self.anns if a['category_id'] == category])
                recall = (best_class[:, None] >= thresholds).mean(axis=0)
                max_ap = np.where(recall > 0, (recall[:, None] >= recall_points).mean(axis=1), 0)
                if not np.isclose(max_ap.mean(), scores['gt_iou']['per_class'][name], atol=1e-12, rtol=0):
                    raise ValueError(f'{model} {name} ideal AP does not match the fixed-candidate bound')
                ap_ceiling.append(max_ap)
                recall_matrix[name] = recall.tolist()
            pooled = np.mean(ap_ceiling, axis=0)
            if not np.allclose(pooled, scores['gt_iou']['iou_grid'], atol=1e-12, rtol=0):
                raise ValueError(f'{model} ideal AP does not match the fixed-candidate bound at each IoU')
            for result in scores.values():
                result.pop('iou_grid')
            reports[model] = {'models': scores, 'max_recall_by_class': recall_matrix}
        if reports['identity']['models']['frozen'] != self.score({'identity': self.raw}, self.ids)['identity']:
            raise ValueError('The frozen full Val600 score changed')
        return {'inputs_sha256': self.hashes, 'iou_thresholds': thresholds.tolist(), 'results': reports}

    def calibrated_score_order(self):
        phases = self.phase_ids()
        gt = {a['image_id']: a for a in self.anns}
        recordings = sorted(set(self.rec_of.values()))
        recording_feature = np.eye(len(recordings))
        recording_index = {rec: i for i, rec in enumerate(recordings)}

        def features(index, corrected):
            raw = self.raw[index]
            w, h = corrected['bbox'][2:]
            score = np.clip(raw['score'], 1e-6, 1 - 1e-6)
            return [math.log(score / (1 - score)), math.log(min(w, h)), math.log(w / h),
                    abs(self.relative_x[index] - .5), iou(raw['bbox'], corrected['bbox'])]

        def design(x, recs):
            normalized = (np.asarray(x) - center) / spread
            return np.column_stack([np.ones(len(x)), normalized, recording_feature[recs]])

        base, ranked, details = [], [], []
        for phase, fit in enumerate(phases):
            by_recording = [[row['coco_camera_image_id'] for row in sorted(self.rows, key=lambda r: r['sample_id'])
                             if row['recording'] == rec and row['coco_camera_image_id'] in fit]
                            for rec in recordings]
            features_fit, target, recs_fit = [], [], []
            for ids in zip(*by_recording, strict=True):
                left_out = set(ids)
                model = self.fit_models(fit - left_out, ['mat22'])['mat22']
                pred = apply_params(self.preds, model, 'mat22')
                for index, p in enumerate(pred):
                    image_id = p['image_id']
                    if image_id not in left_out or p['score'] < .3:
                        continue
                    a = gt[image_id]
                    features_fit.append(features(index, p))
                    recs_fit.append(recording_index[self.rec_of[image_id]])
                    target.append(iou(a['bbox'], p['bbox']) if a['category_id'] == p['category_id'] else 0.0)
            center = np.mean(features_fit, axis=0)
            spread = np.std(features_fit, axis=0)
            spread[spread < 1e-8] = 1
            train = design(features_fit, recs_fit)
            penalty = np.eye(train.shape[1]) * .2 * len(target)
            penalty[0, 0] = 0
            weights = np.linalg.solve(train.T @ train + penalty, train.T @ target)

            fit_model = self.fit_models(fit, ['mat22'])['mat22']
            phase_preds = apply_params(self.preds, fit_model, 'mat22')
            score_ids = phases[(phase + 1) % len(phases)]
            selected = [(i, p) for i, p in enumerate(phase_preds) if p['image_id'] in score_ids]
            base.extend(p for _, p in selected)
            confident = [(i, p) for i, p in selected if p['score'] >= .3]
            score_design = design([features(i, p) for i, p in confident],
                                  [recording_index[self.rec_of[p['image_id']]] for _, p in confident])
            quality = np.clip(score_design @ weights, -30, 30)
            updated = {i: float(.3 + .7 / (1 + np.exp(-q))) for (i, _), q in zip(confident, quality, strict=True)}
            ranked.extend(dict(p, score=updated.get(i, p['score'])) for i, p in selected)
            details.append({'phase': phase, 'fit_candidates': len(target), 'scored_candidates': len(selected),
                            'weights': weights.tolist(), 'center': center.tolist(), 'spread': spread.tolist()})
        def signatures(predictions):
            return Counter((p['image_id'], p['category_id']) for p in predictions)

        if signatures(base) != signatures(self.raw) or signatures(ranked) != signatures(base):
            raise ValueError('The calibrated scores must cover every frozen candidate exactly once')
        results = self.score({'frozen': base, 'fitted_iou': ranked}, self.ids)
        reference = read(self.gt_path.parents[2] / 'box-calibration/position-and-holdout.json')
        if results['frozen'] != reference['val600-a']['crossfit_600']['mat22']:
            raise ValueError('The M8 crossfit score changed')
        return {'inputs_sha256': self.hashes, 'models': results, 'phases': details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    outputs = parser.add_mutually_exclusive_group(required=True)
    outputs.add_argument('--output', type=Path)
    outputs.add_argument('--score-order-output', type=Path)
    outputs.add_argument('--calibrated-score-output', type=Path)
    args = parser.parse_args()
    root = ROOT / 'runs/recording-paper-scale/camera-coverage-controlled'
    if args.calibrated_score_output:
        val = Evaluation(root, 'val600-a')
        write_report(args.calibrated_score_output, val.calibrated_score_order())
        return
    if args.score_order_output:
        val = Evaluation(root, 'val600-a')
        _, crossfit = val.phases(evaluate_holdouts=False)
        results = val.score_order(crossfit)
        write_report(args.score_order_output, results)
        return
    keys = ('val600-a', 'd622-a', 'd622-b', 'd622-c', 'd622-d')
    evaluations = {key: Evaluation(root, key) for key in keys}
    for field in ('sample_id', 'source_image_sha256'):
        unique = [{row[field] for row in evaluations[key].rows if row['recording'] != SHARED_RECORDING}
                  for key in ('val600-a', 'd622-a')]
        if unique[0] & unique[1]:
            raise ValueError(f'Remaining overlap in {field}')
    results = {key: eval_set.fixed_split() for key, eval_set in evaluations.items()}
    val = evaluations['val600-a']
    phases, crossfit = val.phases(evaluate_holdouts=True)
    results['val600-a'].update(phases=phases, crossfit_600=val.score(crossfit, val.ids),
                               full_raw=val.score({'identity': val.raw}, val.ids)['identity'])
    write_report(args.output, results)


def write_report(path, results):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as report:
        json.dump(results, report, indent=2, ensure_ascii=False, allow_nan=False)
        report.write('\n')
    print(path)


if __name__ == '__main__':
    main()
