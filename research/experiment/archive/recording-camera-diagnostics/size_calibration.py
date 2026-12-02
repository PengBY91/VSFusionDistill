"""Probe whether box-size bias estimated on Train transfers to fixed Val1045."""

import argparse
from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import shutil
from statistics import median

from pycocotools.coco import COCO

from diagnose import RUN, center_and_size, from_center, iou, read, score
from resolution_probe import digest, dump, evaluate


def prepare(output):
    data = RUN / 'data'
    coco = read(data / 'camera-train-coco.json')
    rows = {r['sample_id']: r for r in read(data / 'camera-train-dataset.json')}
    ledger = read(data / 'files-sha256.json')
    by_rec = defaultdict(list)
    for im in coco['images']:
        by_rec[im['recording']].append(im)
    selected = []
    for candidates in by_rec.values():
        candidates.sort(key=lambda im: int(im['sample'].rsplit('_', 1)[1]))
        n = min(len(candidates), 12)
        indices = [round(j * (len(candidates) - 1) / (n - 1)) for j in range(n)] if n > 1 else [0]
        selected.extend(candidates[j] for j in indices)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'camera').mkdir()
    for im in selected:
        relative = im['file_name']
        assert digest(data / relative) == ledger[relative]
        shutil.copyfile(data / relative, output / relative)
    ids = {im['id'] for im in selected}
    gt = dict(coco, images=selected, annotations=[a for a in coco['annotations'] if a['image_id'] in ids])
    dump(output / 'camera-train-coco.json', gt)
    dump(output / 'camera-train-dataset.json', [rows[im['sample']] for im in selected])


def apply_calibration(data, prediction_dir, output):
    train = read(data / 'camera-train-coco.json')
    train_gt = {a['image_id']: a for a in train['annotations']}
    train_predictions = read(prediction_dir / 'train/predictions.json')
    highest = {}
    for pred in train_predictions:
        k = pred['image_id']
        if k not in highest or pred['score'] > highest[k]['score']:
            highest[k] = pred
    ratios = defaultdict(list)
    for k, pred in highest.items():
        ann = train_gt[k]
        if pred['category_id'] == ann['category_id'] and iou(pred['bbox'], ann['bbox']) >= .5:
            ratios[ann['category_id']].append([g / p for g, p in zip(ann['bbox'][2:], pred['bbox'][2:])])
    assert set(ratios) == {c['id'] for c in train['categories']}

    def fit(rows):
        return [median(r[i] for r in rows) for i in (0, 1)]

    pooled = fit([row for group in ratios.values() for row in group])
    global_factors = {category: pooled for category in ratios}
    class_factors = {category: fit(group) for category, group in ratios.items()}
    unit_factors = {category: (1., 1.) for category in ratios}
    with redirect_stdout(StringIO()):
        gt = COCO(str(RUN / 'data/camera-val-coco.json'))
    val_preds = read(RUN / 'evaluation/val-teacher/predictions.json')

    def resize(pred, factors):
        center, size = center_and_size(pred['bbox'])
        x, y, w, h = from_center(center, [s * f for s, f in zip(size, factors[pred['category_id']])])
        image = gt.imgs[pred['image_id']]
        x1, y1 = max(0, x), max(0, y)
        return dict(pred, bbox=[x1, y1, max(0, min(image['width'], x + w) - x1),
                                max(0, min(image['height'], y + h) - y1)])

    proof = dict(train_images=len(train_gt),
                 train_predictions_used={k: len(rows) for k, rows in ratios.items()},
                 global_factors=global_factors, class_factors=class_factors,
                 train_gt_sha256=digest(data / 'camera-train-coco.json'),
                 train_predictions_sha256=digest(prediction_dir / 'train/predictions.json'),
                 val_predictions_sha256=digest(RUN / 'evaluation/val-teacher/predictions.json'),
                 original=score(gt, val_preds),
                 original_clipped=score(gt, [resize(p, unit_factors) for p in val_preds]),
                 global_size=score(gt, [resize(p, global_factors) for p in val_preds]),
                 class_size=score(gt, [resize(p, class_factors) for p in val_preds]))
    assert not output.exists()
    dump(output, proof)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data, source, repo, output = (p.resolve() for p in (args.data, args.source, args.repo, args.output))
    prepare(data)
    evaluate(data, source, repo, output, gt_name='camera-train-coco.json', sides=('train',))
    apply_calibration(data, output, output / 'val-calibration.json')


if __name__ == '__main__':
    main()
