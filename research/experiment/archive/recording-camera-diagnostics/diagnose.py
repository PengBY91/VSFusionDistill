"""Recompute camera-only COCO metrics and diagnose the fixed Val1045 predictions."""

import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from statistics import median

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / 'runs/recording-repartition-5890'


def read(path):
    return json.loads(path.read_bytes())


def calculate(gt, dt, images=None, categories=None):
    ev = COCOeval(gt, dt, 'bbox')
    if images is not None:
        ev.params.imgIds = images
    if categories is not None:
        ev.params.catIds = categories
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    ap = dict(zip(('mAP', 'AP50', 'AP75', 'AR1', 'AR100'), map(float, ev.stats[[0, 1, 2, 6, 8]])))
    for threshold, index in ((90, 8), (95, 9)):
        p = ev.eval['precision'][index, :, :, 0, -1]
        p = p[p >= 0]
        ap[f'AP{threshold}'] = float(p.mean()) if p.size else None
    return ap


def score(gt, detections):
    with redirect_stdout(StringIO()):
        dt = gt.loadRes([p.copy() for p in detections])
        by_recording = defaultdict(list)
        for im in gt.imgs.values():
            by_recording[im['recording']].append(im['id'])
        return dict(
            pooled=calculate(gt, dt),
            per_class={name['name']: calculate(gt, dt, categories=[k]) for k, name in gt.cats.items()},
            per_recording={rec: calculate(gt, dt, images=ids) for rec, ids in sorted(by_recording.items())},
        )


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0, min(ay + ah, by + bh) - max(ay, by))
    shared = iw * ih
    return shared / (aw * ah + bw * bh - shared)


def center_and_size(box):
    x, y, w, h = box
    return (x + w / 2, y + h / 2), (w, h)


def from_center(center, size):
    x, y = center
    w, h = size
    return [x - w / 2, y - h / 2, w, h]


def prediction_probes(gt, predictions):
    annotations = {a['image_id']: a for a in gt.anns.values()}
    assert len(annotations) == len(gt.anns) == len(gt.imgs)
    by_image = defaultdict(list)
    for p in predictions:
        assert p['image_id'] in gt.imgs and p['category_id'] in gt.cats
        by_image[p['image_id']].append(p)

    cases = defaultdict(list)
    samples = []
    for image_id, ann in annotations.items():
        im = gt.imgs[image_id]
        candidates = by_image[image_id]
        cat = ann['category_id']
        box = ann['bbox']
        best_class_iou = max((iou(p['bbox'], box) for p in candidates if p['category_id'] == cat), default=0.)
        row = dict(sample=im['sample'], recording=im['recording'], category=gt.cats[cat]['name'],
                   best_class_iou=best_class_iou, top_class=None, top_iou=0.)
        if candidates:
            top = max(candidates, key=lambda p: p['score'])
            overlap = iou(top['bbox'], box)
            center, size = center_and_size(top['bbox'])
            gt_center, gt_size = center_and_size(box)
            row.update(top_class=gt.cats[top['category_id']]['name'], top_iou=overlap,
                       center_error_px=[t - g for t, g in zip(center, gt_center)],
                       size_ratio=[t / g for t, g in zip(size, gt_size)])
            localizable = overlap >= .5
            correct = localizable and top['category_id'] == cat
            cases['top1'].append(top)
            cases['class'].append(dict(top, category_id=cat) if localizable else top)
            cases['center'].append(dict(top, bbox=from_center(gt_center, size)) if correct else top)
            cases['size'].append(dict(top, bbox=from_center(center, gt_size)) if correct else top)
            cases['bbox'].append(dict(top, bbox=box) if correct else top)
        samples.append(row)

    return dict(all_predictions=score(gt, predictions),
                **{key: score(gt, preds) for key, preds in cases.items()}), samples


def summarize(rows):
    matched = [r for r in rows if r['top_class'] == r['category'] and r['top_iou'] >= .5]
    return dict(
        count=len(rows), missing=sum(r['top_class'] is None for r in rows),
        wrong_top=dict(Counter(r['top_class'] for r in rows if r['top_class'] is not None and r['top_class'] != r['category'])),
        top_iou75=sum(r['top_iou'] >= .75 for r in rows),
        best_same_class_iou90=sum(r['best_class_iou'] >= .90 for r in rows),
        best_same_class_iou95=sum(r['best_class_iou'] >= .95 for r in rows),
        median_size_ratio=[median(r['size_ratio'][i] for r in matched) for i in (0, 1)] if matched else None,
        median_abs_center_px=[median(abs(r['center_error_px'][i]) for r in matched) for i in (0, 1)] if matched else None,
    )


def coverage(train, val):
    names = {c['id']: c['name'] for c in train['categories']}
    source = defaultdict(list)
    output = {}
    for split, data in (('train', train), ('val', val)):
        images = {im['id']: im for im in data['images']}
        rows = defaultdict(list)
        for ann in data['annotations']:
            im = images[ann['image_id']]
            cat = names[ann['category_id']]
            rows[cat].append((im, ann))
            if split == 'train':
                source[(cat, im['scene'])].append(im['recording'])
            else:
                previous = source[(cat, im['scene'])]
                output.setdefault('val_recordings', {})[im['recording']] = dict(
                    category=cat, scene=im['scene'], train_frames_same_scene=len(previous),
                    train_recordings_same_scene=len(set(previous)),
                )
        output[split] = {
            cat: dict(frames=len(pairs), recordings=len({im['recording'] for im, _ in pairs}),
                      scenes=len({im['scene'] for im, _ in pairs}),
                      median_box_wh_px=[median(a['bbox'][i] for _, a in pairs) for i in (2, 3)])
            for cat, pairs in rows.items()
        }
    return output


def review_sensitivity(val, predictions):
    img_ids = {im['sample']: im['id'] for im in val['images']}
    gt = {a['image_id']: a for a in val['annotations']}
    top_by_id = {}
    for p in predictions:
        if p['image_id'] not in top_by_id or p['score'] > top_by_id[p['image_id']]['score']:
            top_by_id[p['image_id']] = p

    def xywh(box):
        x, y, x2, y2 = box
        return x, y, x2 - x, y2 - y

    folder = ROOT / 'DataSet/reviews/recording-repartition-camera-teacher/val-blind-review'
    results = {}
    for cohort, rows in read(folder / 'comparison.json').items():
        metrics = defaultdict(list)
        for row in rows:
            image_id = img_ids[row['sample']]
            gt_box = tuple(gt[image_id]['bbox'])
            assert xywh(row['gt_box_xyxy']) == gt_box
            review_box = xywh(row['review_box_xyxy'])
            metrics['reference_vs_published'].append(iou(review_box, gt_box))
            if image_id in top_by_id:
                top = top_by_id[image_id]['bbox']
                metrics['prediction_vs_published'].append(iou(top, gt_box))
                metrics['prediction_vs_reference'].append(iou(top, review_box))
        results[cohort] = dict(n=len(rows), **{k: median(vals) for k, vals in metrics.items()},
                               improved_against_review=sum(a > b for a, b in zip(metrics['prediction_vs_reference'],
                                                                                 metrics['prediction_vs_published'])))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gt', type=Path, default=RUN / 'data/camera-val-coco.json')
    parser.add_argument('--predictions', type=Path, default=RUN / 'evaluation/val-teacher/predictions.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--metrics-only', action='store_true')
    parser.add_argument('--prediction-probes-only', action='store_true',
                        help='Skip the Train3872 coverage and reference review when scoring another split of Train')
    args = parser.parse_args()
    assert not args.output.exists()
    with redirect_stdout(StringIO()):
        gt = COCO(str(args.gt))
    predictions = read(args.predictions)
    result = dict(gt_sha256=sha256(args.gt.read_bytes()).hexdigest(),
                  predictions_sha256=sha256(args.predictions.read_bytes()).hexdigest())
    if args.metrics_only:
        result.update(score(gt, predictions))
    else:
        assert len(gt.imgs) == 1045
        scores, samples = prediction_probes(gt, predictions)
        result.update(scores=scores, per_image=samples,
                      errors_by_class={c['name']: summarize([r for r in samples if r['category'] == c['name']])
                                       for c in gt.cats.values()},
                      errors_by_recording={rec: summarize([r for r in samples if r['recording'] == rec])
                                           for rec in sorted({r['recording'] for r in samples})})
        if not args.prediction_probes_only:
            result.update(coverage=coverage(read(RUN / 'data/camera-train-coco.json'), gt.dataset),
                          reference_review=review_sensitivity(gt.dataset, predictions))
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    main()
