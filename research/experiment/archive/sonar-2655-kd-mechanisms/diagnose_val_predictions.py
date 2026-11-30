"""Decompose archived Val885 predictions by localization, category and recording."""

from collections import Counter, defaultdict
from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


ROOT = Path('/root/wzl')
PREVIOUS = ROOT / 'sonar-2655-combinations'
CURRENT = ROOT / 'sonar-2655-kd-mechanisms'
GT = ROOT / 'sonar-teacher-cmold-2655/data/sonar-val-coco.json'
GT_SHA = 'dc6bc34cd78022a463c62f06750899634e078d28cf8115c701eb42d1aff0ddf5'
KEYS = ('mAP', 'AP50', 'AP75', 'AR1')


def read(path):
    return json.loads(path.read_bytes())


def iou(prediction, target):
    x, y, w, h = prediction
    a, b, c, d = target
    intersection = max(0, min(x + w, a + c) - max(x, a)) * max(0, min(y + h, b + d) - max(y, b))
    return intersection / (w * h + c * d - intersection)


def score(gt, predictions, image_ids=None):
    with redirect_stdout(StringIO()):
        evaluator = COCOeval(gt, gt.loadRes(deepcopy(predictions)), 'bbox')
        if image_ids is not None:
            evaluator.params.imgIds = image_ids
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    return {key: float(evaluator.stats[i]) for key, i in zip(KEYS, (0, 1, 2, 6), strict=True)}


def diagnose(gt, root, by_image, by_recording, epoch):
    path = root / f'monitor_val_actual_raw_epoch{epoch:03d}'
    predictions = read(path / 'predictions.json')
    stored = read(path / 'metrics.json')['pooled']
    assert score(gt, predictions) == {key: stored[key] for key in KEYS}
    by_id = defaultdict(list)
    for row in predictions:
        by_id[row['image_id']].append(row)
    top1, oracle_class, oracle_box, oracle_center, oracle_dimensions = [], [], [], [], []
    counts = Counter()
    records = defaultdict(Counter)
    for image_id, target in by_image.items():
        recording = gt.imgs[image_id]['recording']
        options = by_id[image_id]
        counts['images'] += 1
        records[recording]['images'] += 1
        if not options:
            counts['no_detection'] += 1
            records[recording]['no_detection'] += 1
            continue
        first = max(options, key=lambda row: row['score'])
        top1.append(first)
        overlap = iou(first['bbox'], target['bbox'])
        correct = first['category_id'] == target['category_id']
        within = overlap >= .50
        any_box = any(iou(candidate['bbox'], target['bbox']) >= .50 for candidate in options)
        any_high = any(candidate['category_id'] == target['category_id']
                       and iou(candidate['bbox'], target['bbox']) >= .75 for candidate in options)
        for key, value in dict(top1_category_correct=correct, top1_iou50=within, top1_iou75=overlap >= .75,
                               top1_iou50_wrong_class=within and not correct,
                               top1_iou50_correct_class=within and correct,
                               top1_iou75_correct_class=overlap >= .75 and correct,
                               same_class_candidate75=any_high,
                               same_class_candidate75_below_top1=any_high and not (overlap >= .75 and correct),
                               missed_at_50_but_candidate_exists=not within and any_box,
                               no_candidate_iou50=not any_box).items():
            counts[key] += int(value)
            records[recording][key] += int(value)
        oracle_class.append({**first, 'category_id': target['category_id']} if within else first)
        if within and correct:
            x, y, w, h = first['bbox']
            a, b, c, d = target['bbox']
            oracle_box.append({**first, 'bbox': target['bbox']})
            oracle_center.append({**first, 'bbox': [a + (c - w) / 2, b + (d - h) / 2, w, h]})
            oracle_dimensions.append({**first, 'bbox': [x + (w - c) / 2, y + (h - d) / 2, c, d]})
        else:
            oracle_box.append(first)
            oracle_center.append(first)
            oracle_dimensions.append(first)
    assert len(top1) == 885 - counts['no_detection']
    all_ids = set(by_image)
    return dict(pooled={key: stored[key] for key in KEYS}, top1=score(gt, top1),
                top1_oracle_category=score(gt, oracle_class), top1_oracle_localization=score(gt, oracle_box),
                top1_oracle_center=score(gt, oracle_center), top1_oracle_dimensions=score(gt, oracle_dimensions),
                counts=counts, per_recording_counts=records,
                leave_one_recording={rec: score(gt, predictions, sorted(all_ids.difference(ids)))
                                     for rec, ids in by_recording.items()},
                predictions_sha256=sha256((path / 'predictions.json').read_bytes()).hexdigest())


def run(epoch):
    assert sha256(GT.read_bytes()).hexdigest() == GT_SHA
    with redirect_stdout(StringIO()):
        gt = COCO(str(GT))
    by_image = {ann['image_id']: ann for ann in gt.anns.values()}
    assert len(by_image) == len(gt.anns) == len(gt.imgs) == 885
    by_recording = defaultdict(list)
    for image in gt.imgs.values():
        by_recording[image['recording']].append(image['id'])
    assert len(by_recording) == 11
    groups = {}
    for seed in (0, 1):
        for name in ('a', 'a-flip', 'c', 'c-flip', 'f', 'f-flip'):
            key = f'seed-{seed}/{name}'
            directory = PREVIOUS / key / 'train'
            if seed == 0 and name in ('a', 'c'):
                root = 'sonar-students-2655' if name == 'a' else 'sonar-teacher-cmold-2655'
                directory = ROOT / root / name / 'train'
            groups[key] = diagnose(gt, directory, by_image, by_recording, epoch)
    for status_path in sorted(CURRENT.glob('seed-*/*/train/status.json')):
        directory = status_path.parent
        metrics = directory / f'monitor_val_actual_raw_epoch{epoch:03d}/metrics.json'
        if metrics.is_file() and (epoch != 50 or read(status_path)['status'] == 'completed'):
            key = directory.parent.relative_to(CURRENT).as_posix()
            groups[key] = diagnose(gt, directory, by_image, by_recording, epoch)
    return dict(val_gt_sha256=GT_SHA, epoch=epoch, groups=groups)


if __name__ == '__main__':
    epochs = [int(item) for item in sys.argv[1:]] or [50]
    assert all(epoch in (10, 20, 30, 40, 50) for epoch in epochs)
    result = run(epochs[0]) if len(epochs) == 1 else {epoch: run(epoch) for epoch in epochs}
    print('AUDIT_RESULT=' + json.dumps(result))
