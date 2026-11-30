"""Summarize recorded camera predictions without rerunning evaluation or training."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from audit_short_sonar_brackets import iou
from inputs import dump, read


def summarize(coco, predictions):
    annotations = {a['image_id']: a for a in coco['annotations']}
    by_image, by_recording = defaultdict(list), defaultdict(list)
    for row in predictions:
        assert row['image_id'] in annotations
        by_image[row['image_id']].append(row)
    for image in coco['images']:
        annotation = annotations[image['id']]
        category = annotation['category_id']
        candidates = sorted(by_image[image['id']], key=lambda row: -row['score'])
        top_class = candidates[0]['category_id'] if candidates else None
        overlaps = [(iou(row['bbox'], annotation['bbox']), row['category_id']) for row in candidates]
        best = max((value for value, _ in overlaps), default=0.)
        correct = max((value for value, cat in overlaps if cat == category), default=0.)
        by_recording[image['recording']].append((category, top_class, best, correct))
    result = {}
    for rec, rows in sorted(by_recording.items()):
        matches = {f'IoU_ge_{int(t*100)}': dict(
            any_class=sum(a >= t for _, _, a, _ in rows),
            correct_class=sum(c >= t for _, _, _, c in rows)) for t in (.50, .75, .90, .95)}
        result[rec] = dict(images=len(rows), top_wrong=sum(top != cat for cat, top, _, _ in rows),
            top_classes=Counter(str(top) for _, top, _, _ in rows), any_class_best_median=median(r[2] for r in rows),
            correct_class_best_median=median(r[3] for r in rows), **matches)
    return result


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for field in ('val', 'predictions', 'output'):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    dump(args.output, summarize(read(args.val), read(args.predictions)))
