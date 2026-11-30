"""Measure the contribution of confidence ranking on fixed diagnostic predictions."""

import json
from pathlib import Path
import sys

from summarize import iou, load_coco, read, score


def probe(gt, predictions):
    refs = {ann['image_id']: ann for ann in gt.anns.values()}
    assert len(refs) == len(gt.imgs) == len(gt.anns)
    best = {}
    first = {}
    oracle = []
    for pred in predictions:
        image_id = pred['image_id']
        ref = refs[image_id]
        overlap = iou(pred['bbox'], ref['bbox']) if ref['category_id'] == pred['category_id'] else 0.0
        best[image_id] = max(best.get(image_id, 0.0), overlap)
        if image_id not in first or pred['score'] > first[image_id][0]:
            first[image_id] = pred['score'], overlap
        oracle.append(dict(pred, score=overlap))

    counts = {}
    for image_id, image in gt.imgs.items():
        entry = counts.setdefault(image['recording'], dict(images=0, top_iou95=0, any_iou95=0))
        entry['images'] += 1
        entry['top_iou95'] += first.get(image_id, (0, 0))[1] >= .95 - 1e-12
        entry['any_iou95'] += best.get(image_id, 0) >= .95 - 1e-12
    return dict(counts=counts, oracle_rank=score(gt, oracle))


def main(directory):
    result = {}
    for panel in ('p1', 'p2'):
        gt = load_coco(directory/'freeze'/panel/'query-coco.json')
        root = directory/'outputs/runs'/panel
        result[panel] = {
            arm: probe(gt, read(root/arm/node/'predictions.json'))
            for arm, node in (('parent', 'query-000'), ('other', 'query-192'),
                              ('same', 'query-192'), ('inset', 'query-192'))
        }
    with (directory/'ranking-probe.json').open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
