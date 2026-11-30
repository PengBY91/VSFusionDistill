"""Compare the registered numbered boxes to frozen Train/Val references."""

from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import sys


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / 'runs/recording-repartition-5890'


def read(path):
    return json.loads(path.read_bytes())


def xyxy(box):
    x, y, w, h = box
    return x, y, x + w, y + h


def overlap(a, b):
    x, y = max(a[0], b[0]), max(a[1], b[1])
    w, h = max(0, min(a[2], b[2]) - x), max(0, min(a[3], b[3]) - y)
    size = lambda box: (box[2] - box[0]) * (box[3] - box[1])
    return w * h / (size(a) + size(b) - w * h)


def main(folder):
    key = read(folder / 'key.json')
    review = read(folder / 'assistant-boxes.json')['boxes']
    assert len(key) == len(review) == 18
    originals = {}
    for role in ('train', 'val'):
        coco = read(RUN / f'data/camera-{role}-coco.json')
        originals[role] = {a['image_id']: a for a in coco['annotations']}
    top = {}
    for p in read(RUN / 'evaluation/val-teacher/predictions.json'):
        i = p['image_id']
        if i not in top or p['score'] > top[i]['score']:
            top[i] = p
    lines = []
    groups = defaultdict(list)
    for im in key:
        role, category, code = (im[k] for k in ('role', 'category', 'code'))
        ref = originals[role][im['id']]
        assert ref['category_id'] == category
        a, b = xyxy(ref['bbox']), review[code]
        assert 0 <= b[0] < b[2] <= 640 and 0 <= b[1] < b[3] <= 360
        row = dict(code=code, sample=im['sample'], recording=im['recording'], role=role, category=category,
                   published_box=a, manual_box=b, published_vs_manual_iou=overlap(a,b),
                   published_minus_manual_edges=[x-y for x,y in zip(a,b)],
                   published_minus_manual_height=(a[3]-a[1])-(b[3]-b[1]))
        p = top.get(im['id']) if role == 'val' else None
        if p is not None:
            c = xyxy(p['bbox'])
            row.update(model_box=c, model_class=p['category_id'],
                       model_vs_published_iou=overlap(c, a), model_vs_manual_iou=overlap(c, b))
        groups[f'{role}-{category}'].append(row)
        if role == 'val' and category == 3:
            priority = im['recording'][-6:] in {'120653', '120912'}
            groups['val-grenade-priority' if priority else 'val-grenade-other'].append(row)
        lines.append(row)

    def summarize(rows):
        result = dict(n=len(rows), median_published_vs_manual_iou=median(r['published_vs_manual_iou'] for r in rows),
                      median_published_minus_manual_height=median(r['published_minus_manual_height'] for r in rows),
                      median_published_minus_manual_edges=[median(r['published_minus_manual_edges'][i] for r in rows)
                                                           for i in range(4)])
        model = [r for r in rows if 'model_box' in r]
        if model:
            result.update(median_model_vs_published_iou=median(r['model_vs_published_iou'] for r in model),
                          median_model_vs_manual_iou=median(r['model_vs_manual_iou'] for r in model),
                          model_closer_to_manual=sum(r['model_vs_manual_iou'] > r['model_vs_published_iou'] for r in model))
        return result

    result = dict(rows=lines, groups={key: summarize(rows) for key, rows in groups.items()})
    with (folder / 'comparison.json').open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
