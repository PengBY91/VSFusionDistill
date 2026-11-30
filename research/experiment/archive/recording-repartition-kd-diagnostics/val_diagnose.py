"""Compare saved A/B Val1045 detections without running the models."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / 'runs/recording-repartition-5890'


def iou(a, b):
    w = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    h = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    area = w * h
    union = a[2] * a[3] + b[2] * b[3] - area
    return area / union if union > 0 else 0


def frame(predictions, target):
    ranked = sorted(predictions, key=lambda p: -p['score'])
    pairs = [(iou(p['bbox'], target['bbox']), p['category_id']) for p in ranked]
    correct = [overlap for overlap, category in pairs if category == target['category_id']]
    return {
        'any_best': max((p[0] for p in pairs), default=0),
        'correct_best': max(correct, default=None),
        'correct_top': correct[0] if correct else None,
        'top_iou': pairs[0][0] if pairs else 0,
        'top_class_correct': bool(pairs and pairs[0][1] == target['category_id']),
    }


def summarize(rows):
    shared = [r for r in rows if all(r[n]['correct_best'] is not None for n in 'AB')]
    result = {'n': len(rows), 'both_have_correct_candidate': len(shared)}
    for name in 'AB':
        records = [r[name] for r in rows]
        side = {'top_class_correct': sum(r['top_class_correct'] for r in records)}
        for key in ('any_best', 'correct_best', 'correct_top'):
            for threshold in (.50, .75):
                side[f'{key}_at_{threshold:.2f}'] = sum((r[key] or 0) >= threshold for r in records)
        for threshold in (.50, .75):
            side[f'top_correct_at_{threshold:.2f}'] = sum(
                r['top_class_correct'] and r['top_iou'] >= threshold for r in records)
        result[name] = side
    if shared:
        for key in ('correct_best', 'correct_top'):
            changes = [r['B'][key] - r['A'][key] for r in shared]
            result[f'shared_{key}_delta_b_minus_a'] = {
                'median': median(changes),
                'improved': sum(v > 1e-9 for v in changes),
                'worsened': sum(v < -1e-9 for v in changes),
            }
    return result


def main():
    sys.path.insert(0, str(ROOT / 'tools/analysis'))
    from recording_repartition_report import load_scope, metrics, read

    paths = {k: RUN / 'evaluation' / f'val-{k.lower()}' for k in 'AB'}
    loaded = {k: load_scope(RUN / 'data', 'val', 'sonar', d) for k, d in paths.items()}
    gt = loaded['A'][0]
    assert len(gt.imgs) == len(gt.anns) == 1045
    assert all(len(gt.imgToAnns[i]) == 1 for i in gt.imgs)
    assert loaded['B'][0].imgs == gt.imgs and loaded['B'][0].anns == gt.anns
    names = {i: cat['name'] for i, cat in gt.cats.items()}
    by_image = {k: defaultdict(list) for k in 'AB'}
    files = [RUN / 'data/sonar-val-coco.json']
    pooled = {}
    for name, (target, detections, predictions) in loaded.items():
        pooled[name] = metrics(target, detections)
        for key, value in pooled[name].items():
            official = read(paths[name] / 'metrics.json')['pooled'][key]
            assert abs(official - value) < 1e-10, (name, key, official, value)
        for p in predictions:
            assert p['image_id'] in gt.imgs and p['category_id'] in names
            by_image[name][p['image_id']].append(p)
        files.extend(paths[name] / filename for filename in ('metrics.json', 'predictions.json'))
    rows = []
    for i, image in gt.imgs.items():
        target = gt.imgToAnns[i][0]
        rows.append(dict(image_id=i, sample=image['sample'], recording=image['recording'],
                         category=names[target['category_id']],
                         **{name: frame(by_image[name][i], target) for name in 'AB'}))
    recordings = sorted({r['recording'] for r in rows})
    leave_one = {}
    for recording in recordings:
        ids = [r['image_id'] for r in rows if r['recording'] != recording]
        leave_one[recording] = {
            name: metrics(target, detections, ids=ids)
            for name, (target, detections, _) in loaded.items()
        }
    result = dict(
        input_sha256={p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        pooled=pooled, frames=summarize(rows),
        per_class={name: summarize([r for r in rows if r['category'] == name]) for name in names.values()},
        per_recording={rec: summarize([r for r in rows if r['recording'] == rec]) for rec in recordings},
        leave_one_recording_out=leave_one, rows=rows,
    )
    out = Path(__file__).with_name('val-diagnostics.json')
    with out.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(out)


if __name__ == '__main__':
    main()
