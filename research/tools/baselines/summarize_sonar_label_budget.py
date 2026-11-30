"""Summarize completed fixed checkpoints within each sonar budget experiment."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median
import sys


ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_bytes())


def inspect(root, arm, epochs, step_count):
    directory = root / f'train-{arm}'
    if not (directory / 'status.json').exists():
        return {}
    status = read(directory / 'status.json')
    if 'initial_student_sha256' not in status:
        return {}
    results = {}
    for epoch in epochs:
        step = str(epoch * step_count)
        if step not in status.get('val', {}):
            continue
        metrics = read(directory / f'monitor_val_actual_raw_epoch{epoch:03d}/metrics.json')
        assert metrics['counts']['images'] == metrics['counts']['gt'] == 1045
        assert metrics['pooled'] == status['val'][step]
        results[step] = {k: metrics[k] for k in ('pooled', 'per_class', 'per_recording')}
    filename = root / f'check-{arm}/checks.json'
    preflight = read(filename)
    for key in ('initial_student_sha256', 'schedule_sha256', 'dataset_sha256', 'teacher_sha256'):
        assert preflight[key] == status[key]
    response = preflight['teacher_responses']
    checked = dict(gradient_norms=[row['gradient_norm'] for row in preflight['batches']])
    if response:
        checked.update(frames=len(response), correct_class=sum(row['correct_class'] for row in response),
                       iou_50=sum(row['iou'] >= .50 for row in response),
                       median_objectness=median(row['objectness'] for row in response))
    return dict(status=status, preflight=checked, fixed_steps=results)


def chosen_metric(metrics):
    return {k: metrics[k] for k in ('mAP', 'AP50', 'AP75')}


def contrast(a, b):
    return {k: b[k]-v for k, v in a.items()}


def recording_scores(recording):
    return chosen_metric(recording.get('metrics', recording))


def diagnostic(root, left, right, epoch):
    sys.path.insert(0, str(ROOT / 'experiment/archive/recording-repartition-kd-diagnostics'))
    from val_diagnose import frame, summarize

    gt_path = ROOT / 'runs/recording-repartition-5890/data/sonar-val-coco.json'
    gt = read(gt_path)
    gt_by_image = {ann['image_id']: ann for ann in gt['annotations']}
    by_side = {}
    hashes = {}
    for side, arm in (('A', left), ('B', right)):
        source = root / f'train-{arm}/monitor_val_actual_raw_epoch{epoch:03d}/predictions.json'
        hashes[side] = hashlib.sha256(source.read_bytes()).hexdigest()
        rows = defaultdict(list)
        for pred in read(source):
            assert pred['image_id'] in gt_by_image and pred['category_id'] in (1, 2, 3)
            rows[pred['image_id']].append(pred)
        by_side[side] = rows
    rows = []
    by_class = defaultdict(list)
    by_recording = defaultdict(list)
    class_changes = Counter()
    for image in gt['images']:
        image_id = image['id']
        target = gt_by_image[image_id]
        item = {side: frame(preds[image_id], target) for side, preds in by_side.items()}
        rows.append(item)
        by_class[target['category_id']].append(item)
        by_recording[image['recording']].append(item)
        if item['A']['top_class_correct'] != item['B']['top_class_correct']:
            side = 'B' if item['A']['top_class_correct'] else 'A'
            wrong = max(by_side[side][image_id], key=lambda p: p['score'], default=None)
            class_changes[(image['recording'], target['category_id'],
                           wrong['category_id'] if wrong else None, side)] += 1
    return dict(predictions_sha256=hashes, overall=summarize(rows),
                per_class={k: summarize(v) for k, v in by_class.items()},
                per_recording={k: summarize(v) for k, v in by_recording.items()},
                changed_top_classes=[dict(recording=rec, target=cat, predicted=pred, wrong_side=side, count=count)
                                     for (rec, cat, pred, side), count in class_changes.items()])


def compare(root, component, confirm):
    if confirm:
        labels, epochs = ('a', 'obj'), (2, 5, 10)
    elif component:
        labels, epochs = ('a', 'both', 'cls', 'obj', 'gt-query'), (1, 2)
    else:
        labels, epochs = ('1800-a', '1800-b', '3872-a', '3872-b'), (10, 20, 50)
    arms = {label: inspect(root, label, epochs, 225) for label in labels}
    if confirm:
        pairs = (('a', 'obj'),)
    elif component:
        pairs = (('a', 'both'), ('both', 'cls'), ('both', 'obj'), ('a', 'obj'), ('both', 'gt-query'), ('a', 'gt-query'))
    else:
        pairs = (('1800-a', '1800-b'), ('3872-a', '3872-b'))
    results = {}
    for a, b in pairs:
        if not arms[a] or not arms[b]:
            continue
        sa, sb = [arms[k]['status'] for k in (a, b)]
        for key in ('schedule_sha256', 'initial_student_sha256', 'gpu', 'dataset_sha256'):
            assert sa[key] == sb[key]
        pairs_by_step = {}
        for step, ma in arms[a]['fixed_steps'].items():
            mb = arms[b]['fixed_steps'].get(step)
            if not mb:
                continue
            pairs_by_step[step] = dict(a=chosen_metric(ma['pooled']), b=chosen_metric(mb['pooled']),
                delta=contrast(chosen_metric(ma['pooled']), chosen_metric(mb['pooled'])),
                delta_per_class={k: contrast(chosen_metric(ma['per_class'][k]), chosen_metric(v))
                                 for k, v in mb['per_class'].items()},
                delta_per_recording={k: contrast(recording_scores(ma['per_recording'][k]), recording_scores(v))
                                     for k, v in mb['per_recording'].items()},
                diagnostics=diagnostic(root, a, b, int(step)//225))
        results[f'{b}_minus_{a}'] = pairs_by_step
    budget_effects = {}
    if not (component or confirm) and len(results) == 2:
        small = results['1800-b_minus_1800-a']
        full = results['3872-b_minus_3872-a']
        for step in small.keys() & full.keys():
            budget_effects[step] = dict(kd_gain_change=contrast(full[step]['delta'], small[step]['delta']),
                                          small_kd_vs_full_supervised=contrast(full[step]['a'], small[step]['b']))
    return dict(arms=arms, paired_deltas=results, budget_effects=budget_effects)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--components', action='store_true')
    mode.add_argument('--confirm-objectness', action='store_true')
    args = parser.parse_args()
    summary = compare(args.root, args.components, args.confirm_objectness)
    destination = args.root / 'comparison.json'
    temp = destination.with_suffix('.tmp')
    temp.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(destination)
    print(json.dumps({pair: {step: row['delta'] for step, row in values.items()}
                      for pair, values in summary['paired_deltas'].items()}, indent=2))
