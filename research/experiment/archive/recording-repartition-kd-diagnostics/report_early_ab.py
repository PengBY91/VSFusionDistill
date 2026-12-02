"""Recompute fixed-epoch Val1045 frame diagnostics and summarize B gradients."""
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean, median
import sys

from val_diagnose import frame, summarize
from summarize_early_rank import log_softmax

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'tools/analysis'))
from recording_repartition_report import load_scope, metrics, read

MILESTONES = (1, 3, 5, 10)


def val_result(data, group, epoch):
    path = group / f'monitor_val_actual_raw_epoch{epoch:03d}'
    gt, dt, predictions = load_scope(data, 'val', 'sonar', path)
    assert len(gt.imgs) == len(gt.anns) == 1045
    saved = read(path / 'metrics.json')
    pooled = metrics(gt, dt)
    assert all(abs(v - saved['pooled'][k]) < 1e-10 for k, v in pooled.items())
    by_id = defaultdict(list)
    for p in predictions:
        by_id[p['image_id']].append(p)
    rows = {}
    for i, image in gt.imgs.items():
        (target,) = gt.imgToAnns[i]
        rows[i] = dict(sample=image['sample'], recording=image['recording'],
                       category=gt.cats[target['category_id']]['name'],
                       values=frame(by_id[i], target))
    return rows, {k: saved[k] for k in ('pooled', 'per_class', 'per_recording')}


def diagnose(data, root, epoch):
    a, summary_a = val_result(data, root / 'a', epoch)
    b, summary_b = val_result(data, root / 'b', epoch)
    assert a.keys() == b.keys()
    rows = []
    for i, entry in a.items():
        identity = {k: entry[k] for k in ('sample', 'recording', 'category')}
        assert all(b[i][k] == v for k, v in identity.items())
        rows.append(dict(**identity, A=entry['values'], B=b[i]['values']))
    breakdown = {k: {v: summarize([r for r in rows if r[k] == v])
                     for v in sorted({r[k] for r in rows})} for k in ('recording', 'category')}
    return dict(A=summary_a, B=summary_b, frames=summarize(rows), **breakdown)


def gradient_result(root, epoch):
    batches = read(root / 'b' / f'gradients_epoch{epoch:03d}.json')
    assert len(batches) == 8
    out = {}
    for key in batches[0]['comparisons']:
        observations = [b['comparisons'][key] for b in batches]
        valid = [o for o in observations if o['ratio'] is not None and o['cosine'] is not None]
        out[key] = dict(valid_batches=len(valid), median_ratio=median(o['ratio'] for o in valid),
                        median_cosine=median(o['cosine'] for o in valid),
                        conflict_batches=sum(o['ratio'] >= .1 and o['cosine'] <= -.2 for o in valid))
    trace = read(root / 'b' / f'rank_diagnostics_epoch{epoch:03d}.json')
    assert trace['count'] == 32
    mse, kl = [], []
    for pair in trace['rows']:
        camera, sonar = pair['camera'], pair['sonar']
        assert camera['sample_id'] == sonar['sample_id']
        mse.append((camera['objectness'] - sonar['objectness']) ** 2)
        p = log_softmax(camera['class_logits'])
        q = log_softmax(sonar['class_logits'])
        kl.append(sum(math.exp(a) * (a - b) for a, b in zip(p, q)))
    return dict(hits=trace['hits'], gradients=out, objectness_mse=mean(mse), class_kl_T2=mean(kl))


def main(root):
    data = ROOT / 'runs/recording-repartition-5890/data'
    status = {k: read(root / k / 'status.json') for k in 'ab'}
    for group in 'ab':
        assert status[group]['status'] == 'completed' and status[group]['updates'] == 4840
        assert status[group]['test_content_read'] is False
    for field in ('dataset_sha256', 'source_freeze_sha256', 'gpu', 'first_lr', 'last_lr', 'manifest_sha256'):
        assert status['a'][field] == status['b'][field]
    assert read(root / 'a/training-contract.json') == read(root / 'b/training-contract.json')
    val = {e: diagnose(data, root, e) for e in MILESTONES}
    gradient = {e: gradient_result(root, e) for e in (0, *MILESTONES)}
    tradeoff = {}
    for epoch, result in val.items():
        a, b = [result['frames'][name] for name in 'AB']
        tradeoff[epoch] = (b['top_class_correct'] > a['top_class_correct'] and
                           b['any_best_at_0.75'] < a['any_best_at_0.75'])
    first_persistent = next((a for a, b in zip(MILESTONES, MILESTONES[1:])
                             if tradeoff[a] and tradeoff[b]), None)
    report = dict(status=status, val=val, gradient=gradient, tradeoff_by_epoch=tradeoff,
                  tradeoff_first_two_consecutive_observations=first_persistent)
    with (root / 'early-ab-report.json').open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    for e, v in val.items():
        print('epoch', e, 'pooled A/B',
              [[round(100*v[n]['pooled'][m], 3) for m in ('mAP', 'AP50', 'AP75')] for n in 'AB'],
              'correct class', [v['frames'][n]['top_class_correct'] for n in 'AB'],
              'any IoU≥.75', [v['frames'][n]['any_best_at_0.75'] for n in 'AB'])
    for e, v in gradient.items():
        print('epoch', e, 'Top1', v['hits'], 'mse', v['objectness_mse'], 'kl', v['class_kl_T2'],
              'grad', v['gradients']['cls_vs_bbox'])


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
