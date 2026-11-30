"""Check whether a single Val recording accounts for the matched affine gain."""

from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys

from pycocotools.coco import COCO

from summarize import LOCAL, RUN, read
from diagnose import calculate


def main(prefix, epoch, target):
    with redirect_stdout(StringIO()):
        gt = COCO(str(RUN / 'data/camera-val-coco.json'))
        data = {arm: gt.loadRes(read(LOCAL / f'{prefix}{arm}/monitor_val_actual_raw_epoch{epoch:03d}/predictions.json'))
                for arm in ('control', 'affine')}
    recordings = defaultdict(set)
    for i, row in gt.imgs.items():
        recordings[row['recording']].add(i)
    assert len(recordings) == 11
    priority = [rec for rec in recordings if rec[-6:] in {'120653','120912'}]
    assert len(priority) == 2
    scenarios = {'all': set(), **recordings, '120653-and-120912': set.union(*(recordings[r] for r in priority))}

    result = {}
    for label, exclude in scenarios.items():
        ids = sorted(set(gt.imgs) - exclude)
        with redirect_stdout(StringIO()):
            values = {arm: dict(pooled=calculate(gt, p, images=ids),
                                per_class={cat['name']: calculate(gt, p, images=ids, categories=[cat['id']])
                                           for cat in gt.cats.values()}) for arm,p in data.items()}
        a, c = values['control'], values['affine']
        delta = dict(pooled=c['pooled']['mAP'] - a['pooled']['mAP'],
                     **{key: m['mAP'] - a['per_class'][key]['mAP'] for key, m in c['per_class'].items()})
        result[label] = dict(n=len(ids), delta=delta, **values)

    with target.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    prefixes = {'seed0': '', 'seed1': 'seed1-'}
    main(prefixes[sys.argv[1]], int(sys.argv[2]), Path(sys.argv[3]))
