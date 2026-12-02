"""Verify and score the second-seed matched affine comparison."""

from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json

from pycocotools.coco import COCO

from summarize import BOMB, GRENADE, MORTAR, LOCAL, RUN, read, score


def summarize():
    names = ('control', 'affine')
    gt_path = RUN / 'data/camera-val-coco.json'
    with redirect_stdout(StringIO()):
        gt = COCO(str(gt_path))
    result = dict(arms={}, qualification={})
    control = read(LOCAL / 'seed1-control/status.json')
    seed0 = read(LOCAL / 'control/status.json')
    for arm in names:
        root = LOCAL / f'seed1-{arm}'
        status = read(root / 'status.json')
        assert status['status'] == 'completed' and status['strict_start_weights'] and not status['test_content_read']
        assert status['seed'] == 1 and status['steps'] == 1936
        assert status['val_gt_sha256'] == sha256(gt_path.read_bytes()).hexdigest()
        for key in ('lr', 'initial_raw_sha256', 'dataset_sha256'):
            assert status[key] == seed0[key]
        assert status['sampler_sha256'] == control['sampler_sha256']
        assert status['sampler_sha256'][:2] != seed0['sampler_sha256']
        epochs = {}
        for e in range(1, 5):
            run = root / f'monitor_val_actual_raw_epoch{e:03d}'
            val = score(gt, read(run / 'predictions.json'))
            stored = read(run / 'metrics.json')
            assert val['pooled']['mAP'] == stored['pooled']['mAP']
            assert all(m['mAP'] == stored['per_class'][k]['mAP'] for k, m in val['per_class'].items())
            epochs[str(e)] = val
            print(arm, e, '/'.join(f'{v*100:.2f}' for v in (val['pooled']['mAP'],
                  *(val['per_class'][k]['mAP'] for k in (BOMB, MORTAR, GRENADE)), val['pooled']['AP90'])))
        result['arms'][arm] = dict(status=status, epochs=epochs)

    for epoch in ('2', '4'):
        a, c = (result['arms'][arm]['epochs'][epoch] for arm in names)
        delta = {key: c['per_class'][key]['mAP'] - a['per_class'][key]['mAP'] for key in (BOMB, MORTAR, GRENADE)}
        delta['mAP'] = c['pooled']['mAP'] - a['pooled']['mAP']
        result['qualification'][epoch] = dict(delta=delta, passed=delta['mAP'] >= .01 and delta[GRENADE] >= .01
                                              and all(delta[key] >= -.01 for key in (BOMB, MORTAR)))
    with (LOCAL / 'seed1-summary.json').open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(result['qualification'])


if __name__ == '__main__':
    summarize()
