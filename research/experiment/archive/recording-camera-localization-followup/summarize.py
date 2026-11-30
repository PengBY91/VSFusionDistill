"""Recompute the short-training arms on the same original-coordinate Val GT."""

from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys

from pycocotools.coco import COCO


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'experiment/archive/recording-camera-diagnostics'))
from diagnose import RUN, prediction_probes, read, score, summarize


LOCAL = RUN / 'camera-localization-followup'
ARMS = ('control', 'l1', 'affine', 'horizontal')
BOMB, MORTAR, GRENADE = ('100lbs_aircraft_bomb', 'mortar_shell', 'incindiary_grenade')


def qualifies(candidate, control, parent):
    gain = .01
    pg = candidate['per_class'][GRENADE]['mAP']
    return (candidate['pooled']['mAP'] >= max(control['pooled']['mAP'], parent['pooled']['mAP']) + gain
            and pg >= max(control['per_class'][GRENADE]['mAP'], parent['per_class'][GRENADE]['mAP']) + gain
            and all(candidate['per_class'][name]['mAP'] >= control['per_class'][name]['mAP'] - gain
                    for name in (BOMB, MORTAR)))


def main():
    gt_path = RUN / 'data/camera-val-coco.json'
    gt_sha = sha256(gt_path.read_bytes()).hexdigest()
    with redirect_stdout(StringIO()):
        gt = COCO(str(gt_path))
    parent = score(gt, read(RUN / 'evaluation/val-teacher/predictions.json'))
    result = dict(gt_sha256=gt_sha, initialization=parent, arms={})
    reference = read(LOCAL / 'control/status.json')
    for arm in ARMS:
        root = LOCAL / arm
        status = read(root / 'status.json')
        assert status['status'] == 'completed' and status['strict_start_weights']
        assert status['val_gt_sha256'] == gt_sha and not status['test_content_read']
        for key in ('steps', 'initial_raw_sha256', 'dataset_sha256', 'lr', 'seed', 'sampler_sha256'):
            assert status[key] == reference[key], (arm, key)
        assert (status['first_batch_camera_loss_l1'] is not None) == (arm == 'l1')
        epochs = {}
        localization = {}
        for ep in (1, 2):
            source = root / f'monitor_val_actual_raw_epoch{ep:03d}'
            archived = read(source / 'metrics.json')
            preds = read(source / 'predictions.json')
            if ep == 2:
                probes, samples = prediction_probes(gt, preds)
                calculated = probes['all_predictions']
                localization = {
                    'per_class': {name: summarize([r for r in samples if r['category'] == name])
                                  for name in (BOMB, MORTAR, GRENADE)},
                    'per_recording': {rec: summarize([r for r in samples if r['recording'] == rec])
                                      for rec in sorted({r['recording'] for r in samples})},
                }
            else:
                calculated = score(gt, preds)
            for key in ('mAP', 'AP50', 'AP75', 'AR1', 'AR100'):
                assert calculated['pooled'][key] == archived['pooled'][key]
                assert all(v[key] == archived['per_class'][name][key]
                           for name, v in calculated['per_class'].items())
            epochs[str(ep)] = calculated
        result['arms'][arm] = dict(status=status, epochs=epochs, localization=localization)

    start = result['initialization']
    values = {arm: result['arms'][arm]['epochs']['2'] for arm in ARMS}
    result['qualification'] = {arm: qualifies(v, values['control'], start) for arm, v in values.items() if arm != 'control'}
    with (LOCAL / 'summary.json').open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')

    for arm, v in [('parent', start), *values.items()]:
        fields = [v['pooled']['mAP'], *(v['per_class'][name]['mAP'] for name in (BOMB, MORTAR, GRENADE)),
                  *(v['pooled'][k] for k in ('AP50', 'AP75', 'AP90', 'AP95'))]
        print(arm, '/'.join(f'{100*n:.2f}' for n in fields))
    print(result['qualification'])


if __name__ == '__main__':
    main()
