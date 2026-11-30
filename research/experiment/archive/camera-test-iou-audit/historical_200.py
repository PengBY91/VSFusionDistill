"""Recompute the older, already-evaluated epoch-200 raw camera checkpoints."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys

from pycocotools.coco import COCO

from recompute import ROOT, compute, counts, digest, read


CASES = [
    ('Test600', 'Train1800 YOLOX-S', 'DataSet/archive/camera_recording_baseline/test-coco.json',
     'runs/archive/camera_recording_baseline/train/test_actual_raw_epoch200'),
    ('Test715', 'Train2472 YOLOX-M', 'DataSet/archive/scene_baseline_test715/camera-test-coco.json',
     'runs/archive/scene_camera_m_baseline/after_pilot/train/test_actual_raw_epoch200'),
    ('Test518', 'Compact Train4201 YOLOX-M', 'DataSet/compact_test518/camera-test-coco.json',
     'runs/compact_test518/camera_actual_raw_epoch200'),
]


def main(output):
    data = []
    for split, model, gt_path, run in CASES:
        identity = read(f'{run}/weight-identity.json')
        assert identity['epoch'] == 200 and identity.get('kind', 'raw') == 'raw'
        assert identity.get('test_used', identity.get('test_used_for_model_evaluation'))
        with redirect_stdout(StringIO()):
            gt = COCO(str(ROOT / gt_path))
        pred_path = f'{run}/predictions.json'
        ans = compute(gt, read(pred_path), read(f'{run}/metrics.json'))
        ans.update(split=split, model=model, weight_identity=identity, source_predictions=pred_path,
                   source_gt=gt_path, gt_sha256=digest(gt_path), predictions_sha256=digest(pred_path),
                   counts=counts(ans['by_recording'].values()))
        data.append(ans)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
