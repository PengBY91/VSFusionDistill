"""Recompute per-IoU pooled AP on the frozen Val885 prediction lists."""

from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
import json

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


ROOT = Path('/root/wzl')
GT = ROOT / 'sonar-teacher-cmold-2655/data/sonar-val-coco.json'
GROUPS = {
    'sonar-2655-kd-mechanisms': ('c-obj-flip', 'c-cls-flip', 'sonar-m-rank-flip', 'sonar-m-calibrated-rank-flip'),
    'sonar-2655-combinations': ('a-flip', 'c-flip', 'f-flip'),
}


def read(path):
    return json.loads(path.read_bytes())


def run():
    with redirect_stdout(StringIO()):
        gt = COCO(str(GT))
    assert len(gt.imgs) == len(gt.anns) == 885
    report = {}
    for root, methods in GROUPS.items():
        for seed in (0, 1):
            for method in methods:
                key = f'seed-{seed}/{method}'
                train = ROOT / root / key / 'train'
                assert read(train / 'status.json')['status'] == 'completed'
                source = train / 'monitor_val_actual_raw_epoch050'
                predictions = read(source / 'predictions.json')
                with redirect_stdout(StringIO()):
                    evaluator = COCOeval(gt, gt.loadRes(predictions), 'bbox')
                    evaluator.evaluate()
                    evaluator.accumulate()
                    evaluator.summarize()
                pooled = read(source / 'metrics.json')['pooled']
                assert all(float(evaluator.stats[i]) == pooled[k] for i, k in enumerate(('mAP', 'AP50', 'AP75')))
                precision = evaluator.eval['precision'][:, :, :, 0, -1]
                curve = {str(round(float(iou) * 100)): float(points[points >= 0].mean())
                         for iou, points in zip(evaluator.params.iouThrs, precision, strict=True)}
                assert abs(sum(curve.values()) / len(curve) - pooled['mAP']) < 1e-12
                report[key] = dict(ap_by_iou=curve, pooled=pooled,
                                   prediction_sha256=sha256((source / 'predictions.json').read_bytes()).hexdigest())
    return dict(gt_sha256=sha256(GT.read_bytes()).hexdigest(), groups=report)


if __name__ == '__main__':
    print('AUDIT_RESULT=' + json.dumps(run()))
