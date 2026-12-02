"""Score mirrored camera inference and same-class matched-box averages."""

import argparse
from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / 'experiment/archive/recording-camera-diagnostics'), str(ROOT / 'tools/baselines')]
from diagnose import iou, read, score, RUN
from resolution_probe import digest, WEIGHT_SHA


def average_boxes(normal, matched, *, minimum_overlap=.5):
    mirrors = defaultdict(list)
    for p in matched:
        mirrors[p['image_id'], p['category_id']].append(p)
    averaged = []
    count = 0
    for p in sorted(normal, key=lambda row: row['score'], reverse=True):
        available = mirrors[p['image_id'], p['category_id']]
        if available:
            index = max(range(len(available)), key=lambda i: iou(p['bbox'], available[i]['bbox']))
            if iou(p['bbox'], available[index]['bbox']) >= minimum_overlap:
                mirror = available.pop(index)
                p = dict(p, bbox=[(a+b)*.5 for a, b in zip(p['bbox'], mirror['bbox'])])
                count += 1
        averaged.append(p)
    assert len(averaged) == len(normal)
    return averaged, count


def main(repo, output, parent=None, *, exposure=False, ema=False):
    sys.path.insert(0, str(repo))
    import cv2
    import numpy as np
    import torch
    from mmengine.config import Config
    from mmengine.runner import Runner
    from mmengine.utils import import_modules_from_strings
    from pycocotools.coco import COCO
    from aodet.cuda_compat import install_nms_cpu_fallback
    from aodet.torch_load_compat import trusted_torch_load
    from camera_baseline_runtime import evaluate_val

    torch.set_num_threads(4)
    data = RUN / 'data'
    if parent is None:
        parent = RUN / 'camera-diagnostics/source'
        expected_epoch, weight_name, expected_name = 50, 'raw_epoch_50.pth', 'recording_repartition_camera_m'
    else:
        expected_epoch, weight_name, expected_name = 2, 'raw.pth', f'recording_camera_localization_{parent.name}'
    status = read(parent / 'status.json')
    expected_kind = 'ema' if ema else 'raw'
    if ema:
        assert expected_epoch == 2 and not exposure
        weight_name = 'ema.pth'
        identity = read(parent / 'ema-identity.json')
        assert identity['raw_sha256'] == status['raw_sha256'] and identity['parent_sha256'] == status['checkpoint_sha256']
    weight = parent / weight_name
    weight_sha = identity['ema_sha256'] if ema else status['raw_sha256']
    assert status['status'] == 'completed' and torch.cuda.is_available() and digest(weight) == weight_sha
    if expected_epoch == 50:
        assert weight_sha == WEIGHT_SHA
    cfg = Config.fromfile(str(parent / 'resolved_config.py'), import_custom_modules=False)
    assert cfg.experiment_name == expected_name and cfg.test_dataloader is None
    cfg.work_dir = str(output)
    import_modules_from_strings(**cfg.custom_imports)
    output.mkdir(parents=True, exist_ok=False)
    gt_path = data / 'camera-val-coco.json'
    with trusted_torch_load():
        runner = Runner.from_cfg(cfg)
        saved = torch.load(weight, map_location='cpu', weights_only=False)
        identity = saved['workflow_weight_identity']
        assert identity['kind'] == expected_kind and identity['epoch'] == expected_epoch and identity['verified_against_live_models']
        assert identity['parent_sha256'] == status['checkpoint_sha256']
        runner.model.load_state_dict(saved['state_dict'], strict=True)
        install_nms_cpu_fallback()
        spec = cfg.train_dataloader.to_dict()
        spec['sampler']['shuffle'] = False
        spec['dataset']['ann_file'] = str(data / 'camera-val-dataset.json')
        spec['dataset']['pipeline'] = cfg.test_pipeline
        loader = Runner.build_dataloader(spec, seed=0)
        assert len(loader.dataset) == 1045

        def change_value(img, value):
            bgr = np.ascontiguousarray(img[:, :360].transpose(1, 2, 0))
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            hsv[:, :, 2] = np.clip(hsv[:, :, 2].astype(np.int16) + value, 0, 255)
            result = img.copy()
            result[:, :360] = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR).transpose(2, 0, 1)
            return result

        class Adapter:
            def __init__(self, mirror=False, value=0):
                self.mirror = mirror
                self.value = value

            def eval(self):
                runner.model.eval()

            def test_step(self, batch):
                if self.mirror:
                    images = batch['img_camera']
                    assert all(im.shape[-1] == 640 for im in images)
                    batch['img_camera'] = [im[..., ::-1].copy() for im in images]
                if self.value:
                    batch['img_camera'] = [change_value(im, self.value) for im in batch['img_camera']]
                predictions = runner.model.test_step(batch)['camera']
                if self.mirror:
                    for ds in predictions:
                        boxes = ds.pred_instances.bboxes
                        assert ds.metainfo['ori_shape'] == (360, 640)
                        boxes[:, [0, 2]] = 640 - boxes[:, [2, 0]]
                return dict(camera=predictions)

        variants = {'original': Adapter()}
        if exposure:
            variants.update(darker=Adapter(value=-15), brighter=Adapter(value=15))
        elif not ema:
            variants.update(mirror=Adapter(mirror=True))
        with redirect_stdout(StringIO()):
            for name, adapter in variants.items():
                result = evaluate_val(adapter, loader, gt_path, output / name)
                assert result['counts']['images'] == result['counts']['gt'] == 1045
            gt = COCO(str(gt_path))
    predictions = {name: read(output / name / 'predictions.json') for name in variants}
    combined = dict(gpu=torch.cuda.get_device_name(), gt_sha256=digest(gt_path),
                    weights_sha256=weight_sha, weight_kind=expected_kind)
    if not exposure and not ema:
        normal = predictions['original']
        averaged, count = average_boxes(normal, predictions['mirror'])
        predictions['averaged'] = averaged
        combined.update(matches=count, original_count=len(normal))
        (output / 'averaged-predictions.json').write_text(json.dumps(averaged) + '\n', encoding='utf-8')
    combined.update({name: score(gt, rows) for name, rows in predictions.items()})
    (output / 'metrics.json').write_text(json.dumps(combined, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('parent', type=Path, nargs='?')
    parser.add_argument('--exposure', action='store_true')
    parser.add_argument('--ema', action='store_true')
    args = parser.parse_args()
    main(args.repo.resolve(), args.output.resolve(), args.parent.resolve() if args.parent else None,
         exposure=args.exposure, ema=args.ema)
