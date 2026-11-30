"""Score a trained coverage-contrast arm on a frozen camera evaluation set."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import math
import sys

from prepare_scene_baselines import dump, sha
from recording_repartition_runtime import read
from run_camera_first_distribution import high_iou


def evaluate(args):
    raw = args.weight or (args.run / 'train/raw_epoch_50.pth')
    config = args.config or (args.run / 'train/resolved_config.py')
    if args.weight is None:
        state = read(args.run / 'train/status.json')
        assert state['status'] == 'completed' and state['completed_epochs'] == 50
        counts = read(args.run / 'data/manifest.json')['counts']
        expected_updates = ((counts['train'] + 7) // 8) * 50
        assert state['updates'] == expected_updates, (state['updates'], expected_updates)
        assert sha(raw) == state['raw_sha256']
    if args.expect_sha256 is not None:
        assert sha(raw) == args.expect_sha256
    files = read(args.data / 'files-sha256.json')
    dataset_name = next(name for name in files if name.endswith('dataset.json'))
    coco_name = next(name for name in files if name.endswith('coco.json'))
    dataset_path = args.data / dataset_name
    coco_path = args.data / coco_name
    rows = read(dataset_path)
    expected_ids = {row['coco_camera_image_id'] for row in rows}
    assert len(rows) == args.expected_count and len(expected_ids) == args.expected_count
    assert sha(dataset_path) == files[dataset_name]
    assert sha(coco_path) == files[coco_name]
    for row in rows:
        path = args.data / row['fp_camera']
        assert path.is_file() and sha(path) == row['source_image_sha256'], row['fp_camera']

    sys.path.insert(0, str(args.repo))
    import torch
    from mmengine.config import Config
    from mmengine.runner import Runner
    from mmengine.utils import import_modules_from_strings
    from aodet.cuda_compat import install_nms_cpu_fallback
    from aodet.torch_load_compat import trusted_torch_load
    from camera_baseline_runtime import evaluate_val

    cfg = Config.fromfile(config, import_custom_modules=False)
    det = cfg.model.test_cfg
    assert det.score_thr == 0.01 and det.nms.iou_threshold == 0.65 and det.max_per_img == 100
    args.output.mkdir(exist_ok=False)
    cfg.work_dir = str(args.output)
    import_modules_from_strings(**cfg.custom_imports)
    spec = cfg.train_dataloader.to_dict()
    spec['sampler']['shuffle'] = False
    spec['dataset']['ann_file'] = str(dataset_path)
    spec['dataset']['pipeline'] = cfg.to_dict()['test_pipeline']

    seen = Counter()
    install_nms_cpu_fallback()
    with trusted_torch_load():
        loader = Runner.build_dataloader(spec, seed=0)
        runner = Runner.from_cfg(cfg)
        saved = torch.load(raw, map_location='cpu', weights_only=False)
        runner.model.load_state_dict(saved['state_dict'], strict=True)

        class CameraModel:
            def eval(self):
                runner.model.eval()

            def test_step(self, batch):
                detections = runner.model.test_step(batch)['camera']
                seen.update(item.metainfo['coco_image_id'] for item in detections)
                return {'camera': detections}

        metrics = evaluate_val(CameraModel(), loader, coco_path, args.output)

    assert seen == Counter(expected_ids)
    predictions_path = args.output / 'predictions.json'
    predictions = read(predictions_path)
    assert all(math.isfinite(x) for row in predictions for x in [row['score'], *row['bbox']])
    assert metrics['counts']['images'] == metrics['counts']['gt'] == args.expected_count
    metrics['pooled'].update(high_iou(coco_path, predictions_path))
    dump(args.output / 'metrics.json', metrics)
    dump(args.output / 'completion.json', {
        'status': 'completed',
        'source': args.source_label,
        'raw_sha256': sha(raw),
        'dataset_sha256': sha(dataset_path),
        'coco_sha256': sha(coco_path),
        'processed_once': len(seen),
        'metrics_sha256': sha(args.output / 'metrics.json'),
        'predictions_sha256': sha(predictions_path),
        'torch': str(torch.__version__),
        'cuda': torch.version.cuda,
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('run', 'data', 'repo', 'output'):
        parser.add_argument(f'--{field}', required=True, type=lambda p: Path(p).resolve())
    parser.add_argument('--weight', type=lambda p: Path(p).resolve())
    parser.add_argument('--config', type=lambda p: Path(p).resolve())
    parser.add_argument('--expect-sha256')
    parser.add_argument('--expected-count', type=int, default=622)
    parser.add_argument('--source-label', default='frozen D622 dev holdout')
    evaluate(parser.parse_args())
