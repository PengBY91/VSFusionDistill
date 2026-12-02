"""Evaluate the frozen epoch-50 camera teacher on the workflow Test973."""

import argparse
from collections import Counter
from pathlib import Path
import math
import sys

from prepare_scene_baselines import dump, sha
from recording_repartition_runtime import read
from run_camera_first_distribution import high_iou


def verify_camera_test(data, development, freeze):
    test_freeze = read(data / 'test-freeze.json')
    assert test_freeze['source_freeze_sha256'] == freeze['test_release_freeze_sha256']
    assert test_freeze['source_sha256']['test.txt'] == freeze['test_paired_identity_sha256']
    assert test_freeze['source_sha256']['camera_test_coco.json'] == freeze['test_release_camera_coco_sha256']
    hashes_path = data / 'test-files-sha256.json'
    assert sha(hashes_path) == test_freeze['dataset_sha256'] == freeze['test_package_sha256']
    hashes = read(hashes_path)
    coco_path = data / 'camera-test-coco.json'
    dataset_path = data / 'camera-test-dataset.json'
    assert sha(coco_path) == hashes[coco_path.name]
    assert sha(dataset_path) == hashes[dataset_path.name]

    coco = read(coco_path)
    rows = read(dataset_path)
    images = {row['id']: row for row in coco['images']}
    annotations = {row['image_id']: row for row in coco['annotations']}
    sample_ids = {row['sample_id'] for row in rows}
    recordings = {row['recording'] for row in rows}
    ids = {row['coco_camera_image_id'] for row in rows}
    assert len(rows) == len(images) == len(annotations) == len(sample_ids) == len(ids) == freeze['test_images']
    assert len(recordings) == freeze['test_recordings']
    assert ids == images.keys() == annotations.keys()
    for field in ('sample_id', 'recording', 'source_image_sha256'):
        assert {row[field] for row in rows}.isdisjoint(row[field] for row in development), field
    for row in rows:
        image_id = row['coco_camera_image_id']
        image, annotation = images[image_id], annotations[image_id]
        relative = row['fp_camera']
        assert row['role'] == 'test' and row['fp_sonar'] is None
        assert not row['boxes_sonar'] and not row['labels_sonar']
        assert image['file_name'] == relative and image['recording'] == row['recording']
        assert image['sample'] == row['sample_id']
        assert row['boxes_camera'] == [annotation['bbox']]
        assert row['labels_camera'] == [annotation['category_id'] - 1]
        path = (data / relative).resolve()
        assert path.is_relative_to(data)
        assert sha(path) == hashes[relative] == row['source_image_sha256'], relative
    return coco_path, dataset_path, ids


def evaluate(args):
    freeze = read(args.freeze)
    state = read(args.run / 'train/status.json')
    assert state['status'] == 'completed' and state['completed_epochs'] == freeze['epoch']
    assert state['updates'] == freeze['updates'] and state['identity']['seed'] == freeze['seed']
    assert not state['identity']['test_content_read']
    raw = args.run / 'train/raw_epoch_50.pth'
    config = args.run / 'train/resolved_config.py'
    assert sha(raw) == state['raw_sha256'] == freeze['raw_sha256']
    assert sha(config) == freeze['config_sha256']

    manifest_path = args.run / 'data/manifest.json'
    assert sha(manifest_path) == state['identity']['manifest_sha256'] == freeze['training_manifest_sha256']
    manifest = read(manifest_path)
    development = []
    for role in ('train', 'val'):
        path = manifest_path.with_name(f'camera-{role}-dataset.json')
        assert sha(path) == manifest['files'][path.name]
        development.extend(read(path))
    coco_path, dataset_path, expected_ids = verify_camera_test(args.data, development, freeze)

    sys.path.insert(0, str(args.repo))
    import torch
    from mmengine.config import Config
    from mmengine.runner import Runner
    from mmengine.utils import import_modules_from_strings
    from aodet.cuda_compat import install_nms_cpu_fallback
    from aodet.torch_load_compat import trusted_torch_load
    from camera_baseline_runtime import evaluate_val

    assert torch.cuda.get_device_name(0) == freeze['gpu']
    cfg = Config.fromfile(config, import_custom_modules=False)
    assert cfg.experiment_name == freeze['experiment']
    assert cfg.test_dataloader is cfg.test_evaluator is None
    det = cfg.model.test_cfg
    assert det.score_thr == freeze['score_threshold']
    assert det.nms.iou_threshold == freeze['nms_iou'] and det.max_per_img == freeze['max_dets']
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
        loader = Runner.build_dataloader(spec, seed=freeze['seed'])
        runner = Runner.from_cfg(cfg)
        saved = torch.load(raw, map_location='cpu', weights_only=False)
        identity = saved['workflow_weight_identity']
        assert identity['kind'] == 'raw' and identity['epoch'] == freeze['epoch']
        assert identity['verified_against_live_models'] and identity['parent_sha256'] == state['checkpoint_sha256']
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
    assert metrics['counts']['images'] == metrics['counts']['gt'] == len(expected_ids)
    metrics['pooled'].update(high_iou(coco_path, predictions_path))
    dump(args.output / 'metrics.json', metrics)
    dump(args.output / 'completion.json', {
        'status': 'completed',
        'freeze_sha256': sha(args.freeze),
        'camera_coco_sha256': sha(coco_path),
        'raw_sha256': freeze['raw_sha256'],
        'processed_once': len(seen),
        'images_with_predictions': len({row['image_id'] for row in predictions}),
        'metrics_sha256': sha(args.output / 'metrics.json'),
        'predictions_sha256': sha(predictions_path),
        'torch': str(torch.__version__),
        'cuda': torch.version.cuda,
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('freeze', 'run', 'data', 'repo', 'output'):
        parser.add_argument(f'--{field}', required=True, type=lambda p: Path(p).resolve())
    evaluate(parser.parse_args())
