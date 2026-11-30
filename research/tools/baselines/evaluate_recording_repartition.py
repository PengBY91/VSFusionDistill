"""Re-evaluate completed recording-repartition A/B; Test access is gated on both."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

from prepare_scene_baselines import CLASSES, dump, sha
from recording_repartition_runtime import COUNTS, prepare_test, read, verify_test, verify_trainval

ROOT = Path(__file__).resolve().parents[2]


def evaluate(args):
    sys.path.insert(0, str(args.repo))
    import torch
    from mmengine.config import Config
    from mmengine.runner import Runner
    from mmengine.utils import import_modules_from_strings
    from aodet.torch_load_compat import trusted_torch_load
    from camera_baseline_runtime import evaluate_val
    from aodet.cuda_compat import install_nms_cpu_fallback
    expected_gpu = {'a': 'NVIDIA GeForce RTX 5060 Ti',
                    'b': 'NVIDIA GeForce RTX 5090 D v2',
                    'teacher': 'NVIDIA GeForce RTX 5090 D v2'}[args.group]
    assert torch.cuda.is_available() and torch.cuda.get_device_name(0) == expected_gpu
    run = args.train.resolve()
    status = read(run / 'status.json')
    assert status['status'] == 'completed' and status['test_content_read'] is False
    assert read(args.data / 'dataset-freeze.json')['source_freeze_sha256'] == status['source_freeze_sha256']
    weight = run / 'raw_epoch_50.pth'
    assert sha(weight) == status['raw_sha256']
    cfg = Config.fromfile(str(run / 'resolved_config.py'), import_custom_modules=False)
    assert cfg.experiment_name == status['name']
    cfg.work_dir = str(args.output)
    import_modules_from_strings(**cfg.custom_imports)
    modality = 'camera' if args.group == 'teacher' else 'sonar'
    dataset_path = args.data / f'{modality}-{args.split}-dataset.json'
    spec = cfg.train_dataloader.to_dict()
    spec['sampler']['shuffle'] = False
    spec['dataset']['ann_file'] = str(dataset_path)
    if args.group == 'b':
        assert spec['dataset']['type'] == 'RankKDTrainDataset'
        spec['dataset']['type'] = 'SceneSingleModalDataset'
        spec['dataset'].pop('camera_dataset')
    args.output.mkdir(parents=True, exist_ok=False)
    with trusted_torch_load():
        loader = Runner.build_dataloader(spec, seed=0)
        assert len(loader.dataset) == COUNTS[args.split]
        runner = Runner.from_cfg(cfg)
        saved = torch.load(weight, map_location='cpu', weights_only=False)
        identity = saved['workflow_weight_identity']
        assert identity['kind'] == 'raw' and identity['epoch'] == 50
        assert identity['verified_against_live_models'] and identity['parent_sha256'] == status['checkpoint_sha256']
        runner.model.load_state_dict(saved['state_dict'], strict=True)
        class Adapter:
            def eval(self): runner.model.eval()
            def test_step(self, batch):
                key = 'camera' if modality == 'camera' else 'sonar_uncoupled'
                return {'camera': runner.model.test_step(batch)[key]}
        install_nms_cpu_fallback()
        metrics = evaluate_val(Adapter(), loader, args.data / f'{modality}-{args.split}-coco.json', args.output)
    assert metrics['counts']['images'] == metrics['counts']['gt'] == COUNTS[args.split]
    metrics.update(group=args.group, split=args.split, count=COUNTS[args.split],
                   source_train=str(run), source_raw_sha256=status['raw_sha256'],
                   dataset_sha256=status['dataset_sha256'], source_freeze_sha256=status['source_freeze_sha256'],
                   inference=f'{modality}-only', evaluation='pooled COCOeval plus separate per-class and per-recording',
                   same_scene_development_comparison=args.split == 'test',
                   weights='epoch50 actual raw; live-identity verified before export',
                   generated_at=datetime.now(timezone.utc).isoformat())
    dump(args.output / 'metrics.json', metrics)
    print(json.dumps({k: v for k, v in metrics.items() if k != 'per_recording'}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('group', choices=('a', 'b', 'teacher'))
    p.add_argument('--split', choices=('val', 'test'), required=True)
    p.add_argument('--train', required=True, type=Path)
    p.add_argument('--data', required=True, type=Path)
    p.add_argument('--repo', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    for name in ('train', 'data', 'repo', 'output'):
        setattr(args, name, getattr(args, name).resolve())
    if args.split == 'val':
        verify_trainval(args.data)
    else:
        for group in ('a', 'b'):
            status = read(args.data.parent / f'student-{group}' / 'train' / 'status.json')
            assert status['status'] == 'completed' and status['raw_sha256'] and status['val_pooled'], 'Test is gated on both completed A/B runs.'
        if (args.data / 'sonar-test-dataset.json').exists():
            verify_test(args.data)
        else:
            assert read(args.data / 'dataset-freeze.json')['test_content_read'] is False
            prepare_test(args.data)
    evaluate(args)
