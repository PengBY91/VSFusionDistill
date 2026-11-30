"""Evaluate the first camera-only teacher on the matched candidate's Val600."""

from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
import sys

from prepare_scene_baselines import dump, sha
from recording_repartition_runtime import read
from run_camera_first_distribution import COUNTS, high_iou, verify


def evaluate(args):
    args.data = args.root / 'data'
    manifest = read(args.data / 'manifest.json')
    prior = args.prior / 'data'
    assert manifest['protocol'] == 'maximum_pose_support_recording_holdout'
    assert not manifest['test_content_read']
    verify(args.data, args.source, manifest, stage=False)

    train = read(prior / 'camera-train-dataset.json')
    val = read(args.data / 'camera-val-dataset.json')
    for key in ('sample_id', 'recording', 'source_image_sha256'):
        assert not {row[key] for row in train} & {row[key] for row in val}
    run = args.prior / 'train'
    state = read(run / 'status.json')
    weights = run / 'raw_epoch_50.pth'
    assert state['status'] == 'completed' and state['updates'] == 11250
    assert sha(weights) == state['raw_sha256']
    assert sha(prior / 'manifest.json') == state['identity']['manifest_sha256']
    assert sha(prior / 'camera-train-dataset.json') == read(prior / 'manifest.json')['files']['camera-train-dataset.json']

    sys.path.insert(0, str(args.repo))
    import torch
    from aodet.torch_load_compat import trusted_torch_load
    from mmengine.config import Config
    from mmengine.runner import Runner
    from mmengine.utils import import_modules_from_strings
    from weak_coverage_teacher_runtime import WeakCoverageTeacherValHook

    output = args.root / 'common-val-parent'
    output.mkdir(exist_ok=False)
    cfg = Config.fromfile(run / 'resolved_config.py')
    assert cfg.test_dataloader is cfg.test_evaluator is None
    cfg.work_dir = str(output)
    import_modules_from_strings(**cfg.custom_imports)
    with trusted_torch_load():
        runner = Runner.from_cfg(cfg)
        exported = torch.load(weights, map_location='cpu', weights_only=False)
        identity = exported['workflow_weight_identity']
        assert identity['kind'] == 'raw' and identity['epoch'] == 50
        assert identity['parent_sha256'] == state['checkpoint_sha256']
        assert identity['verified_against_live_models']
        runner.model.load_state_dict(exported['state_dict'], strict=True)
        hook = WeakCoverageTeacherValHook(args.data, expected_count=COUNTS['val'],
                                          interval=1, use_test_pipeline=True)
        hook.after_train_epoch(SimpleNamespace(cfg=runner.cfg, epoch=49, model=runner.model,
                                               work_dir=runner.work_dir))
    result = output / 'monitor_val_actual_raw_epoch050'
    metrics = read(result / 'metrics.json')
    assert metrics['counts']['images'] == metrics['counts']['gt'] == 600
    dump(result / 'high-iou.json', high_iou(args.data / 'camera-val-coco.json',
                                           result / 'predictions.json'))
    dump(output / 'identity.json', dict(parent_raw_sha256=sha(weights),
         manifest_sha256=sha(args.data / 'manifest.json'), test_content_read=False))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for field in ('root', 'prior', 'source', 'repo'):
        parser.add_argument(f'--{field}', required=True, type=lambda p: Path(p).resolve())
    evaluate(parser.parse_args())
