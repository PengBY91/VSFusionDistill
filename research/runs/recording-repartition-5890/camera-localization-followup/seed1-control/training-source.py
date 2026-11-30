"""Run one matched localization pilot from the frozen actual-raw teacher."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys


RAW_SHA = '51cffed4fd85670567ed5dd2fbd9ad4c8aa15ce72488b24b6f28216b1d986462'
DATA_SHA = '11c51198662901ea62af9b35cb1284c2b860d57e84f9d83414ed5f6c4ff9e4a9'
STEPS = 484


def run(args):
    sys.path[:0] = [str(args.repo), str(args.tools)]
    import torch
    from mmengine.config import Config
    from mmengine.hooks import Hook
    from mmengine.registry import TRANSFORMS
    from mmengine.runner import Runner
    from mmengine.utils import import_modules_from_strings
    from mmcv.transforms import BaseTransform
    from torch.utils.data import get_worker_info
    import numpy as np
    from aodet.torch_load_compat import trusted_torch_load
    from prepare_scene_baselines import dump, sha
    from recording_repartition_runtime import verify_trainval
    from scene_baseline_runtime import equal_state, identified_state
    from run_cmhd50_camera_light_affine import SETTINGS

    assert torch.cuda.is_available() and torch.cuda.get_device_name() == 'NVIDIA GeForce RTX 5090 D v2'
    torch.set_num_threads(8)
    assert verify_trainval(args.data, require_test=False)['dataset_sha256'] == DATA_SHA
    raw = args.parent / 'raw_epoch_50.pth'
    assert sha(raw) == RAW_SHA
    parent = json.loads((args.parent / 'status.json').read_bytes())
    assert parent['status'] == 'completed' and parent['raw_sha256'] == RAW_SHA

    cfg = Config.fromfile(str(args.parent / 'resolved_config.py'), import_custom_modules=False)
    assert cfg.experiment_name == 'recording_repartition_camera_m' and cfg.test_dataloader is None
    assert Path(cfg.train_dataloader.dataset.ann_file) == args.data / 'camera-train-dataset.json'
    cfg.work_dir = str(args.output)
    cfg.experiment_name = f'recording_camera_localization_{args.variant}'
    cfg.load_from, cfg.resume = str(raw), False
    cfg.train_cfg.max_epochs = cfg.max_epochs = args.epochs
    cfg.randomness.seed = args.seed
    cfg.optim_wrapper.optimizer.lr = .000125
    cfg.custom_hooks = [h for h in cfg.custom_hooks if h['type'] != 'SceneStratifiedLearningRateHook']
    next(h for h in cfg.custom_hooks if h['type'] == 'WeakCoverageTeacherValHook').update(
        interval=1, use_test_pipeline=True)
    cfg.default_hooks.checkpoint.interval = 2
    if args.variant == 'affine':
        settings = dict(SETTINGS, seed=args.seed)
        cfg.train_dataloader.dataset.pipeline.insert(1, dict(type='CMHD50CameraLightAffine', **settings))
        cfg.train_pipeline = deepcopy(cfg.train_dataloader.dataset.pipeline)
        cfg.custom_imports.imports.append('run_cmhd50_camera_light_affine')
    if args.variant == 'horizontal':
        @TRANSFORMS.register_module()
        class WorkflowHorizontalCameraFlip(BaseTransform):
            def __init__(self, probability, seed):
                self.probability = probability
                self.seed = seed
                self.generators = {}
                self.last_outcome = None

            def transform(self, results):
                worker = get_worker_info()
                stream = 0 if worker is None else worker.id + 1
                if stream not in self.generators:
                    self.generators[stream] = np.random.default_rng([self.seed, stream])
                self.last_outcome = 'skipped'
                if self.generators[stream].random() < self.probability:
                    image = results['img_camera']
                    width = image.shape[1]
                    results['img_camera'] = image[:, ::-1, :].copy()
                    results['boxes_camera'] = [[width - x - w, y, w, h] for x, y, w, h in results['boxes_camera']]
                    self.last_outcome = 'applied'
                return results

        cfg.train_dataloader.dataset.pipeline.insert(1, dict(type='WorkflowHorizontalCameraFlip', probability=.5, seed=args.seed))
        cfg.train_pipeline = deepcopy(cfg.train_dataloader.dataset.pipeline)
    import_modules_from_strings(**cfg.custom_imports)

    args.output.mkdir(parents=True, exist_ok=False)
    cfg.dump(str(args.output / 'resolved_config.py'))
    status_file = args.output / 'status.json'
    status = dict(status='configured', variant=args.variant, initial_raw_sha256=RAW_SHA,
                  dataset_sha256=DATA_SHA, val_gt_sha256=sha(args.data / 'camera-val-coco.json'),
                  epochs=args.epochs, steps=STEPS * args.epochs, lr=.000125, seed=args.seed, test_content_read=False,
                  config_sha256=sha(args.output / 'resolved_config.py'), source_sha256=sha(Path(__file__)))
    dump(status_file, status)

    class CheckPilot(Hook):
        def before_train(self, runner):
            assert runner.iter == 0 and not runner.optim_wrapper.optimizer.state
            assert equal_state(runner.model.state_dict(), start['state_dict'])
            assert runner.model.camera_head.use_l1 == (args.variant == 'l1')
            loader = runner.train_dataloader
            assert len(loader.dataset) == 3872 and len(loader) == STEPS and loader.batch_size == 8
            orders = []
            for epoch in range(args.epochs):
                loader.sampler.set_epoch(epoch)
                indices = list(loader.sampler)
                assert sorted(indices) == list(range(3872))
                orders.append(hashlib.sha256(json.dumps(indices).encode()).hexdigest())
            loader.sampler.set_epoch(0)
            augmentation = next((t for t in loader.dataset.pipeline.transforms if type(t).__name__ in
                                 ('CMHD50CameraLightAffine', 'WorkflowHorizontalCameraFlip')), None)
            assert (augmentation is not None) == (args.variant in ('affine', 'horizontal'))
            if augmentation is not None:
                counts = {}
                for i in range(32):
                    packed = loader.dataset[i]
                    outcome = augmentation.last_outcome
                    counts[outcome] = counts.get(outcome, 0) + 1
                    if args.variant == 'horizontal' and outcome == 'applied':
                        original = loader.dataset.get_data_info(i)
                        x, y, w, h = original['boxes_camera'][0]
                        gt = packed['data_samples_camera'].gt_instances
                        assert torch.allclose(gt.bboxes, gt.bboxes.new_tensor([[640 - x - w, y, 640 - x, y + h]]))
                        assert gt.labels.tolist() == original['labels_camera']
                assert counts.get('applied', 0) > 0
                augmentation.generators.clear()
                status['augmentation_preflight'] = counts
            status.update(status='training', strict_start_weights=True, sampler_sha256=orders)
            dump(status_file, status)

        def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
            if runner.iter == 0:
                l1 = next((float(v) for key, v in outputs.items() if key.endswith('loss_l1')), None)
                if args.variant == 'l1':
                    assert l1 is not None and l1 > 0.
                else:
                    assert l1 is None
                status['first_batch_camera_loss_l1'] = l1
                dump(status_file, status)

    try:
        with trusted_torch_load():
            start = torch.load(raw, map_location='cpu', weights_only=False)
            identity = start['workflow_weight_identity']
            assert identity['kind'] == 'raw' and identity['epoch'] == 50
            assert identity['parent_sha256'] == parent['checkpoint_sha256']
            runner = Runner.from_cfg(cfg)
            runner.model.camera_head.use_l1 = args.variant == 'l1'
            runner.register_hook(CheckPilot(), priority='VERY_HIGH')
            runner.train()
            saved_path = args.output / f'epoch_{args.epochs}.pth'
            saved = torch.load(saved_path, map_location='cpu', weights_only=False)
            assert saved['meta']['iter'] == STEPS * args.epochs and saved['meta']['epoch'] == args.epochs
            raw_state = identified_state(saved, 'raw')
            assert equal_state(runner.model.state_dict(), raw_state)
            status['checkpoint_sha256'] = sha(saved_path)
            final = args.output / 'raw.pth'
            torch.save(dict(state_dict=raw_state, workflow_weight_identity=dict(
                kind='raw', verified_against_live_models=True, epoch=args.epochs,
                parent_sha256=status['checkpoint_sha256'])), final)
            status.update(status='completed', raw_sha256=sha(final))
    except BaseException as exc:
        status.update(status='failed', error=repr(exc))
        raise
    finally:
        dump(status_file, status)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('variant', choices=('control', 'l1', 'affine', 'horizontal'))
    p.add_argument('--seed', type=int, choices=(0, 1), default=0)
    p.add_argument('--epochs', type=int, choices=(2, 4), default=2)
    for key in ('data', 'repo', 'tools', 'parent', 'output'):
        p.add_argument(f'--{key}', type=lambda path: Path(path).resolve(), required=True)
    run(p.parse_args())
