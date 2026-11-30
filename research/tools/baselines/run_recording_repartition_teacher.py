"""Train the new-Train camera-M teacher on the frozen recording/time-block split."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys


from prepare_scene_baselines import CLASSES, dump, sha
from recording_repartition_runtime import COUNTS, M_SHA, verify_trainval, read
from run_cmhd50_camera_m_teacher_lrfix import configure as configure_teacher
import run_scene_baseline as scene

ROOT = Path(__file__).resolve().parents[2]
EPOCHS = 50
BATCH = 8
STEPS = COUNTS['train'] // BATCH
assert COUNTS['train'] % BATCH == 0 and STEPS == 484


def run(args):
    assert sha(args.checkpoint) == M_SHA
    frozen = verify_trainval(args.data)
    sys.path.insert(0, str(args.repo))
    import torch
    from mmengine.runner import Runner
    from mmengine.dataset import pseudo_collate
    from mmengine.hooks import EMAHook
    from mmengine.utils import import_modules_from_strings
    import aodet.datasets, aodet.models, aodet.engine
    import camera_baseline_runtime, scene_baseline_runtime, weak_coverage_teacher_runtime
    import scene_stratified_camera_runtime
    from aodet.torch_load_compat import trusted_torch_load
    assert torch.cuda.is_available() and torch.cuda.get_device_name(0) == 'NVIDIA GeForce RTX 5090 D v2'
    torch.set_num_threads(8)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    args.work_dir = args.output
    args.modality = 'camera'
    import run_cmhd50_camera_m_teacher_lrfix as old
    old.DATA = args.data
    old.COUNTS = COUNTS
    cfg, loader = configure_teacher(args)
    cfg.experiment_name = 'recording_repartition_camera_m'
    if args.square_resize:
        cfg.experiment_name += '_square_resize'
        cfg.known_deviations.geometry = 'SD640x360 directly resized to 640x640 with linear interpolation'
        # The validation hook clones the train loader. Keep the standalone
        # test pipeline consistent for reporting and subsequent inference.
        for pipeline in (cfg.train_dataloader.dataset.pipeline, cfg.train_pipeline, cfg.test_pipeline):
            resize = next(transform for transform in pipeline if transform['type'] == 'AOPairedResize')
            resize['keep_ratio'] = False
        base_loader = loader

        def loader(role, shuffle):
            spec = base_loader(role, shuffle)
            spec['dataset']['pipeline'] = deepcopy(cfg.train_pipeline)
            return spec

    cfg.known_deviations.update(data='frozen recording/time-block Train3872 Val1045 camera-only',
                                development_history='same-scene development comparison; not independent-scene blind test')
    cfg.custom_hooks[-2]['expected_count'] = COUNTS['val']
    lr = next(h for h in cfg.custom_hooks if h['type'] == 'CMHD50LearningRateHook')
    lr.update(type='SceneStratifiedLearningRateHook', total_updates=STEPS * EPOCHS)
    if args.end_epoch < EPOCHS:
        lr['completion_updates'] = STEPS * args.end_epoch
    cfg.custom_imports.imports.append('scene_stratified_camera_runtime')
    cfg.train_cfg.max_epochs = args.end_epoch
    scene.COUNTS = COUNTS
    args.modality = 'camera'
    semantic = cfg.to_dict()
    del semantic['work_dir']
    identity = dict(name=cfg.experiment_name, config=semantic,
                    dataset_sha256=frozen['dataset_sha256'], source_freeze_sha256=frozen['source_freeze_sha256'],
                    initialization_sha256=M_SHA,
                    implementation_sha256={p.name: sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))},
                    source_sha256={p.relative_to(args.repo).as_posix(): sha(p)
                                   for folder in ('aodet', 'configs') for p in sorted((args.repo / folder).rglob('*.py'))})
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()
    status = dict(status='configured', name=cfg.experiment_name, run_sha256=digest,
                  gpu=torch.cuda.get_device_name(0), counts=COUNTS, epochs=args.end_epoch, batch=BATCH, seed=0,
                  steps_per_epoch=STEPS, total_updates=STEPS * args.end_epoch,
                  schedule_updates=STEPS * EPOCHS,
                  initialization_sha256=M_SHA, torch=torch.__version__,
                  dataset_sha256=frozen['dataset_sha256'],
                  source_freeze_sha256=frozen['source_freeze_sha256'], test_content_read=False,
                  square_resize=args.square_resize,
                  checkpoint_selection=f'epoch{args.end_epoch} actual raw; no AP-based selection')
    status_path = args.output / 'status.json'
    args.output.mkdir(parents=True)
    cfg.dump(str(args.output / 'resolved_config.py'))
    dump(status_path, status)
    try:
        with trusted_torch_load():
            runner = Runner.from_cfg(cfg)
            dl = runner.train_dataloader
            assert len(dl.dataset) == COUNTS['train'] and len(dl) == STEPS
            batches = list(dl.batch_sampler)
            assert [len(x) for x in batches] == [BATCH] * STEPS
            assert sorted(i for x in batches for i in x) == list(range(COUNTS['train']))
            if args.stage == 'preflight':
                camera_scale = (1., 640 / 360) if args.square_resize else (1., 1.)
                checks = scene.preflight(runner, loader, args, args.checkpoint, args.output, camera_scale)
                checks['camera_scale_xy'] = camera_scale
                for key, indices in (('first_batch8', batches[0]), ('tail_batch8', batches[-1])):
                    batch = pseudo_collate([dl.dataset[i] for i in indices])
                    runner.model.train()
                    packed = runner.model.data_preprocessor(batch, training=True)
                    assert packed['inputs']['sonar'] is None
                    assert tuple(packed['inputs']['camera'].shape) == (8, 3, 640, 640)
                    loss, _ = runner.model.parse_losses(runner.model(**packed, mode='loss'))
                    assert torch.isfinite(loss)
                    loss.backward()
                    gradients = [p.grad for p in runner.model.parameters() if p.grad is not None]
                    assert gradients and all(torch.isfinite(g).all() for g in gradients)
                    runner.model.zero_grad(set_to_none=True)
                    checks[key] = dict(indices=indices, loss=float(loss.detach()), finite_gradients=True)
                saved = torch.load(args.output / 'preflight_identity.pth', map_location='cpu', weights_only=False)
                ema = next(h for h in runner.hooks if isinstance(h, EMAHook)).ema_model
                raw_state = scene_baseline_runtime.identified_state(saved, 'raw')
                ema_state = scene_baseline_runtime.identified_state(saved, 'ema')
                runner.model.load_state_dict(raw_state, strict=True)
                ema.module.load_state_dict(ema_state, strict=True)
                checks['raw_ema_weights_strict_restore'] = True
                runner.optim_wrapper = runner.build_optim_wrapper(cfg.optim_wrapper)
                import scene_stratified_camera_runtime
                from types import SimpleNamespace
                hook = scene_stratified_camera_runtime.SceneStratifiedLearningRateHook(STEPS * EPOCHS)
                for step, want in ((0, .00125), (STEPS * EPOCHS - 1, .0000625)):
                    hook.before_train_iter(SimpleNamespace(iter=step, optim_wrapper=runner.optim_wrapper), 0)
                    assert all(abs(g['lr'] - want) < 1e-14 for g in runner.optim_wrapper.optimizer.param_groups)
                checks['learning_rate_endpoints'] = [.00125, .0000625]
                checks['peak_cuda_mib'] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
                status.update(status='preflight_passed', checks=checks)
            else:
                ready = read(args.output.parent / 'preflight/status.json')
                assert ready['status'] == 'preflight_passed' and ready['run_sha256'] == digest
                status.update(status='training', training_started_at=datetime.now(timezone.utc).isoformat())
                dump(status_path, status)
                runner.train()
                epoch = args.end_epoch
                final = args.output / f'epoch_{epoch}.pth'
                saved = torch.load(final, map_location='cpu', weights_only=False)
                assert saved['meta']['epoch'] == epoch and saved['meta']['iter'] == STEPS * epoch
                checksum = sha(final)
                for kind in ('raw', 'ema'):
                    torch.save(dict(state_dict=scene_baseline_runtime.identified_state(saved, kind),
                                    workflow_weight_identity=dict(kind=kind, epoch=epoch,
                                    parent_sha256=checksum, verified_against_live_models=True)),
                               args.output / f'{kind}_epoch_{epoch}.pth')
                val = read(args.output / f'monitor_val_actual_raw_epoch{epoch:03d}/metrics.json')
                assert val['counts']['images'] == val['counts']['gt'] == COUNTS['val']
                status.update(status='completed', checkpoint_sha256=checksum,
                              raw_sha256=sha(args.output / f'raw_epoch_{epoch}.pth'),
                              val_pooled=val['pooled'], completed_at=datetime.now(timezone.utc).isoformat())
    except BaseException as exc:
        status.update(status='failed', error=repr(exc))
        raise
    finally:
        dump(status_path, status)
    print(json.dumps(status, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('preflight', 'train'))
    p.add_argument('--data', required=True, type=Path)
    p.add_argument('--repo', required=True, type=Path)
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--square-resize', action='store_true', help='Resize 640×360 directly to 640×640')
    p.add_argument('--end-epoch', type=int, choices=(10, 20, 30, 40, 50), default=EPOCHS,
                   help='Last measured epoch, keeping the 50-epoch learning-rate schedule')
    args = p.parse_args()
    for name in ('data', 'repo', 'checkpoint', 'output'):
        setattr(args, name, getattr(args, name).resolve())
    run(args)
