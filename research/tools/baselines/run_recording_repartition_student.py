"""Run matched A (no KD) or B (clear camera Top-1 KD) on the new frozen split."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys


from prepare_scene_baselines import CLASSES, dump, sha
from recording_repartition_runtime import COUNTS, read, verify_trainval
from run_compact_sonar_s_student import CKPT_SHA
import run_compact_sonar_s_student as sonar
import run_cmhd50_camera_m_teacher_lrfix as teacher_config
import run_scene_baseline as scene
import run_sonar_s_baseline_4787 as old_a
import run_rank_kd_4787 as old_b

ROOT = Path(__file__).resolve().parents[2]
EPOCHS = 50
BATCH = 8
STEPS = COUNTS['train'] // BATCH
assert COUNTS['train'] % BATCH == 0 and STEPS == 484


def configure_a(args):
    sonar.DATA, sonar.COUNTS = args.data, COUNTS
    scene.COUNTS = COUNTS
    args.work_dir = args.output
    args.modality = 'sonar'
    cfg, loader = sonar.configure(args)
    cfg.experiment_name = 'recording_repartition_a'
    cfg.known_deviations.update(data='sonar frozen recording/time-block Train3872 Val1045',
                                primary_weights='epoch50 actual raw',
                                development_history='same-scene development comparison; not independent-scene blind test')
    cfg.max_epochs = cfg.train_cfg.max_epochs = EPOCHS
    cfg.warmup_epochs = cfg.num_last_epochs = 0
    cfg.param_scheduler = []
    cfg.custom_hooks[-1]['expected_count'] = COUNTS['val']
    cfg.custom_hooks.append(dict(type='SceneStratifiedLearningRateHook', total_updates=STEPS * EPOCHS))
    cfg.custom_imports.imports.append('scene_stratified_camera_runtime')
    return cfg, loader


def configure_b(args, cfg, teacher_cfg):
    cfg = deepcopy(cfg)
    cfg.experiment_name = 'recording_repartition_b'
    val_spec = deepcopy(cfg.train_dataloader.to_dict())
    val_spec['dataset']['ann_file'] = str(args.data / 'sonar-val-dataset.json')
    val_spec['sampler']['shuffle'] = False
    camera_spec = deepcopy(teacher_cfg.train_dataloader.dataset.to_dict())
    del camera_spec['type']
    camera_spec['ann_file'] = str(args.data / 'camera-train-dataset.json')
    cfg.train_dataloader.dataset.update(type='RankKDTrainDataset', camera_dataset=camera_spec)
    monitor = next(h for h in cfg.custom_hooks if h['type'] == 'WeakCoverageSonarValHook')
    monitor.clear()
    monitor.update(type='RankKDSonarValHook', data_root=str(args.data), val_spec=val_spec,
                   expected_count=COUNTS['val'], interval=10)
    cfg.custom_imports.imports.append('rank_kd_runtime')
    cfg.known_deviations.update(distillation='new-Train clear camera-M global Top-1, T=2, weights=0.5/0.5')
    cfg.rank_kd = dict(teacher_checkpoint=str(args.teacher), teacher_config=str(args.teacher_config),
                       teacher_dataset=camera_spec, sample_seed=0)
    return cfg, val_spec


def run(args):
    assert args.group in ('a', 'b')
    assert sha(args.checkpoint) == CKPT_SHA
    frozen = verify_trainval(args.data)
    sys.path.insert(0, str(args.repo))
    import torch
    from mmengine.config import Config
    from mmengine.runner import Runner
    from mmengine.dataset import pseudo_collate
    from mmengine.utils import import_modules_from_strings
    from mmengine.registry import MODELS
    import aodet.datasets, aodet.models, aodet.engine
    from aodet.torch_load_compat import trusted_torch_load
    from scene_baseline_runtime import identified_state, equal_state
    expected_gpu = {'a': 'NVIDIA GeForce RTX 5060 Ti', 'b': 'NVIDIA GeForce RTX 5090 D v2'}[args.group]
    assert torch.cuda.is_available() and torch.cuda.get_device_name(0) == expected_gpu
    torch.set_num_threads(8)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    cfg, loader = configure_a(args)
    assert [h for h in cfg.custom_hooks if h['type'] == 'SceneStratifiedLearningRateHook'] == [dict(type='SceneStratifiedLearningRateHook', total_updates=STEPS * EPOCHS)]
    teacher_cfg = None
    if args.group == 'b':
        teacher_status = read(args.teacher.parent / 'status.json')
        assert teacher_status['status'] == 'completed'
        assert sha(args.teacher) == teacher_status['raw_sha256']
        assert teacher_status['source_freeze_sha256'] == frozen['source_freeze_sha256']
        teacher_cfg = Config.fromfile(str(args.teacher_config), import_custom_modules=False)
        cfg, val_spec = configure_b(args, cfg, teacher_cfg)
    if teacher_cfg is not None:
        assert cfg.model.test_cfg == teacher_cfg.model.test_cfg
        assert cfg.model.data_preprocessor == teacher_cfg.model.data_preprocessor
    semantic = cfg.to_dict()
    del semantic['work_dir']
    identity = dict(name=cfg.experiment_name, config=semantic,
                    dataset_sha256=frozen['dataset_sha256'], source_freeze_sha256=frozen['source_freeze_sha256'],
                    initialization_sha256=CKPT_SHA, torch=torch.__version__,
                    teacher_sha256=sha(args.teacher) if args.teacher else None,
                    teacher_config_sha256=sha(args.teacher_config) if args.teacher_config else None,
                    implementation_sha256={p.name: sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))},
                    source_sha256={p.relative_to(args.repo).as_posix(): sha(p)
                                   for folder in ('aodet', 'configs') for p in sorted((args.repo / folder).rglob('*.py'))})
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()
    status = dict(status='configured', name=cfg.experiment_name, run_sha256=digest,
                  gpu=torch.cuda.get_device_name(0), counts=COUNTS, epochs=EPOCHS, batch=BATCH, seed=0,
                  steps_per_epoch=STEPS, total_updates=STEPS * EPOCHS, distillation=args.group == 'b',
                  augmentation=False, initialization_sha256=CKPT_SHA,
                  teacher_sha256=identity['teacher_sha256'], dataset_sha256=frozen['dataset_sha256'],
                  source_freeze_sha256=frozen['source_freeze_sha256'], test_content_read=False,
                  checkpoint_selection='epoch50 actual raw; no AP-based selection')
    args.output.mkdir(parents=True)
    cfg.dump(str(args.output / 'resolved_config.py'))
    dump(args.output / 'inputs.json', identity)
    status_path = args.output / 'status.json'
    dump(status_path, status)
    try:
        import_modules_from_strings(**cfg.custom_imports)
        with trusted_torch_load():
            runner = Runner.from_cfg(cfg)
            dl = runner.train_dataloader
            assert len(dl.dataset) == COUNTS['train'] and len(dl) == STEPS
            batches = list(dl.batch_sampler)
            assert [len(x) for x in batches] == [BATCH] * STEPS
            assert sorted(i for x in batches for i in x) == list(range(COUNTS['train']))
            kd = None
            if args.group == 'b':
                from rank_kd_runtime import RankKDHook
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    teacher = MODELS.build(teacher_cfg.model)
                    saved = torch.load(args.teacher, map_location='cpu', weights_only=True)
                    identity_meta = saved['workflow_weight_identity']
                    assert identity_meta['kind'] == 'raw' and identity_meta['epoch'] == 50
                    assert identity_meta['verified_against_live_models']
                    assert identity_meta['parent_sha256'] == teacher_status['checkpoint_sha256']
                    teacher.load_state_dict(saved['state_dict'], strict=True)
                    teacher.cuda().requires_grad_(False).eval()
                    del saved
                kd = RankKDHook(teacher, random.Random(0).sample(range(COUNTS['train']), 32), 0)
            if args.stage == 'preflight':
                if args.group == 'a':
                    checks = scene.preflight(runner, loader, args, args.checkpoint, args.output)
                    batch = pseudo_collate([dl.dataset[i] for i in batches[-1]])
                    runner.model.train()
                    packed = runner.model.data_preprocessor(batch, training=True)
                    assert packed['inputs']['camera'] is None
                    assert tuple(packed['inputs']['sonar'].shape) == (8, 3, 640, 640)
                    loss, _ = runner.model.parse_losses(runner.model(**packed, mode='loss'))
                    assert torch.isfinite(loss)
                    loss.backward()
                    gradients = [p.grad for p in runner.model.parameters() if p.grad is not None]
                    assert gradients and all(torch.isfinite(g).all() for g in gradients)
                    checks['tail_loss'] = float(loss.detach())
                else:
                    old_b.COUNTS, old_b.STEPS = COUNTS, STEPS
                    checks = old_b.preflight(runner, kd, val_spec, args.checkpoint, args.output)
                    checks['expected_val_count'] = COUNTS['val']
                import scene_stratified_camera_runtime
                from types import SimpleNamespace
                runner.optim_wrapper = runner.build_optim_wrapper(cfg.optim_wrapper)
                hook = scene_stratified_camera_runtime.SceneStratifiedLearningRateHook(STEPS * EPOCHS)
                for step, want in ((0, .00125), (STEPS * EPOCHS - 1, .0000625)):
                    hook.before_train_iter(SimpleNamespace(iter=step, optim_wrapper=runner.optim_wrapper), 0)
                    assert all(abs(g['lr'] - want) < 1e-14 for g in runner.optim_wrapper.optimizer.param_groups)
                checks['learning_rate_endpoints'] = [.00125, .0000625]
                status.update(status='preflight_passed', checks=checks)
            else:
                ready = read(args.output.parent / 'preflight/status.json')
                assert ready['status'] == 'preflight_passed' and ready['run_sha256'] == digest
                if kd is not None:
                    runner.register_hook(kd)
                status.update(status='training', training_started_at=datetime.now(timezone.utc).isoformat())
                dump(status_path, status)
                runner.train()
                final = args.output / 'epoch_50.pth'
                saved = torch.load(final, map_location='cpu', weights_only=False)
                assert saved['meta']['epoch'] == EPOCHS and saved['meta']['iter'] == STEPS * EPOCHS
                checksum = sha(final)
                for kind in ('raw', 'ema'):
                    torch.save(dict(state_dict=identified_state(saved, kind),
                                    workflow_weight_identity=dict(kind=kind, epoch=EPOCHS,
                                    parent_sha256=checksum, verified_against_live_models=True)),
                               args.output / f'{kind}_epoch_50.pth')
                val = read(args.output / 'monitor_val_actual_raw_epoch050/metrics.json')
                assert val['counts']['images'] == val['counts']['gt'] == COUNTS['val']
                status.update(status='completed', checkpoint_sha256=checksum,
                              raw_sha256=sha(args.output / 'raw_epoch_50.pth'),
                              val_pooled=val['pooled'], completed_at=datetime.now(timezone.utc).isoformat())
    except BaseException as exc:
        status.update(status='failed', error=repr(exc))
        raise
    finally:
        dump(status_path, status)
    print(json.dumps(status, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('group', choices=('a', 'b'))
    p.add_argument('stage', choices=('preflight', 'train'))
    p.add_argument('--data', required=True, type=Path)
    p.add_argument('--repo', required=True, type=Path)
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--teacher', type=Path)
    p.add_argument('--teacher-config', type=Path)
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    for name in ('data', 'repo', 'checkpoint', 'teacher', 'teacher_config', 'output'):
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).resolve())
    assert (args.group == 'b') == (args.teacher is not None and args.teacher_config is not None)
    run(args)
