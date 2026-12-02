"""Run matched A/B on the original full, half, or 1,800-pair Train lists."""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import sys

from run_recording_repartition_student import (
    BATCH, CKPT_SHA, COUNTS, STEPS, configure_a, configure_b, sha, verify_trainval,
)

EPOCHS = 10
MILESTONES = (1, 3, 5, 10)


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def train(args):
    sys.path.insert(0, str(args.repo))
    import torch
    from mmengine.config import Config
    from mmengine.hooks import EMAHook, Hook
    from mmengine.registry import MODELS
    from mmengine.runner import Runner
    from mmengine.utils import import_modules_from_strings
    import aodet.datasets, aodet.models, aodet.engine
    from aodet.torch_load_compat import trusted_torch_load
    from rank_kd_runtime import RankKDHook, RankKDSonarValHook
    from scene_baseline_runtime import equal_state, identified_state
    from scene_stratified_camera_runtime import SceneStratifiedLearningRateHook

    paper_scale = args.paper_scale
    short_a = args.paper_scale_short
    frozen = verify_trainval(args.data, require_test=False if paper_scale else None)
    assert torch.cuda.is_available() and torch.cuda.get_device_name(0) == 'NVIDIA GeForce RTX 5090 D v2'
    assert sha(args.checkpoint) == CKPT_SHA
    assert args.group in ('a', 'b')
    torch.set_num_threads(8)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    resuming = args.resume_from is not None
    half = args.half
    diagnostics = not (resuming or half or paper_scale)
    if diagnostics:
        from gradient_diagnose import capture
    epochs = 50 if resuming else EPOCHS
    milestones = (20, 30, 40, 50) if resuming else MILESTONES
    train_count = COUNTS['train']
    steps = STEPS
    if half:
        train_count //= 2
        steps //= 2
        epochs = 100
        milestones = (20, 40, 60, 80, 100)
    if paper_scale:
        train_count = 1800
        steps = train_count // BATCH
        epochs = 20 if short_a else 50
        milestones = (10, 20) if short_a else (10, 20, 50)
    cfg, _ = configure_a(args)
    val_spec = deepcopy(cfg.train_dataloader.to_dict())
    val_spec['dataset']['ann_file'] = str(args.data / 'sonar-val-dataset.json')
    val_spec['sampler']['shuffle'] = False
    teacher_cfg = None
    if args.group == 'b':
        status = read(args.teacher.parent / 'status.json')
        assert status['status'] == 'completed' and sha(args.teacher) == status['raw_sha256']
        assert status['source_freeze_sha256'] == frozen['source_freeze_sha256']
        teacher_cfg = Config.fromfile(str(args.teacher_config), import_custom_modules=False)
        cfg, val_spec = configure_b(args, cfg, teacher_cfg)
        assert cfg.model.data_preprocessor == teacher_cfg.model.data_preprocessor
    for loader_spec in (cfg.train_dataloader, val_spec):
        loader_spec['num_workers'] = 0
        loader_spec['persistent_workers'] = False
    cfg.experiment_name = f'recording_repartition_early_{args.group}'
    cfg.known_deviations['primary_weights'] = 'actual raw at fixed early diagnostic epochs'
    cfg.max_epochs = cfg.train_cfg.max_epochs = epochs
    cfg.default_hooks.checkpoint.update(interval=10, max_keep_ckpts=-1 if resuming else 1)
    excluded = {'WeakCoverageSonarValHook', 'RankKDSonarValHook', 'SceneStratifiedLearningRateHook'}
    cfg.custom_hooks = [h for h in cfg.custom_hooks if h['type'] not in excluded]
    assert cfg.test_dataloader is cfg.test_evaluator is cfg.test_cfg is None
    selected = read(args.manifest)
    assert selected['source_freeze_sha256'] == frozen['source_freeze_sha256']
    assert all(sha(args.data / name) == digest for name, digest in selected['files'].items())
    if short_a:
        reference = read(args.reference_a / 'status.json')
        contract_file = args.reference_a / 'training-contract.json'
        reference_contract = read(contract_file)
        assert reference['status'] == 'completed' and reference['updates'] == 11250
        assert reference['group'] == 'a' and reference['name'] == 'recording_paper_scale_quality-coverage_a'
        assert reference['gpu'] == torch.cuda.get_device_name(0) and reference['torch'] == torch.__version__
        assert reference['cuda'] == torch.version.cuda and reference['seed'] == 0
        assert reference['counts'] == {'train': train_count, 'val': COUNTS['val']}
        assert reference['steps_per_epoch'] == steps and reference['dataloader_workers'] == 0
        assert reference['dataset_sha256'] == frozen['dataset_sha256']
        assert reference['source_freeze_sha256'] == frozen['source_freeze_sha256']
        assert reference['manifest_sha256'] == selected['reference_student_manifest_sha256']
        assert reference.get('teacher_sha256') is None and reference['test_content_read'] is False
        assert sha(contract_file) == selected['reference_training_contract_sha256']
        assert sha(args.protocol) == selected['plan_sha256']
    if half or paper_scale:
        sample_ids = selected['sample_ids']
        assert len(sample_ids) == len(set(sample_ids)) == train_count
        if paper_scale:
            assert selected['candidate'] == paper_scale
        sonar_rows = read(args.data / 'sonar-train-dataset.json')
        sample_set = set(sample_ids)
        indices = [i for i, row in enumerate(sonar_rows) if row['sample_id'] in sample_set]
        assert [sonar_rows[i]['sample_id'] for i in indices] == sample_ids
        if paper_scale:
            assert Counter(sonar_rows[i]['labels_sonar'][0] for i in indices) == {0: 600, 1: 600, 2: 600}
        cfg.train_dataloader.dataset.indices = indices
        if teacher_cfg is not None:
            assert sha(args.teacher) == selected['teacher_sha256']
            camera_rows = read(args.data / 'camera-train-dataset.json')
            camera_indices = [i for i, row in enumerate(camera_rows) if row['sample_id'] in sample_set]
            assert {camera_rows[i]['sample_id'] for i in camera_indices} == sample_set
            cfg.train_dataloader.dataset.camera_dataset.indices = camera_indices
        if half:
            cfg.experiment_name = f'recording_repartition_half_{args.group}'
            cfg.known_deviations.update(data='Train1936, time-uniform within all 34 recordings',
                                        primary_weights='actual raw at fixed update 24200')
            cfg.default_hooks.checkpoint.update(interval=20, max_keep_ckpts=-1)
        else:
            cfg.experiment_name = f'recording_paper_scale_{paper_scale}_{args.group}'
            cfg.known_deviations.update(data=f'Train1800 {paper_scale}, frozen Val1045',
                                        primary_weights=f'actual raw at fixed update {steps * epochs}')
            cfg.default_hooks.checkpoint.update(interval=10, max_keep_ckpts=1)
    if resuming:
        prefix = args.resume_from.parent
        previous = read(prefix / 'status.json')
        assert previous['status'] == 'completed' and previous['group'] == args.group
        assert previous['completed_epochs'] == EPOCHS and previous['updates'] == STEPS * EPOCHS
        assert previous['dataset_sha256'] == frozen['dataset_sha256']
        assert previous['source_freeze_sha256'] == frozen['source_freeze_sha256']
        assert previous['manifest_sha256'] == sha(args.manifest)
        assert previous.get('teacher_sha256') == (sha(args.teacher) if args.teacher else None)
        assert previous['torch'] == torch.__version__ and previous['cuda'] == torch.version.cuda
        assert sha(args.resume_from) == previous['checkpoint_sha256']
        cfg.experiment_name = f'recording_repartition_resume_{args.group}'
        cfg.known_deviations['primary_weights'] = 'actual raw at fixed epochs 20, 30, 40, 50'
        cfg.load_from = str(args.resume_from)
        cfg.resume = True
    args.output.mkdir(parents=True, exist_ok=False)
    cfg.dump(str(args.output / 'resolved_config.py'))
    status_path = args.output / 'status.json'
    progress = dict(status='preparing', group=args.group, gpu=torch.cuda.get_device_name(0),
                    torch=torch.__version__, cuda=torch.version.cuda, seed=0, epochs=epochs,
                    name=cfg.experiment_name, counts=dict(train=train_count,val=COUNTS['val']),
                    steps_per_epoch=steps, total_updates=steps * epochs,
                    dataloader_workers=0,
                    dataset_sha256=frozen['dataset_sha256'], source_freeze_sha256=frozen['source_freeze_sha256'],
                    manifest_sha256=sha(args.manifest), test_content_read=False)
    if short_a:
        progress.update(schedule_updates=steps * 50, plan_sha256=selected['plan_sha256'],
                        reference_training_contract_sha256=selected['reference_training_contract_sha256'])
    write(status_path, progress)

    class PrefixSchedule(SceneStratifiedLearningRateHook):
        def after_train(self, runner):
            assert runner.iter == steps * epochs
            lr = self.value(runner.iter - 1)
            assert all(abs(g['lr'] - lr) < 1e-14 for g in runner.optim_wrapper.optimizer.param_groups)

    class EarlyKD(RankKDHook):
        def diagnose(self, runner, epoch):
            if not diagnostics and epoch == 0:
                return
            super().diagnose(runner, epoch)

        def after_train_epoch(self, runner):
            epoch = runner.epoch + 1
            if diagnostics and epoch in milestones:
                self.diagnose(runner, epoch)

    def tensor_digest(state):
        digest = hashlib.sha256()
        for key, value in sorted(state.items()):
            digest.update(key.encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()

    class Measure(Hook):
        priority = 85

        def __init__(self, teacher, original_loss, dataset, indices, sampler_digest):
            self.teacher = teacher
            self.original_loss = original_loss
            self.dataset = dataset
            self.indices = indices
            self.sampler_digest = sampler_digest
            self.val = RankKDSonarValHook(args.data, val_spec, COUNTS['val'], interval=1)

        def probe(self, runner, epoch):
            if self.teacher is None:
                return
            original_mode = runner.model.training
            try:
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    rows = capture(runner.model, self.dataset, self.indices, selected['rows'],
                                   self.teacher, original_loss=self.original_loss)
                write(args.output / f'gradients_epoch{epoch:03d}.json', rows)
            finally:
                runner.model.train(original_mode)

        def before_train(self, runner):
            if resuming:
                saved = torch.load(args.resume_from, map_location='cpu', weights_only=False)
                assert runner.epoch == saved['meta']['epoch'] == EPOCHS
                assert runner.iter == saved['meta']['iter'] == STEPS * EPOCHS
                assert runner.seed == saved['meta']['seed'] == 0
                assert equal_state(runner.model.state_dict(), identified_state(saved, 'raw'))
                ema = [hook for hook in runner.hooks if isinstance(hook, EMAHook)]
                assert len(ema) == 1 and ema[0].ema_model.steps.item() == runner.iter
                assert equal_state(ema[0].ema_model.module.state_dict(), identified_state(saved, 'ema'))
                actual = runner.optim_wrapper.state_dict()
                expected = saved['optimizer']
                assert actual['param_groups'] == expected['param_groups']
                assert actual['state'] and actual['state'].keys() == expected['state'].keys()
                assert all(equal_state(actual['state'][key], value) for key, value in expected['state'].items())
                restored_lr = saved['optimizer']['param_groups'][0]['lr']
                assert abs(restored_lr - schedule.value(runner.iter - 1)) < 1e-14
                progress.update(status='training', completed_epochs=runner.epoch,
                                resumed_updates=runner.iter, parent_checkpoint_sha256=previous['checkpoint_sha256'],
                                restored_raw=True, restored_ema=True, restored_optimizer=True,
                                restored_lr=restored_lr, next_lr=schedule.value(runner.iter))
                write(status_path, progress)
                return

            baseline = torch.load(args.checkpoint, map_location='cpu', weights_only=True)['state_dict']
            for part in ('backbone', 'neck'):
                initialise = getattr(runner.model, f'sonar_{part}').state_dict()
                assert all(torch.equal(value.cpu(), baseline[f'{part}.{name}'])
                           for name, value in initialise.items())
            contract = dict(initial_student_sha256=tensor_digest(runner.model.state_dict()),
                            sampler_sha256_by_epoch=self.sampler_digest,
                            initialization_sha256=CKPT_SHA, seed=0, batch=BATCH)
            write(args.output / 'training-contract.json', contract)
            if half or paper_scale:
                assert contract['initial_student_sha256'] == selected['initial_student_sha256']
            elif args.group == 'b':
                assert contract == read(args.output.parent / 'a/training-contract.json')
            if short_a:
                expected = {**reference_contract,
                            'sampler_sha256_by_epoch': reference_contract['sampler_sha256_by_epoch'][:epochs]}
                assert contract == expected, 'Uniform A initialization or sampler sequence differs from coverage A'
            if diagnostics:
                self.probe(runner, 0)
            progress.update(status='training', completed_epochs=0)
            write(status_path, progress)

        def before_train_epoch(self, runner):
            if resuming or half or paper_scale:
                assert runner.iter == runner.epoch * steps
                batches = list(runner.train_dataloader.batch_sampler)
                assert hashlib.sha256(json.dumps(batches).encode()).hexdigest() == self.sampler_digest[runner.epoch]

        def after_train_epoch(self, runner):
            epoch = runner.epoch + 1
            if epoch in milestones:
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    self.val.after_train_epoch(runner)
                metrics = read(args.output / f'monitor_val_actual_raw_epoch{epoch:03d}' / 'metrics.json')
                assert metrics['counts']['images'] == metrics['counts']['gt'] == COUNTS['val']
                if diagnostics:
                    self.probe(runner, epoch)
            progress['completed_epochs'] = epoch
            write(status_path, progress)

    try:
        import_modules_from_strings(**cfg.custom_imports)
        with trusted_torch_load():
            runner = Runner.from_cfg(cfg)
            dl = runner.train_dataloader
            dataset = dl.dataset
            assert len(dataset) == train_count and len(dl) == steps
            if half or paper_scale:
                assert [row['sample_id'] for row in dataset.data_list] == sample_ids
                if teacher_cfg is not None:
                    assert set(dataset.camera_indices) == sample_set
            ids = {row['sample_id']: i for i, row in enumerate(dataset.data_list)}
            sampler_digest = []
            for epoch in range(epochs):
                dl.sampler.set_epoch(epoch)
                batches = list(dl.batch_sampler)
                assert len(batches) == steps and all(len(b) == BATCH for b in batches)
                assert sorted(i for b in batches for i in b) == list(range(train_count))
                sampler_digest.append(hashlib.sha256(json.dumps(batches).encode()).hexdigest())
            dl.sampler.set_epoch(0)
            if resuming:
                contract = read(prefix / 'training-contract.json')
                other = 'b' if args.group == 'a' else 'a'
                assert contract == read(prefix.parent / other / 'training-contract.json')
                assert sampler_digest[:EPOCHS] == contract['sampler_sha256_by_epoch']
                write(args.output / 'training-contract.json',
                      {**contract, 'sampler_sha256_by_epoch': sampler_digest})
            teacher = None
            teacher_digest = None
            if teacher_cfg is not None:
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    teacher = MODELS.build(teacher_cfg.model)
                    saved = torch.load(args.teacher, map_location='cpu', weights_only=True)
                    identity = saved['workflow_weight_identity']
                    assert identity['kind'] == 'raw' and identity['epoch'] == 50
                    assert identity['verified_against_live_models'] and identity['parent_sha256'] == status['checkpoint_sha256']
                    teacher.load_state_dict(saved['state_dict'], strict=True)
                    teacher.cuda().requires_grad_(False).eval()
                teacher_digest = tensor_digest(teacher.state_dict())
                progress['teacher_sha256'] = sha(args.teacher)
                runner.register_hook(EarlyKD(teacher, random.Random(0).sample(range(len(dataset)), 32)))
            schedule = PrefixSchedule(total_updates=steps * 50 if paper_scale else STEPS * 50)
            runner.register_hook(schedule)
            runner.register_hook(Measure(teacher, runner.model.loss, dataset, ids, sampler_digest))
            runner.train()
            assert teacher is None or teacher_digest == tensor_digest(teacher.state_dict())
            final = args.output / f'epoch_{epochs}.pth'
            saved = torch.load(final, map_location='cpu', weights_only=False)
            assert saved['meta']['epoch'] == epochs and saved['meta']['iter'] == steps * epochs
            assert saved['ema_state_dict']['steps'].item() == steps * epochs
            raw = args.output / f'raw_epoch_{epochs}.pth'
            checksum = sha(final)
            torch.save(dict(state_dict=identified_state(saved, 'raw'),
                            workflow_weight_identity=dict(kind='raw', epoch=epochs, parent_sha256=checksum,
                                                          verified_against_live_models=True)), raw)
            progress.update(status='completed', raw_sha256=sha(raw), checkpoint_sha256=checksum,
                            updates=steps * epochs, first_lr=schedule.value(STEPS * EPOCHS if resuming else 0),
                            last_lr=schedule.value(steps * epochs - 1))
    except BaseException as exc:
        progress.update(status='failed', error=repr(exc))
        raise
    finally:
        write(status_path, progress)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group', choices=('a', 'b'))
    for name in ('data', 'repo', 'checkpoint', 'output', 'manifest'):
        parser.add_argument(f'--{name}', type=lambda p: Path(p).resolve(),
                            required=True)
    for name in ('teacher', 'teacher-config'):
        parser.add_argument(f'--{name}', type=lambda p: Path(p).resolve())
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--resume-from', type=lambda p: Path(p).resolve())
    mode.add_argument('--half', action='store_true')
    mode.add_argument('--paper-scale', choices=('uniform', 'optical-quality', 'quality-coverage', 'limited-filter'))
    parser.add_argument('--paper-scale-short', action='store_true')
    parser.add_argument('--reference-a', type=lambda p: Path(p).resolve())
    parser.add_argument('--protocol', type=lambda p: Path(p).resolve())
    options = parser.parse_args()
    assert (options.group == 'b') == (options.teacher is not None and options.teacher_config is not None)
    assert options.paper_scale_short == (options.reference_a is not None)
    assert options.paper_scale_short == (options.protocol is not None)
    assert not options.paper_scale_short or (options.group == 'a' and options.paper_scale == 'uniform')
    train(options)
