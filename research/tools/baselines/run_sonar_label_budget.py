"""Train one arm of the equal-step sonar label-budget comparison."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
import sys

import torch
from torch.utils.data import Sampler
from mmengine.config import Config
from mmengine.dataset import pseudo_collate
from mmengine.hooks import Hook
from mmengine.registry import DATA_SAMPLERS, MODELS
from mmengine.runner import Runner
from mmengine.utils import import_modules_from_strings

from rank_kd_runtime import RankKDHook, RankKDSonarValHook, responses
from run_recording_repartition_student import BATCH, CKPT_SHA, COUNTS, configure_a, configure_b, sha
from recording_repartition_runtime import read, verify_trainval
from scene_baseline_runtime import identified_state
from scene_stratified_camera_runtime import SceneStratifiedLearningRateHook


@DATA_SAMPLERS.register_module()
class FrozenBudgetSampler(Sampler):
    def __init__(self, dataset, schedule_file, budget, seed=None):
        payload = json.loads(gzip.decompress(Path(schedule_file).read_bytes()))
        self.schedule = payload['budgets'][str(budget)]['epochs']
        self.epoch = 0
        assert all(0 <= i < len(dataset) for row in self.schedule for i in row)

    def __iter__(self):
        return iter(self.schedule[self.epoch])

    def __len__(self):
        return len(self.schedule[0])

    def set_epoch(self, epoch):
        assert 0 <= epoch < len(self.schedule)
        self.epoch = epoch


class PreflightComplete(Exception):
    pass


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def state_hash(state):
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def init_teacher(args, frozen):
    status = read(args.teacher.parent / 'status.json')
    assert status['status'] == 'completed' and status['raw_sha256'] == sha(args.teacher)
    assert status['source_freeze_sha256'] == frozen['source_freeze_sha256']
    cfg = Config.fromfile(str(args.teacher_config), import_custom_modules=False)
    return cfg, status


def make_preflight(model, dataset, indices, kd):
    model.eval()
    selected = list(indices[:BATCH * 2])
    checks = []
    try:
        for start in range(0, len(selected), BATCH):
            batch = pseudo_collate([dataset[i] for i in selected[start:start+BATCH]])
            teacher_batch = batch.pop('teacher_batch', None)
            packed = model.data_preprocessor(batch, training=False)
            inputs, samples = packed['inputs'], packed['data_samples']
            assert inputs['camera'] is None and tuple(inputs['sonar'].shape) == (BATCH, 3, 640, 640)
            head = model.uncoupled_sonar_head
            params = tuple(p for p in head.parameters() if p.requires_grad)
            if kd:
                target = kd.teacher_forward(teacher_batch, batch['sample_id'])
                with torch.no_grad():
                    reference = model.loss(inputs, samples)
                det, student = kd.kd_detection(model, model.loss, inputs, samples)
                assert reference.keys() == det.keys() and all(torch.equal(reference[k], det[k]) for k in reference)
                extra = kd.response_fn(student, target)
                assert all(torch.isfinite(value) for value in extra.values())
                loss_for_grad = sum(extra.values())
            else:
                det = model.loss(inputs, samples)
                extra = {}
                loss_for_grad = sum(det.values())
            assert all(torch.isfinite(value) for value in det.values())
            gradients = torch.autograd.grad(loss_for_grad, params, allow_unused=True)
            finite = [g for g in gradients if g is not None]
            assert finite and all(torch.isfinite(g).all() for g in finite)
            norm = float(torch.stack([g.norm() for g in finite]).norm())
            assert norm > 0
            checks.append(dict(samples=batch['sample_id'], detection={k: float(v.detach()) for k, v in det.items()},
                               kd={k: float(v.detach()) for k, v in extra.items()}, gradient_norm=norm))
        return checks
    finally:
        model.train()


def teacher_coverage(kd, dataset):
    recordings = defaultdict(list)
    for index, row in enumerate(dataset.data_list):
        recordings[row['recording']].append(index)
    indices = [group[min(len(group)-1, len(group)*q//4)] for _, group in sorted(recordings.items())
               for q in (1, 3)]
    evidence = []
    for start in range(0, len(indices), BATCH):
        batch = pseudo_collate([dataset[i] for i in indices[start:start+BATCH]])
        (_, _), rows = kd.teacher_forward(batch['teacher_batch'], batch['sample_id'], diagnostic=True)
        for i, response in zip(indices[start:start+BATCH], rows):
            source = dataset.data_list[i]
            logits = response['class_logits']
            label = source['labels_sonar'][0]
            assert torch.isfinite(torch.tensor(logits+[response['objectness'], response['iou']])).all()
            evidence.append(dict(**response, recording=source['recording'], label=label,
                                 correct_class=max(range(len(logits)), key=logits.__getitem__) == label))
    return evidence


def execute(args):
    sys.path.insert(0, str(args.repo))
    from aodet.torch_load_compat import trusted_torch_load

    assert torch.cuda.is_available() and torch.cuda.get_device_name(0) == args.gpu
    torch.set_num_threads(8)
    frozen = verify_trainval(args.data, require_test=False)
    schedule = json.loads(gzip.decompress(args.schedule.read_bytes()))
    assert schedule['source_freeze_sha256'] == frozen['source_freeze_sha256']
    assert all(sha(args.data / path) == value for path, value in schedule['input_files_sha256'].items())
    assert sha(args.checkpoint) == CKPT_SHA and schedule['batch_size'] == BATCH
    schedule_epochs = schedule['epochs']
    epochs = args.pilot_epochs or schedule_epochs
    steps = schedule['steps_per_epoch']
    seed = schedule['seed']
    milestones = {2: (1, 2), 10: (2, 5, 10)}[epochs] if args.pilot_epochs else schedule['milestones']
    pool = schedule['budgets'][str(args.budget)]
    ids = set(pool['sample_ids'])
    assert len(ids) == args.budget
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cfg, _ = configure_a(args)
    val_spec = deepcopy(cfg.train_dataloader.to_dict())
    val_spec['dataset']['ann_file'] = str(args.data / 'sonar-val-dataset.json')
    val_spec['sampler']['shuffle'] = False
    teacher_cfg = None
    if args.group == 'b':
        teacher_cfg, teacher_status = init_teacher(args, frozen)
        cfg, val_spec = configure_b(args, cfg, teacher_cfg)
        assert cfg.model.data_preprocessor == teacher_cfg.model.data_preprocessor
    for loader in (cfg.train_dataloader, val_spec):
        loader['num_workers'] = 0
        loader['persistent_workers'] = False
    for side, spec in (('sonar', cfg.train_dataloader.dataset),
                       *((('camera', cfg.train_dataloader.dataset.camera_dataset),) if teacher_cfg else ())):
        source = read(args.data / f'{side}-train-dataset.json')
        spec.indices = [i for i, row in enumerate(source) if row['sample_id'] in ids]
        assert len(spec.indices) == args.budget
    cfg.train_dataloader.sampler = dict(type='FrozenBudgetSampler', schedule_file=str(args.schedule), budget=args.budget)
    cfg.randomness.seed = seed
    component = args.component if args.group == 'b' else 'none'
    cfg.experiment_name = f'sonar_label_budget_{args.budget}_{args.group}_{component}_seed{seed}'
    cfg.max_epochs = cfg.train_cfg.max_epochs = epochs
    cfg.default_hooks.checkpoint.update(interval=min(epochs, 10), max_keep_ckpts=2)
    excluded = {'WeakCoverageSonarValHook', 'RankKDSonarValHook', 'SceneStratifiedLearningRateHook'}
    cfg.custom_hooks = [h for h in cfg.custom_hooks if h['type'] not in excluded]
    assert cfg.test_dataloader is cfg.test_evaluator is cfg.test_cfg is None

    args.output.mkdir(parents=True, exist_ok=False)
    status_path = args.output / 'status.json'
    contract = dict(group=args.group, budget=args.budget, seed=seed, gpu=args.gpu, torch=str(torch.__version__),
                    cuda=torch.version.cuda, batch=BATCH, total_updates=epochs*steps,
                    schedule_sha256=sha(args.schedule), dataset_sha256=frozen['dataset_sha256'],
                    teacher_sha256=teacher_status['raw_sha256'] if teacher_cfg else None,
                    component=component,
                    initialization_sha256=CKPT_SHA, code_sha256=sha(Path(__file__)), test_content_read=False)
    progress = dict(status='preparing', steps=0, **contract)
    write(status_path, progress)
    cfg.dump(str(args.output / 'resolved_config.py'))

    class Measure(Hook):
        priority = 40

        def __init__(self, kd):
            self.kd = kd
            self.val = RankKDSonarValHook(args.data, val_spec, COUNTS['val'], interval=1)

        def before_train(self, runner):
            baseline = torch.load(args.checkpoint, map_location='cpu', weights_only=True)['state_dict']
            for part in ('backbone', 'neck'):
                weights = getattr(runner.model, f'sonar_{part}').state_dict()
                assert all(torch.equal(v.cpu(), baseline[f'{part}.{k}']) for k, v in weights.items())
            contract['initial_student_sha256'] = state_hash(runner.model.state_dict())
            if args.preflight is None:
                checks = make_preflight(runner.model, runner.train_dataloader.dataset, pool['epochs'][0], self.kd)
                coverage = teacher_coverage(self.kd, runner.train_dataloader.dataset) if self.kd else []
                write(args.output / 'checks.json', dict(batches=checks, teacher_responses=coverage, **contract))
                progress.update(status='preflight_passed', **contract)
                raise PreflightComplete
            accepted = read(args.preflight / 'checks.json')
            assert read(args.preflight / 'status.json')['status'] == 'preflight_passed'
            assert all(accepted[key] == value for key, value in contract.items())
            progress.update(status='training', **contract)
            write(status_path, progress)

        def before_train_epoch(self, runner):
            assert runner.iter == runner.epoch * steps
            sampler = runner.train_dataloader.sampler
            sampler.set_epoch(runner.epoch)
            assert list(sampler) == pool['epochs'][runner.epoch]

        def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
            if (runner.iter+1) % 100 == 0 or runner.iter == 0:
                progress['steps'] = runner.iter+1
                write(status_path, progress)

        def after_train_epoch(self, runner):
            epoch = runner.epoch + 1
            if epoch in milestones:
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    self.val.after_train_epoch(runner)
                metrics_dir = args.output / f'monitor_val_actual_raw_epoch{epoch:03d}'
                metrics = read(metrics_dir / 'metrics.json')
                assert metrics['counts']['images'] == metrics['counts']['gt'] == COUNTS['val']
                progress.setdefault('val', {})[str(epoch * steps)] = metrics['pooled']
            progress.update(steps=epoch * steps, completed_epochs=epoch)
            write(status_path, progress)

    try:
        import_modules_from_strings(**cfg.custom_imports)
        with trusted_torch_load():
            runner = Runner.from_cfg(cfg)
            loader = runner.train_dataloader
            dataset = loader.dataset
            assert len(loader) == steps
            assert [row['sample_id'] for row in dataset.data_list] == pool['sample_ids']
            kd = None
            teacher_hash = None
            if teacher_cfg:
                assert set(dataset.camera_indices) == ids
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    teacher = MODELS.build(teacher_cfg.model)
                    saved = torch.load(args.teacher, map_location='cpu', weights_only=True)
                    identity = saved['workflow_weight_identity']
                    assert identity['kind'] == 'raw' and identity['epoch'] == 50
                    assert identity['verified_against_live_models']
                    assert identity['parent_sha256'] == teacher_status['checkpoint_sha256']
                    teacher.load_state_dict(saved['state_dict'], strict=True)
                    teacher.cuda().requires_grad_(False).eval()
                teacher_hash = state_hash(teacher.state_dict())
                def selected_responses(student, target):
                    terms = responses(student, target)
                    if component == 'both':
                        return terms
                    return {f'kd/loss_{component}': terms[f'kd/loss_{component}']}

                kd = RankKDHook(teacher, pool['epochs'][0][:32], response_fn=selected_responses)
                if args.preflight:
                    runner.register_hook(kd)
            runner.register_hook(SceneStratifiedLearningRateHook(total_updates=steps*schedule_epochs,
                                                                completion_updates=steps*epochs))
            runner.register_hook(Measure(kd))
            runner.train()
            assert args.preflight and runner.iter == epochs*steps
            assert not kd or state_hash(teacher.state_dict()) == teacher_hash
            checkpoint = args.output / f'epoch_{epochs}.pth'
            saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
            assert saved['meta']['iter'] == epochs*steps
            raw = args.output / f'raw_epoch_{epochs}.pth'
            checkpoint_hash = sha(checkpoint)
            torch.save(dict(state_dict=identified_state(saved, 'raw'), workflow_weight_identity=dict(
                kind='raw', epoch=epochs, parent_sha256=checkpoint_hash, verified_against_live_models=True)), raw)
            progress.update(status='completed', raw_sha256=sha(raw), checkpoint_sha256=checkpoint_hash)
    except PreflightComplete:
        assert progress['status'] == 'preflight_passed'
    except BaseException as exc:
        progress.update(status='failed', error=repr(exc))
        raise
    finally:
        write(status_path, progress)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('budget', type=int, choices=(1800, 3872))
    parser.add_argument('group', choices=('a', 'b'))
    for name in ('data', 'repo', 'schedule', 'checkpoint', 'output'):
        parser.add_argument(f'--{name}', required=True, type=lambda p: Path(p).resolve())
    for name in ('teacher', 'teacher-config', 'preflight'):
        parser.add_argument(f'--{name}', type=lambda p: Path(p).resolve())
    parser.add_argument('--gpu', default='NVIDIA GeForce RTX 5090 D v2')
    parser.add_argument('--component', choices=('both', 'obj', 'cls'), default='both')
    parser.add_argument('--pilot-epochs', choices=(2, 10), type=int)
    options = parser.parse_args()
    assert (options.group == 'b') == bool(options.teacher and options.teacher_config)
    assert options.group == 'b' or options.component == 'both'
    execute(options)
