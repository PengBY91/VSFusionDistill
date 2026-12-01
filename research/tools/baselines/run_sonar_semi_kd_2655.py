"""Label-scarce Train2655 sonar students: hard loss on labeled recordings, camera rank KD on the rest.

One worker call trains or preflights one (arm, seed). `summarize` applies the preregistered criteria
in research/experiment/plans/sonar-2655-label-scarce-kd.md. Data, camera teacher, initialization,
schedule (50 epochs x 332 steps), mirror augmentation and Val885 monitoring are those of the
Train2655 combination runs; only the hard-loss mask and the KD term are new (semi_kd_runtime.py).
"""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import sys

from prepare_scene_baselines import dump, sha
from recording_repartition_runtime import read
from run_camera_teacher_6_2_2 import BATCH, COUNTS, EPOCHS, GPU
from run_compact_sonar_s_student import CKPT_SHA

ARMS = ('none', 'paired', 'shuffled')
SEEDS = (0, 1, 2)
METRICS = ('mAP', 'AP50', 'AP75', 'AR1')


def configure(args, camera_cfg, split, counts, steps):
    import run_compact_sonar_s_student as student
    import run_scene_baseline as baseline
    import run_sonar_teacher_cmold_2655 as cmold

    args.group = 'c'          # the C config: paired loader, sonar-only Val885 hook, same model/optimizer
    cfg, _, val_spec = cmold.configure(args, camera_cfg, student, baseline, counts=counts, steps=steps)
    dataset = cfg.train_dataloader.dataset
    dataset.type = 'SemiRankKDTrainDataset'
    dataset.labeled = list(split['labeled'])
    dataset.unlabeled = list(split['unlabeled'])
    dataset.camera_for = dict(split['shuffled_camera']) if args.arm == 'shuffled' else {}
    cfg.custom_imports.imports.append('semi_kd_runtime')
    cfg.experiment_name = f'sonar-2655-label-scarce-{args.arm}'
    cfg.known_deviations.update(
        distillation=dict(none='none', paired='CMOLD rank KD on unlabeled recordings only',
                          shuffled='CMOLD rank KD from a camera of another recording')[args.arm],
        sonar_labels=f"{split['counts']['labeled']} labeled pairs from {len(split['labeled_recordings'])} recordings",
        kd_warmup_epochs=args.warmup, kd_branch=args.branch, sonar_mirror=True)
    cfg.randomness.seed = args.seed
    return cfg, val_spec


def load_camera_teacher(args, camera_cfg, camera_status):
    import torch
    from mmdet.registry import MODELS

    raw = args.camera / 'train/raw_epoch_50.pth'
    assert sha(raw) == camera_status['raw_sha256']
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        teacher = MODELS.build(camera_cfg.model)
        saved = torch.load(raw, map_location='cpu', weights_only=True)
        meta = saved['workflow_weight_identity']
        assert meta['kind'] == 'raw' and meta['epoch'] == EPOCHS
        assert meta['verified_against_live_models'] and meta['parent_sha256'] == camera_status['checkpoint_sha256']
        teacher.load_state_dict(saved['state_dict'], strict=True)
        teacher.cuda().requires_grad_(False).eval()
    return teacher, sha(raw)


def run(args):
    sys.path.insert(0, str(args.repo))
    import torch
    from mmengine.config import Config
    from mmengine.dataset import pseudo_collate
    from mmengine.hooks import Hook
    from mmengine.runner import Runner
    from mmengine.utils import import_modules_from_strings
    from mmdet.utils import register_all_modules
    from aodet.torch_load_compat import trusted_torch_load
    from scene_baseline_runtime import equal_state, identified_state
    from semi_kd_runtime import SemiKDHook
    from sonar_2655_combinations_runtime import SonarMirror

    assert torch.cuda.is_available() and torch.cuda.get_device_name(0) == GPU
    torch.set_num_threads(4)
    counts = COUNTS
    steps = ceil(counts['train'] / BATCH)
    tail = counts['train'] - (steps - 1) * BATCH
    assert sha(args.checkpoint) == CKPT_SHA

    frozen = read(args.data / 'dataset-freeze.json')
    assert frozen['counts'] == counts and frozen['only_sonar_trainval']
    assert sha(args.data / 'files-sha256.json') == frozen['dataset_sha256']
    split = read(args.split)
    train_ids = [row['sample_id'] for row in read(args.data / 'sonar-train-dataset.json')]
    assert sorted(train_ids) == sorted(split['labeled'] + split['unlabeled'])
    camera_status = read(args.camera / 'train/status.json')
    assert camera_status['status'] == 'completed'
    assert camera_status['identity']['source_freeze_sha256'] == frozen['source_freeze_sha256']
    camera_cfg = Config.fromfile(str(args.camera / 'train/resolved_config.py'), import_custom_modules=False)
    cfg, val_spec = configure(args, camera_cfg, split, counts, steps)

    evidence = dict(name=cfg.experiment_name, arm=args.arm, seed=args.seed, gpu=GPU, counts=counts,
                    steps_per_epoch=steps, total_updates=EPOCHS * steps, dataset_sha256=frozen['dataset_sha256'],
                    source_freeze_sha256=frozen['source_freeze_sha256'], split_sha256=sha(args.split),
                    checkpoint_sha256=sha(args.checkpoint), camera_raw_sha256=camera_status['raw_sha256'],
                    warmup_epochs=args.warmup, branch=args.branch, protocol_sha256=sha(args.plan),
                    torch=str(torch.__version__))
    semantic = cfg.to_dict()
    semantic.pop('work_dir')
    implementation = {p.name: sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
    identity = dict(evidence=evidence, config=semantic, implementation=implementation)
    digest = sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()
    args.work_dir.mkdir(parents=True)
    cfg.dump(str(args.work_dir / 'resolved_config.py'))
    dump(args.work_dir / 'inputs.json', identity)
    status = dict(status='preparing', **evidence, run_sha256=digest, updates=0, completed_epochs=0)
    destination = args.work_dir / 'status.json'

    def save():
        temp = destination.with_suffix('.tmp')
        dump(temp, status)
        temp.replace(destination)

    class Progress(Hook):
        def after_train_iter(self, runner, batch_idx, **kwargs):
            if runner.iter == 0 or (runner.iter + 1) % 20 == 0:
                status.update(updates=runner.iter + 1, current_epoch=runner.epoch + 1)
                save()

        def after_train_epoch(self, runner):
            status.update(updates=runner.iter, completed_epochs=runner.epoch + 1)
            save()

    save()
    try:
        if args.mode == 'train':
            ready = read(args.work_dir.parent / 'preflight/status.json')
            assert ready['status'] == 'preflight_passed' and ready['run_sha256'] == digest
        register_all_modules()
        import_modules_from_strings(**cfg.custom_imports)
        with trusted_torch_load():
            runner = Runner.from_cfg(cfg)
            loader = runner.train_dataloader
            batches = list(loader.batch_sampler)
            assert len(loader.dataset) == counts['train'] and len(loader) == steps
            assert [len(b) for b in batches] == [BATCH] * (steps - 1) + [tail]
            teacher = None
            if args.arm != 'none':
                teacher, teacher_sha = load_camera_teacher(args, camera_cfg, camera_status)
                status['teacher_sha256'] = teacher_sha
            mirror = SonarMirror(args.seed)
            kd = SemiKDHook(teacher, warmup_epochs=args.warmup, branch=args.branch)
            if args.mode == 'preflight':
                checks = dict(first_epoch_sampler_sha256=sha256(json.dumps(batches).encode()).hexdigest(),
                              tail_batch=tail)
                model = runner.model
                model.train()
                kd.force_kd = True
                for label, indices in (('full', batches[0]), ('tail', batches[-1])):
                    model.zero_grad(set_to_none=True)
                    batch = pseudo_collate([loader.dataset[i] for i in indices])
                    checks[f'{label}_mirrors'] = sum(mirror.apply(batch, 0))
                    kd.prepare_batch(batch, 0)
                    checks[f'{label}_labeled'] = int(kd.labeled.sum())
                    packed = model.data_preprocessor(batch, training=True)
                    assert packed['inputs']['camera'] is None
                    losses = kd.compute(model, packed['inputs'], packed['data_samples'])
                    head = tuple(model.uncoupled_sonar_head.parameters())
                    for name in [k for k in losses if k.startswith('kd/loss_')]:
                        if checks[f'{label}_labeled'] < len(indices):
                            grads = torch.autograd.grad(losses[name], head, retain_graph=True, allow_unused=True)
                            assert any(g is not None and torch.count_nonzero(g) for g in grads), name
                    total, _ = model.parse_losses(losses)
                    assert torch.isfinite(total)
                    total.backward()
                    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
                    if teacher is not None:
                        assert all(p.grad is None and not p.requires_grad for p in teacher.parameters())
                    checks[f'{label}_hard_losses'] = {k: float(v) for k, v in losses.items()
                                                      if k.startswith('uncoupled_sonar/')}
                    checks[f'{label}_kd'] = {k: float(v) for k, v in losses.items() if k.startswith('kd/')}
                checks.update(peak_cuda_mib=round(torch.cuda.max_memory_allocated() / 2**20),
                              reserved_cuda_mib=round(torch.cuda.max_memory_reserved() / 2**20))
                status.update(status='preflight_passed', checks=checks)
            else:
                runner.register_hook(mirror)
                runner.register_hook(kd)
                runner.register_hook(Progress(), priority='LOWEST')
                status.update(status='training', started_at=datetime.now(timezone.utc).isoformat())
                save()
                runner.train()
                final = args.work_dir / f'epoch_{EPOCHS}.pth'
                saved = torch.load(final, map_location='cpu', weights_only=False)
                assert (saved['meta']['epoch'], saved['meta']['iter']) == (EPOCHS, EPOCHS * steps)
                weights = [identified_state(saved, kind) for kind in ('raw', 'ema')]
                assert not equal_state(*weights)
                checksum = sha(final)
                for kind, state in zip(('raw', 'ema'), weights, strict=True):
                    torch.save(dict(state_dict=state, workflow_weight_identity=dict(
                        kind=kind, epoch=EPOCHS, parent_sha256=checksum, verified_against_live_models=True)),
                        args.work_dir / f'{kind}_epoch_{EPOCHS}.pth')
                val = read(args.work_dir / f'monitor_val_actual_raw_epoch{EPOCHS:03d}/metrics.json')
                assert val['counts']['images'] == val['counts']['gt'] == counts['val']
                status.update(status='completed', checkpoint_sha256=checksum,
                              raw_sha256=sha(args.work_dir / f'raw_epoch_{EPOCHS}.pth'), val_pooled=val['pooled'])
    except BaseException as exc:
        status.update(status='failed', error=repr(exc))
        raise
    finally:
        save()


def check_preflights(root, seed):
    """Same sampler, mirror and hard losses across arms of one seed; KD only where expected."""
    from math import isclose

    checks = {arm: read(root / f'seed-{seed}/{arm}/preflight/status.json') for arm in ARMS}
    assert all(c['status'] == 'preflight_passed' and c['seed'] == seed for c in checks.values())
    first = checks['none']['checks']
    for arm, c in checks.items():
        c = c['checks']
        assert c['first_epoch_sampler_sha256'] == first['first_epoch_sampler_sha256'], arm
        for label in ('full', 'tail'):
            assert c[f'{label}_mirrors'] == first[f'{label}_mirrors'] and c[f'{label}_labeled'] == first[f'{label}_labeled']
            assert all(isclose(v, first[f'{label}_hard_losses'][k], rel_tol=1e-5, abs_tol=1e-5)
                       for k, v in c[f'{label}_hard_losses'].items()), (arm, label)
            assert bool(c[f'{label}_kd']) == (arm != 'none')
    return {arm: c['checks']['reserved_cuda_mib'] for arm, c in checks.items()}


def metrics(branch):
    return read(branch / f'train/monitor_val_actual_raw_epoch{EPOCHS:03d}/metrics.json')


def summarize(root, oracle_paths=()):
    """Apply the preregistered decision rules (plan section 'Criteria')."""
    rows, deltas = {}, {}
    for seed in SEEDS:
        arms = {arm: metrics(root / f'seed-{seed}/{arm}') for arm in ARMS
                if (root / f'seed-{seed}/{arm}/train/monitor_val_actual_raw_epoch{EPOCHS:03d}/metrics.json').exists()}
        if set(arms) != set(ARMS):
            continue
        rows[seed] = {arm: {k: 100 * m['pooled'][k] for k in METRICS} for arm, m in arms.items()}
        base = arms['none']
        per_rec = {}
        for arm in ('paired', 'shuffled'):
            per_rec[arm] = {r: 100 * (arms[arm]['per_recording'][r]['metrics']['mAP'] - v['metrics']['mAP'])
                            for r, v in base['per_recording'].items()}
        deltas[seed] = {arm: dict({k: rows[seed][arm][k] - rows[seed]['none'][k] for k in METRICS},
                                  recordings_up=sum(d > 0 for d in per_rec[arm].values()),
                                  recordings=len(per_rec[arm]), per_recording_mAP=per_rec[arm])
                        for arm in ('paired', 'shuffled')}
    complete = len(deltas) == len(SEEDS)
    verdict = None
    if complete:
        paired = [deltas[s]['paired']['mAP'] for s in SEEDS]
        shuffled = [deltas[s]['shuffled']['mAP'] for s in SEEDS]
        gap = [deltas[s]['paired']['mAP'] - deltas[s]['shuffled']['mAP'] for s in SEEDS]
        verdict = dict(
            paired_all_positive=all(d > 0 for d in paired),
            paired_mean_at_least_2=sum(paired) / len(paired) >= 2.0,
            paired_recording_majority=all(2 * deltas[s]['paired']['recordings_up'] > deltas[s]['paired']['recordings']
                                          for s in SEEDS),
            shuffled_mean_not_above_half=sum(shuffled) / len(shuffled) <= 0.5,
            paired_beats_shuffled_every_seed=all(g > 0 for g in gap))
        verdict['stable_cross_modal_gain'] = all(verdict.values())
    oracle = {str(p): {k: 100 * read(p)['pooled'][k] for k in METRICS} for p in oracle_paths}
    report = dict(rows=rows, deltas_vs_none=deltas, complete=complete, verdict=verdict,
                  oracle_full_labels=oracle, protocol_sha256=sha(root / 'protocol.md'))
    dump(root / 'comparison.json', report)
    return report


def gate(root, oracle_metrics, minimum_gap=4.0):
    """Stop before KD arms if full sonar labels barely beat the label-scarce baseline (no room)."""
    scarce = 100 * metrics(root / 'seed-0/none')['pooled']['mAP']
    full = 100 * read(oracle_metrics)['pooled']['mAP']
    result = dict(label_scarce_mAP=scarce, full_label_mAP=full, gap=full - scarce, minimum_gap=minimum_gap,
                  passed=full - scarce >= minimum_gap, oracle_metrics=str(oracle_metrics),
                  oracle_sha256=sha(oracle_metrics))
    dump(root / 'gate.json', result)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('preflight', 'train', 'gate', 'summarize'))
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--seed', type=int, choices=SEEDS, default=0)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--branch', choices=('both', 'obj', 'cls'), default='both')
    parser.add_argument('--oracle', type=Path, nargs='*', default=())
    for name in ('data', 'repo', 'checkpoint', 'camera', 'split', 'plan', 'work-dir', 'root'):
        parser.add_argument(f'--{name}', type=lambda p: Path(p).resolve())
    args = parser.parse_args()
    if args.mode == 'gate':
        print(json.dumps(gate(args.root, args.oracle[0]), indent=1))
    elif args.mode == 'summarize':
        print(json.dumps(summarize(args.root, args.oracle)['verdict'], indent=1))
    else:
        assert args.arm, '--arm is required'
        run(args)


if __name__ == '__main__':
    main()
