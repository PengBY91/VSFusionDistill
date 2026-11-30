"""Train and score the fixed 110049 CMOLD recording-holdout comparison."""

from argparse import ArgumentParser, Namespace
from math import isclose
from pathlib import Path
import subprocess
import sys
from time import sleep

from evaluate_sonar_recording_holdout import coverage, evaluate
from prepare_scene_baselines import dump, sha
from recording_holdout_110049 import COUNTS, HOLDOUT_COUNT, METHODS, RECORDING, RECORDING_COUNTS, stage
from recording_repartition_runtime import read
from run_sonar_2655_kd_mechanisms import atomic, utc


TOTAL_UPDATES = 16300


def worker(args):
    root = args.root
    camera = root / 'camera-teacher'
    data = root / 'sonar-data'
    common = dict(repo=args.repo, plan=root / 'protocol.md', mode=args.phase)
    if args.method == 'camera':
        from run_camera_teacher_6_2_2 import run

        sys.path.insert(0, str(args.repo))
        run(Namespace(**common, data=camera / 'data', checkpoint=args.camera_init, work_dir=camera / args.phase),
            counts=COUNTS, recording_counts=RECORDING_COUNTS, name='camera-teacher-110049-holdout')
    elif args.phase == 'score':
        key = f'seed-{args.seed}/{args.method}'
        evaluate(root / key / 'train', root / 'holdout-data', args.repo, root / key / 'holdout',
                 root / 'weights-freeze.json', key, root / 'freeze.json')
    else:
        from run_sonar_teacher_cmold_2655 import run

        seed_root = root / f'seed-{args.seed}'
        baseline = args.method == 'a-flip'
        run(Namespace(**common, data=data, camera=camera, checkpoint=args.sonar_init,
                      work_dir=seed_root / args.method / args.phase, reference=seed_root,
                      seed=args.seed, experiment=args.method, group='a' if baseline else 'c', mirror_sonar=True,
                      kd_branch='obj' if args.method == 'c-obj-flip' else 'both', audit_kd_targets=not baseline,
                      fusion_weights=None, acoustic_rank_teacher=False, camera_multiview=False), counts=COUNTS,
            a_preflight_reference=seed_root / 'c-flip/preflight' if baseline else None)


def check_preflights(root, seed):
    checks = [read(root / f'seed-{seed}' / name / 'preflight/status.json') for name in METHODS]
    assert all(s['status'] == 'preflight_passed' and s['seed'] == seed and s['checks']['tail_batch'] == 1 for s in checks)
    selected = [s['checks'] for s in checks]
    assert len({c['first_epoch_sampler_sha256'] for c in selected}) == 1
    for batch in ('full', 'tail'):
        assert len({c[f'{batch}_mirrors'] for c in selected}) == 1
        base = selected[-1][f'{batch}_hard_losses']
        for c, n_soft in zip(selected, (2, 1, 0), strict=True):
            losses = c[f'{batch}_hard_losses']
            assert losses.keys() == base.keys()
            assert all(isclose(base[k], v, rel_tol=1e-5, abs_tol=1e-5) for k, v in losses.items())
            assert len(c[f'{batch}_kd_losses']) == n_soft
    return {name: s['reserved_cuda_mib'] for name, s in zip(METHODS, selected, strict=True)}


def summarize(root):
    val = read(root / 'sonar-data/sonar-val-coco.json')
    mortar_ids = {a['image_id'] for a in val['annotations'] if a['category_id'] == 2}
    assert len(mortar_ids) == 161
    mortar_val = dict(val, images=[im for im in val['images'] if im['id'] in mortar_ids],
                      annotations=[a for a in val['annotations'] if a['image_id'] in mortar_ids])
    output = {}
    for seed in (0, 1):
        by_method = {}
        for name in METHODS:
            branch = root / f'seed-{seed}' / name
            score = read(branch / 'holdout/summary.json')
            val_dir = branch / 'train/monitor_val_actual_raw_epoch050'
            val_metrics = read(val_dir / 'metrics.json')
            val_preds = [p for p in read(val_dir / 'predictions.json') if p['image_id'] in mortar_ids]
            diagnostic = coverage(mortar_val, val_preds)
            by_recording = {r: item['metrics'] for r, item in val_metrics['per_recording'].items()
                            if r in {im['recording'] for im in mortar_val['images']}}
            by_method[name] = dict(holdout=score, val885=val_metrics['pooled'], val_mortar=dict(
                pooled=val_metrics['per_class']['mortar_shell'], by_recording=by_recording,
                candidates={k: v for k, v in diagnostic.items() if k != 'rows'}))
        changes = {}
        baseline = by_method['a-flip']['holdout']
        for name in METHODS[:-1]:
            target = by_method[name]['holdout']
            assert target['dataset_sha256'] == baseline['dataset_sha256'] and target['gt_sha256'] == baseline['gt_sha256']
            changes[name] = {k: target['pooled'][k] - baseline['pooled'][k] for k in ('mAP', 'AP50', 'AP75', 'AP90', 'AP95')}
            better, worse = [], []
            for old, new in zip(baseline['candidates']['rows'], target['candidates']['rows'], strict=True):
                assert old['sample'] == new['sample']
                old_hit, new_hit = (x['best_same_class_iou'] >= .75 for x in (old, new))
                if old_hit != new_hit:
                    (better if new_hit else worse).append(new['sample'])
            changes[name].update(best75=len(better)-len(worse), gained_best75=better, lost_best75=worse)
            assert changes[name]['best75'] == target['candidates']['best75'] - baseline['candidates']['best75']
        output[str(seed)] = dict(groups=by_method, deltas_vs_a=changes)
    obj = [row['deltas_vs_a']['c-obj-flip'] for row in output.values()]
    supported = all(d['best75'] > 0 and d['AP75'] > 0 for d in obj)
    atomic(root / 'comparisons.json', dict(recording=RECORDING, count=HOLDOUT_COUNT, seeds=output,
                                          transfer_supported=supported, protocol_sha256=sha(root / 'protocol.md')))


def queue(args):
    root = args.root
    state_path = root / 'status.json'
    assert not state_path.exists(), 'Use a fresh output directory'
    jobs = [(seed, name) for seed in (0, 1) for name in METHODS]
    state = dict(status='running', started_utc=utc(), phase='staging',
                 jobs={f'seed-{seed}/{name}': 'queued' for seed, name in jobs})

    def save():
        state['updated_utc'] = utc()
        atomic(state_path, state)

    def start(phase, name, seed=0):
        branch = root / ('camera-teacher' if name == 'camera' else f'seed-{seed}/{name}')
        branch.mkdir(exist_ok=True, parents=True)
        command = [sys.executable, '-B', '-u', __file__, phase, name, '--seed', seed, '--root', root,
                   '--repo', args.repo, '--camera-init', args.camera_init, '--sonar-init', args.sonar_init]
        with (branch / f'{phase}.log').open('xb') as stream:
            return subprocess.Popen(list(map(str, command)), stdout=stream, stderr=subprocess.STDOUT)

    def wait_worker(phase, name, seed=0):
        code = start(phase, name, seed).wait()
        if code:
            raise RuntimeError(f'{name} seed {seed} {phase}: exit {code}')

    save()
    try:
        state['ledgers'] = stage(root, {'camera': args.camera_parent, 'sonar': args.sonar_parent})
        state['phase'] = 'camera-preflight'
        save()
        wait_worker('preflight', 'camera')
        state['phase'] = 'camera-train'
        save()
        wait_worker('train', 'camera')
        teacher_dir = root / 'camera-teacher/train'
        teacher = read(teacher_dir / 'status.json')
        assert (teacher['status'], teacher['completed_epochs'], teacher['updates']) == ('completed', 50, TOTAL_UPDATES)
        assert teacher['identity']['source_freeze_sha256'] == sha(root / 'freeze.json')
        assert teacher['raw_sha256'] == sha(teacher_dir / 'raw_epoch_50.pth')
        state['camera_teacher_raw_sha256'] = teacher['raw_sha256']
        state['phase'] = 'student-preflight'
        save()
        reservations = {}
        for seed in (0, 1):
            for name in METHODS:
                key = f'seed-{seed}/{name}'
                state['jobs'][key] = 'preflight'
                save()
                wait_worker('preflight', name, seed)
                state['jobs'][key] = 'ready'
            reservations.update({(seed, name): n for name, n in check_preflights(root, seed).items()})
        state['phase'] = 'student-train'
        save()
        pending, running = jobs.copy(), {}
        while pending or running:
            for (seed, name), process in tuple(running.items()):
                code = process.poll()
                if code is None:
                    continue
                del running[seed, name]
                state['jobs'][f'seed-{seed}/{name}'] = 'completed' if not code else f'failed_exit_{code}'
                save()
            if not running and any(v.startswith('failed') for v in state['jobs'].values()):
                raise RuntimeError('Student training failed; see per-branch logs')
            if pending and not running:
                free = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free',
                                                   '--format=csv,noheader,nounits'], text=True))
                budget = free - 4096
                for seed, name in pending.copy():
                    need = reservations[seed, name]
                    if need > budget:
                        continue
                    budget -= need
                    running[seed, name] = start('train', name, seed)
                    pending.remove((seed, name))
                    state['jobs'][f'seed-{seed}/{name}'] = 'training'
                assert running, f'No student fits the available VRAM ({free} MiB)'
                save()
            if running:
                sleep(10)

        locked = {}
        for seed, name in jobs:
            key = f'seed-{seed}/{name}'
            train = root / key / 'train'
            status = read(train / 'status.json')
            assert (status['status'], status['completed_epochs'], status['updates'], status['seed']) == ('completed', 50, TOTAL_UPDATES, seed)
            assert status['source_freeze_sha256'] == sha(root / 'freeze.json')
            assert status['dataset_sha256'] == state['ledgers']['sonar']
            if name != 'a-flip':
                assert status['teacher_sha256'] == teacher['raw_sha256']
            locked[key] = {f: sha(train / f) for f in ('raw_epoch_50.pth', 'epoch_50.pth', 'resolved_config.py')}
            assert locked[key]['raw_epoch_50.pth'] == status['raw_sha256']
            assert locked[key]['epoch_50.pth'] == status['checkpoint_sha256']
        atomic(root / 'weights-freeze.json', dict(models=locked, dataset_freeze_sha256=sha(root / 'freeze.json'),
                                                 protocol_sha256=sha(root / 'protocol.md')))
        state['phase'] = 'holdout-scoring'
        save()
        for seed, name in jobs:
            wait_worker('score', name, seed)
            state['jobs'][f'seed-{seed}/{name}'] = 'scored'
            save()
        summarize(root)
        state.update(status='completed', phase='completed', ended_utc=utc())
    except BaseException as exc:
        state.update(status='failed', error=repr(exc), ended_utc=utc())
        raise
    finally:
        save()


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('queue', 'preflight', 'train', 'score'))
    parser.add_argument('method', choices=('camera', *METHODS), nargs='?')
    parser.add_argument('--seed', type=int, choices=(0, 1), default=0)
    for flag in ('root', 'repo', 'camera-init', 'sonar-init', 'camera-parent', 'sonar-parent'):
        parser.add_argument(f'--{flag}', type=lambda x: Path(x).resolve())
    args = parser.parse_args()
    (queue if args.phase == 'queue' else worker)(args)
