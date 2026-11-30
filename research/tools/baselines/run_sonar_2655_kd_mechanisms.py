"""Run two scoped KD comparisons and summarize completed Val885 evidence."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from math import isclose
from pathlib import Path
from statistics import mean
import subprocess
import sys
from time import sleep

from prepare_scene_baselines import dump, sha
from recording_repartition_runtime import read


OPTIONS = {
    'c-obj-flip': ('--kd-branch', 'obj'),
    'c-cls-flip': ('--kd-branch', 'cls'),
    'sonar-m-rank-flip': ('--acoustic-rank-teacher',),
    'sonar-m-calibrated-rank-flip': ('--acoustic-rank-teacher',),
}
REFERENCES = (
    ('c-flip', 'a-flip'),
    ('c-obj-flip', 'a-flip'), ('c-cls-flip', 'a-flip'),
    ('c-obj-flip', 'c-flip'), ('c-cls-flip', 'c-flip'),
    ('c-cls-flip', 'c-obj-flip'),
    ('sonar-m-rank-flip', 'a-flip'),
    ('sonar-m-calibrated-rank-flip', 'sonar-m-rank-flip'),
    ('f-flip', 'sonar-m-calibrated-rank-flip'), ('f-flip', 'sonar-m-rank-flip'),
)
METRICS = ('mAP', 'AP50', 'AP75', 'AR1', 'AR10', 'AR100')


def utc():
    return datetime.now(timezone.utc).isoformat()


def job_id(seed, name):
    return f'seed-{seed}/{name}'


def atomic(path, document):
    temp = path.with_suffix('.tmp')
    dump(temp, document)
    temp.replace(path)


def summarize(root, previous, state):
    per_seed = {}
    for seed in (0, 1):
        jobs = {}
        for name in ('a-flip', 'c-flip', 'f-flip', *OPTIONS):
            key = job_id(seed, name)
            fresh = name in OPTIONS
            if fresh and state['jobs'][key] != 'completed':
                continue
            train = (root if fresh else previous) / key / 'train'
            status = read(train / 'status.json')
            assert (status['status'], status['seed'], status['updates'], status['completed_epochs']) == (
                'completed', seed, 16600, 50)
            metrics = read(train / 'monitor_val_actual_raw_epoch050/metrics.json')
            assert metrics['counts']['images'] == metrics['counts']['gt'] == 885
            assert status['val_pooled'] == metrics['pooled']
            assert sha(train / 'raw_epoch_50.pth') == status['raw_sha256']
            targets = {str(epoch): read(train / f'actual-kd-targets-{epoch:02d}.json')
                       for epoch in (1, 10, 20, 30, 40, 50)} if fresh else {}
            jobs[name] = dict(metrics=metrics, raw_sha256=status['raw_sha256'], targets=targets, fresh=fresh)
        per_seed[str(seed)] = jobs
    comparisons = []
    for name, ref in REFERENCES:
        seeds = {}
        for seed, rows in per_seed.items():
            if name in rows and ref in rows:
                after, before = rows[name]['metrics'], rows[ref]['metrics']
                assert after['per_class'].keys() == before['per_class'].keys()
                assert after['per_recording'].keys() == before['per_recording'].keys()
                deltas = {metric: after['pooled'][metric] - before['pooled'][metric] for metric in METRICS}
                deltas['per_class_mAP'] = {k: row['mAP'] - before['per_class'][k]['mAP']
                                          for k, row in after['per_class'].items()}
                deltas['per_recording_mAP'] = {k: row['metrics']['mAP'] - before['per_recording'][k]['metrics']['mAP']
                                              for k, row in after['per_recording'].items()}
                seeds[seed] = deltas
        if seeds:
            comparisons.append(dict(method=name, reference=ref, seeds=seeds,
                                    mean={k: mean(values[k] for values in seeds.values()) for k in METRICS}))
    atomic(root / 'comparisons.json', dict(split='original-sonar Val885', groups=per_seed, comparisons=comparisons))


def run(args):
    root = args.root
    plan = root / 'protocol.md'
    scripts = root / 'scripts'
    head_dir = root / 'acoustic-calibration'
    state_path = root / 'status.json'
    options = [(seed, name) for seed in (0, 1) for name in OPTIONS]
    state = dict(status='running', started_utc=utc(), calibration='queued',
                 jobs={job_id(seed, name): 'queued' for seed, name in options}, errors={})
    teacher_hash = read(args.tc / 't/train/status.json')['raw_sha256']

    def save():
        state['updated_utc'] = utc()
        atomic(state_path, state)

    def start(script, arguments, log):
        with log.open('xb') as stream:
            return subprocess.Popen([sys.executable, '-B', '-u', str(scripts / script), *map(str, arguments)],
                                    stdout=stream, stderr=subprocess.STDOUT)

    def command(seed, name, phase):
        work = root / job_id(seed, name) / phase
        flags = [phase, '--group', 'c', '--seed', seed, '--experiment', name, '--work-dir', work,
                 '--reference', args.tc, '--data', args.tc / 'data', '--camera', args.camera, '--repo', args.repo,
                 '--plan', plan, '--teacher-sha', teacher_hash, '--checkpoint', args.checkpoint,
                 '--mirror-sonar', '--audit-kd-targets', *OPTIONS[name]]
        if name == 'sonar-m-calibrated-rank-flip':
            flags += ['--fusion-weights', head_dir / 'fusion_teacher.pth']
        return start('run_sonar_teacher_cmold_2655.py', flags, work.with_suffix('.log'))

    def check_preflight(seed, name):
        key = job_id(seed, name)
        path = root / key
        path.mkdir(parents=True)
        state['jobs'][key] = 'preflight'
        save()
        code = command(seed, name, 'preflight').wait()
        if code:
            state['jobs'][key] = 'failed_preflight'
            state['errors'][key] = f'preflight exit {code}'
            save()
            return None
        checked = read(path / 'preflight/status.json')
        before = read(args.previous / job_id(seed, 'c-flip') / 'preflight/status.json')['checks']
        assert checked['status'] == 'preflight_passed'
        record = checked['checks']
        assert record['first_epoch_sampler_sha256'] == before['first_epoch_sampler_sha256']
        for batch in ('full', 'tail'):
            assert record[f'{batch}_mirrors'] == before[f'{batch}_mirrors']
            det = record[f'{batch}_hard_losses']
            baseline = before[f'{batch}_hard_losses']
            assert det.keys() == baseline.keys() and all(isclose(det[k], baseline[k], rel_tol=1e-5, abs_tol=1e-5) for k in det)
        state['jobs'][key] = 'ready'
        save()
        return record['reserved_cuda_mib']

    def train_wave(wave):
        pending = []
        for seed, name in wave:
            reserved = check_preflight(seed, name)
            if reserved is not None:
                pending.append((seed, name, reserved))
        while pending:
            free = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free',
                                                '--format=csv,noheader,nounits'], text=True))
            budget = free - 4096
            running = {}
            for seed, name, reserved in pending:
                if reserved <= budget:
                    budget -= reserved
                    key = job_id(seed, name)
                    running[key] = command(seed, name, 'train')
                    state['jobs'][key] = 'training'
            assert running, f'Insufficient 5090 memory, free {free} MiB'
            pending = [row for row in pending if job_id(*row[:2]) not in running]
            save()
            while running:
                for key, process in tuple(running.items()):
                    code = process.poll()
                    if code is None:
                        continue
                    if code:
                        state['jobs'][key] = 'failed_train'
                        state['errors'][key] = f'training exit {code}'
                    else:
                        state['jobs'][key] = 'completed'
                    del running[key]
                    save()
                if running:
                    sleep(5)
            summarize(root, args.previous, state)

    def start_fit(log):
        return start('train_sonar_2655_fusion_teacher.py',
                     ['--tc', args.tc, '--camera', args.camera, '--repo', args.repo, '--output', head_dir,
                      '--plan', plan, '--acoustic-only'], root / log)

    if args.recover_calibration:
        recovery = root / 'calibration-recovery.json'
        assert not recovery.exists() and not head_dir.exists()
        atomic(recovery, dict(status='fitting', started_utc=utc()))
        code = start_fit('acoustic-calibration-retry.log').wait()
        atomic(recovery, dict(status='failed' if code else 'waiting_for_independent_waves', finished_fit_utc=utc(),
                              fit_exit=code))
        assert not code, 'Calibration retry failed'
        while read(state_path)['status'] == 'running':
            sleep(20)
        state = read(state_path)
        assert state['status'] in ('completed_with_failures', 'failed') and 'calibration' in state['errors']
        atomic(root / 'status-before-calibration-recovery.json', state)
        state.update(status='running', calibration='fitting')
        del state['errors']['calibration']
        state.pop('ended_utc', None)
        atomic(recovery, dict(status='training_calibrated_students', started_utc=utc()))
    save()
    try:
        independent = tuple(name for name in OPTIONS if 'calibrated' not in name)
        if not args.recover_calibration:
            fit = start_fit('acoustic-calibration.log')
            state['calibration'] = 'fitting'
            save()
            train_wave([(0, name) for name in independent])
            code = fit.wait()
        if code:
            state['calibration'] = 'failed'
            state['errors']['calibration'] = f'head fitting exit {code}'
        else:
            baseline = read(args.previous / 'fusion-teacher/summary.json')
            fitted = read(head_dir / 'summary.json')
            assert fitted['status'] == 'completed' and fitted['acoustic_only']
            assert sha(head_dir / 'fusion_teacher.pth') == fitted['weight_sha256']
            assert all(fitted[k] == baseline[k] for k in ('train_images', 'train_candidates', 'positives'))
            state['calibration'] = 'completed'
        save()
        if not args.recover_calibration:
            train_wave([(1, name) for name in independent])
        calibrated = 'sonar-m-calibrated-rank-flip'
        if not code:
            train_wave([(0, calibrated), (1, calibrated)])
        else:
            for seed in (0, 1):
                state['jobs'][job_id(seed, calibrated)] = 'blocked_by_calibration'
        summarize(root, args.previous, state)
        state['status'] = 'completed' if not state['errors'] else 'completed_with_failures'
    except Exception as exc:
        state['status'] = 'failed'
        state['errors']['queue'] = repr(exc)
        raise
    finally:
        state['ended_utc'] = utc()
        save()
        if args.recover_calibration:
            atomic(recovery, dict(status=state['status'], ended_utc=state['ended_utc']))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('root', 'previous', 'tc', 'camera', 'repo', 'checkpoint'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--recover-calibration', action='store_true')
    run(parser.parse_args())
