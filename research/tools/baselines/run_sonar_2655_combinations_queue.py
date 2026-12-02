"""Run all frozen Train2655 combinations in bounded waves and save comparisons."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys

from prepare_scene_baselines import dump
from recording_repartition_runtime import read


WAVES = (('a-flip', 'c-flip', 'c-views'), ('c-views-flip', 'b-flip'),
         ('f',), ('f-views', 'f-flip', 'f-views-flip'))
REFERENCES = {
    'a-flip': ('a',), 'b-flip': ('b',), 'c-flip': ('c',), 'c-views': ('c',),
    'c-views-flip': ('c-views', 'c-flip'), 'f': ('c',), 'f-views': ('f',), 'f-flip': ('f',),
    'f-views-flip': ('f-views', 'f-flip'),
}
METRICS = ('mAP', 'AP50', 'AP75', 'AR1', 'AR10', 'AR100')


def utc():
    return datetime.now(timezone.utc).isoformat()


def run(args):
    root = args.root
    scripts = root / 'scripts'
    plan = root / 'protocol.md'
    fusion = root / 'fusion-teacher'
    state_path = root / 'queue-status.json'
    teacher_sha = read(args.tc / 't/train/status.json')['raw_sha256']
    state = dict(status='running', started_at=utc(), phase='paired-score-fusion',
                 seed0={name: 'queued' for wave in WAVES for name in wave}, seed1={})

    def save():
        draft = state_path.with_suffix('.tmp')
        dump(draft, state)
        draft.replace(state_path)

    def execute(command, log):
        with log.open('xb') as handle:
            return subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT).returncode

    def python(script):
        return [sys.executable, '-B', '-u', str(scripts / script)]

    def train_path(seed, name):
        return root / f'seed-{seed}' / name

    def command(seed, name, mode):
        source = 'c' if name.startswith('f') else name[0]
        destination = train_path(seed, name) / mode
        cmd = python('run_sonar_teacher_cmold_2655.py') + [mode, '--group', source, '--seed', str(seed),
             '--experiment', name, '--work-dir', str(destination), '--reference', str(args.tc),
             '--data', str(args.tc / 'data'), '--camera', str(args.camera), '--repo', str(args.repo),
             '--plan', str(plan), '--teacher-sha', teacher_sha, '--checkpoint', str(args.checkpoint)]
        if 'flip' in name:
            cmd.append('--mirror-sonar')
        if 'views' in name:
            cmd.append('--camera-multiview')
        if name.startswith('f'):
            cmd.extend(('--fusion-weights', str(fusion / 'fusion_teacher.pth')))
        return cmd

    def train_wave(seed, names):
        group_state = state[f'seed{seed}']
        if not names:
            return
        if any(name.startswith('f') for name in names) and state['fusion_teacher'] != 'completed':
            for name in names:
                group_state[name] = 'fusion_teacher_failed'
            save()
            return
        pending = []
        for name in names:
            path = train_path(seed, name)
            path.mkdir(parents=True)
            group_state[name] = 'preflight'
            save()
            code = execute(command(seed, name, 'preflight'), path / 'preflight.log')
            if code:
                group_state[name] = 'failed_preflight'
            else:
                ready = read(path / 'preflight/status.json')
                assert ready['status'] == 'preflight_passed'
                pending.append((name, ready['checks']['reserved_cuda_mib']))
                group_state[name] = 'ready'
            save()

        if pending:
            sampler_hashes = {read(train_path(seed, name) / 'preflight/status.json')['checks']['first_epoch_sampler_sha256']
                              for name, _ in pending}
            assert len(sampler_hashes) == 1 and next(iter(sampler_hashes)) == state.setdefault(
                f'seed{seed}_sampler_sha256', next(iter(sampler_hashes)))
        while pending:
            free = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free',
                    '--format=csv,noheader,nounits'], text=True))
            selected = []
            for name, memory in pending:
                if memory + 1536 <= free:
                    selected.append((name, memory))
                    free -= memory
            assert selected, 'No GPU memory for the next checked training arm'
            running = {}
            for name, _ in selected:
                with (train_path(seed, name) / 'train.log').open('xb') as handle:
                    running[name] = subprocess.Popen(command(seed, name, 'train'),
                                                     stdout=handle, stderr=subprocess.STDOUT)
                group_state[name] = 'training'
            save()
            for name, proc in running.items():
                code = proc.wait()
                if code:
                    group_state[name] = 'failed_train'
                else:
                    status = read(train_path(seed, name) / 'train/status.json')
                    assert (status['status'], status['updates'], status['completed_epochs']) == ('completed', 16600, 50)
                    group_state[name] = 'completed'
                save()
            pending = [arm for arm in pending if arm[0] not in running]

    def result(root, name):
        status = read(root / 'status.json')
        assert status['status'] == 'completed' and status['completed_epochs'] == 50 and status['updates'] == 16600
        metric = read(root / 'monitor_val_actual_raw_epoch050/metrics.json')
        assert metric['counts']['images'] == metric['counts']['gt'] == 885 and metric['pooled'] == status['val_pooled']
        return dict(name=name, root=str(root), weights_sha256=status['raw_sha256'], metrics=metric)

    def comparison(seed):
        measured = {name: result(train_path(seed, name) / 'train', name)
                    for name, label in state[f'seed{seed}'].items() if label == 'completed'}
        if seed == 0:
            measured.update({name: result(path / f'{name}/train', name)
                             for name, path in (('a', args.ab), ('b', args.ab), ('c', args.tc))})
        deltas = {name: {ref: {k: measured[name]['metrics']['pooled'][k] - measured[ref]['metrics']['pooled'][k] for k in METRICS}
                         for ref in refs if ref in measured}
                  for name, refs in REFERENCES.items() if name in measured}
        dump(root / f'seed-{seed}-comparisons.json', dict(seed=seed, results=measured, deltas=deltas))
        return deltas

    save()
    try:
        code = execute(python('evaluate_sonar_2655_pair_fusion.py') + ['--tc', str(args.tc), '--ab', str(args.ab),
                       '--camera', str(args.camera), '--output', str(root / 'paired-score-fusion')], root / 'paired-score-fusion.log')
        state['paired_score_fusion'] = 'failed' if code else 'completed'
        state['fusion_teacher'] = 'queued'
        for index, wave in enumerate(WAVES, start=1):
            if wave == ('f',):
                state.update(phase='fusion-teacher', fusion_teacher='training')
                save()
                call = python('train_sonar_2655_fusion_teacher.py') + ['--tc', str(args.tc), '--camera', str(args.camera),
                       '--repo', str(args.repo), '--plan', str(plan)]
                preflight = execute(call + ['--output', str(root / 'fusion-preflight'), '--preflight'], root / 'fusion-preflight.log')
                code = preflight or execute(call + ['--output', str(fusion)], root / 'fusion-teacher.log')
                state['fusion_teacher'] = 'failed' if code else 'completed'
                save()
            state['phase'] = f'seed0-wave{index}'
            save()
            train_wave(0, wave)
            comparison(0)
        first = comparison(0)
        selected = {name for name, refs in first.items() if len(refs) == len(REFERENCES[name]) and all(
            delta['mAP'] > 0 and delta['AP75'] >= 0 for delta in refs.values())}
        required = selected | {'a', 'b', 'c'}
        while True:
            expanded = required | {ref for name in required for ref in REFERENCES.get(name, ())}
            if expanded == required:
                break
            required = expanded
        state['seed1_selected'] = sorted(selected)
        state['seed1'] = {name: 'queued' for name in sorted(required)}
        state['phase'] = 'seed1'
        save()
        train_wave(1, ('a', 'b', 'c'))
        for wave in WAVES:
            train_wave(1, tuple(name for name in wave if name in required))
            comparison(1)
        done = (state['paired_score_fusion'] == state['fusion_teacher'] == 'completed'
                and all(value == 'completed' for seed in ('seed0', 'seed1') for value in state[seed].values()))
        state.update(status='completed' if done else 'completed_with_failures', ended_at=utc())
    except BaseException as exc:
        state.update(status='failed', error=repr(exc), ended_at=utc())
        raise
    finally:
        save()


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('root', 'tc', 'ab', 'camera', 'repo', 'checkpoint'):
        cli.add_argument(f'--{name}', required=True, type=lambda value: Path(value).resolve())
    run(cli.parse_args())
