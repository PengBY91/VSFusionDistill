"""Freeze, run and collect the Test885 scoring of completed sonar students."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from deploy_sonar_2655_combinations import DEST, REMOTE, TASK as TRAINING_TASK, status as training_status
from deploy_sonar_students_2655 import (
    AB, ENV, LIB, LIBRARY, REPO, ROOT, TC, TEST, bash, install, powershell, read_remote, sha,
)


PLAN = ROOT / 'experiment/plans/sonar-2655-combinations-test885.md'
WORKER = LIBRARY / 'run_sonar_2655_combinations_test885.py'
OUTPUT = DEST / 'test885'
JOB = f'{REMOTE}/test885'
TASK = 'UXOSonar2655CombinationsTest885'
PAIRED = ('a', 'b', 'c', 'c-views', 'f', 'a-flip', 'b-flip', 'c-flip', 'c-views-flip', 'f-flip')
SEED_ZERO_ONLY = ('f-views', 'f-views-flip')


def read(path):
    return json.loads(path.read_bytes())


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert path.read_bytes() == payload, f'Existing artifact differs: {path}'
    else:
        path.write_bytes(payload)


def freeze():
    queue = training_status(save=True)
    assert queue['status'] == 'completed'
    groups = {}
    paths = {}
    for seed in (0, 1):
        doc = read(DEST / f'seed-{seed}-comparisons.json')
        expected = set(PAIRED) | (set(SEED_ZERO_ONLY) if seed == 0 else set())
        assert set(doc['results']) == expected
        for name, item in doc['results'].items():
            key = f'seed-{seed}/{name}'
            train = item['root']
            reused = seed == 0 and name in ('a', 'b', 'c')
            assert train == (f'{TC if name == "c" else AB}/{name}/train' if reused else f'{REMOTE}/{key}/train')
            paths[key] = train
            groups[key] = dict(seed=seed, name=name, train=train, reused=reused, weights_sha256=item['weights_sha256'],
                               val=item['metrics']['pooled'])
    found = json.loads(bash(f'''/usr/bin/python3 -B - <<'PY'
from hashlib import sha256
from pathlib import Path
import json
result = {{}}
for key, train in {paths!r}.items():
    directory = Path(train)
    result[key] = dict(status=json.loads((directory / 'status.json').read_bytes()),
                       config=sha256((directory / 'resolved_config.py').read_bytes()).hexdigest())
print(json.dumps(result))
PY
'''))
    original = read(DEST.parent / 'test885/freeze.json')
    for key, row in groups.items():
        source = found[key]['status']
        assert (source['status'], source['updates'], source['completed_epochs'], source['seed']) == (
            'completed', 16600, 50, row['seed'])
        assert source['source_freeze_sha256'] == original['source_freeze_sha256']
        assert source['raw_sha256'] == row.pop('weights_sha256') and source['val_pooled'] == row['val']
        row['files'] = {'raw_epoch_50.pth': source['raw_sha256'], 'epoch_50.pth': source['checkpoint_sha256'],
                        'resolved_config.py': found[key]['config']}
        if row['reused']:
            prior = read(DEST.parent / 'test885' / row['name'] / 'completion.json')
            assert prior['weights'] == row['files'] and prior['train'] == row['train']
    assert len(groups) == 22 and sum(row['reused'] for row in groups.values()) == 3
    manifest = dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(), previous_test=TEST,
                    original_freeze=original, val_root=f'{TC}/data', repo=REPO,
                    paired_methods=PAIRED, seed_zero_only=SEED_ZERO_ONLY, plan_sha256=sha(PLAN),
                    worker_sha256=sha(WORKER), groups=groups)
    filename = OUTPUT / 'freeze.json'
    write(filename, (json.dumps(manifest, indent=2) + '\n').encode())
    return filename


def start():
    manifest = OUTPUT / 'freeze.json'
    if not manifest.exists():
        manifest = freeze()
    else:
        frozen = read(manifest)
        assert frozen['plan_sha256'] == sha(PLAN) and frozen['worker_sha256'] == sha(WORKER)
    with TemporaryDirectory() as temp:
        launcher = Path(temp) / 'run.sh'
        launcher.write_text(f'''#!/bin/bash
set -euo pipefail
cd {JOB}
exec >> worker.log 2>&1
export PYTHONPATH="{REMOTE}/scripts:{AB}/tools/baselines:{TC}/tools/baselines:{REPO}:{ENV}:{LIB}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec /usr/bin/python3 -B -u worker.py "$PWD"
''', encoding='utf-8', newline='\n')
        payload = {'run.sh': launcher, 'freeze.json': manifest, 'worker.py': WORKER, 'protocol.md': PLAN}
        check = '\n'.join(f'test "$(sha256sum {JOB}/{name} | cut -d \' \' -f1)" = {sha(path)}'
                          for name, path in payload.items())
        if bash(f'test ! -e {JOB} && echo missing || echo exists').strip() == 'missing':
            install(payload, f'''mkdir {JOB}
tar --no-same-owner -m -xf "$incoming" -C {JOB}
{check}
bash -n {JOB}/run.sh
''')
        else:
            bash(check)
    print(powershell(f'''$ErrorActionPreference = 'Stop'
$task = '{TASK}'
if (-not (Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue)) {{
    $prior = Get-ScheduledTask -TaskName '{TRAINING_TASK}'
    $action = New-ScheduledTaskAction -Execute 'C:/Windows/System32/wsl.exe' -Argument '-d Ubuntu-22.04 -u root -e bash {JOB}/run.sh'
    $settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Hours 4)
    Register-ScheduledTask -TaskName $task -Action $action -Principal $prior.Principal -Settings $settings | Out-Null
    Start-ScheduledTask -TaskName $task
}}
"task=$task state=$((Get-ScheduledTask -TaskName $task).State)"
''').strip(), flush=True)


def inspect():
    remote = bash(f'''cd {JOB}
if [[ -f status.json ]]; then cat status.json; elif [[ -f worker.log ]]; then tail -25 worker.log; else echo '{{"status":"starting"}}'; fi
''')
    print(remote.strip(), flush=True)


def collect():
    package = read_remote(JOB, ('freeze.json', 'status.json', 'verified.json'))
    assert json.loads(package['status.json'])['status'] == 'completed'
    write(OUTPUT / 'freeze.json', package['freeze.json'])
    manifest = json.loads(package['freeze.json'])
    summary = json.loads(package['verified.json'])
    assert summary['freeze_sha256'] == sha(OUTPUT / 'freeze.json')
    assert manifest['groups'].keys() == summary['results'].keys()

    def fetch(item):
        key, result = item
        if result['reused']:
            location = DEST.parent / 'test885' / manifest['groups'][key]['name']
        else:
            location = OUTPUT / key
            files = ('metrics.json', 'predictions.json', 'completion.json', 'val885-check/metrics.json')
            for name, content in read_remote(f'{JOB}/{key}', files).items():
                write(location / name, content)
        for name in ('metrics', 'predictions'):
            assert sha(location / f'{name}.json') == result[f'{name}_sha256'], (key, name)
        assert result['independent_replay']

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, summary['results'].items()))
    for name in ('status.json', 'verified.json'):
        write(OUTPUT / name, package[name])
    print(f"Collected {len(summary['results'])} verified students to {OUTPUT}")


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('start', 'status', 'collect'))
    {'start': start, 'status': inspect, 'collect': collect}[parser.parse_args().action]()
