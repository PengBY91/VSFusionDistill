"""Deploy, inspect and collect the full Train2655 experiment queue on the 5090."""

from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from deploy_sonar_students_2655 import (
    AB, CAMERA, ENV, LIB, LIBRARY, LOCAL, REPO, ROOT, RUNNER, S_CHECKPOINT, TC,
    TASK as PRIOR_TASK, bash, install, powershell, read_remote, sha,
)


REMOTE = '/root/wzl/sonar-2655-combinations'
DEST = LOCAL / 'combinations'
PLAN = ROOT / 'experiment/plans/sonar-2655-combinations.md'
TASK = 'UXOSonar2655Combinations'
SCRIPTS = (RUNNER, 'sonar_2655_combinations_runtime.py', 'evaluate_sonar_test885.py',
           'train_sonar_2655_fusion_teacher.py', 'run_sonar_2655_combinations_queue.py')
SCORER = ROOT / 'tools/analysis/evaluate_sonar_2655_pair_fusion.py'


def deploy():
    DEST.mkdir(exist_ok=True)
    manifest = DEST / 'deployment.json'
    assert not manifest.exists(), 'The current queue already has a deployment receipt'
    payload = {f'scripts/{name}': LIBRARY / name for name in SCRIPTS}
    payload[f'scripts/{SCORER.name}'] = SCORER
    payload['protocol.md'] = PLAN
    for path in payload.values():
        if path.suffix == '.py':
            compile(path.read_bytes(), str(path), 'exec')
    with TemporaryDirectory() as tmp:
        run = Path(tmp) / 'run.sh'
        run.write_text(f'''#!/usr/bin/env bash
set -euo pipefail
cd {REMOTE}
exec > queue.log 2>&1
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
mkdir worker-tmp
export TMPDIR="$PWD/worker-tmp"
export PYTHONPATH="$PWD/scripts:{AB}/tools/baselines:{TC}/tools/baselines:{REPO}:{ENV}:{LIB}"
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec /usr/bin/python3 -B -u scripts/run_sonar_2655_combinations_queue.py \\
  --root "$PWD" --tc {TC} --ab {AB} --camera {CAMERA} --repo {REPO} --checkpoint {S_CHECKPOINT}
''', encoding='utf-8', newline='\n')
        payload['run.sh'] = run
        hashes = {name: sha(path) for name, path in payload.items()}
        verify = '\n'.join(f'test "$(sha256sum {REMOTE}/{name} | cut -d \' \' -f1)" = {digest}'
                           for name, digest in hashes.items())
        install(payload, f'''mkdir {REMOTE}
tar --no-same-owner -m -xf "$incoming" -C {REMOTE}
{verify}
bash -n {REMOTE}/run.sh
''')
    manifest.write_text(json.dumps(dict(remote=REMOTE, task=TASK, payload_sha256=hashes), indent=2) + '\n', encoding='utf-8')
    print(powershell(f'''$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$task = '{TASK}'
if (Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue) {{ throw 'Task already exists' }}
$prior = Get-ScheduledTask -TaskName '{PRIOR_TASK}'
$action = New-ScheduledTaskAction -Execute 'C:/Windows/System32/wsl.exe' -Argument '-d Ubuntu-22.04 -u root -e bash {REMOTE}/run.sh'
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Days 3)
Register-ScheduledTask -TaskName $task -Action $action -Principal $prior.Principal -Settings $settings | Out-Null
Start-ScheduledTask -TaskName $task
"task=$task state=$((Get-ScheduledTask -TaskName $task).State)"
''').strip(), flush=True)


def status(save=True):
    data = json.loads(bash(f'''cd {REMOTE}
/usr/bin/python3 -B - <<'PY'
import json
from pathlib import Path

def read(path):
    return json.loads(path.read_bytes()) if path.is_file() else {{}}

state = read(Path('queue-status.json'))
progress = {{}}
for seed in (0, 1):
    for name, phase in state.get(f'seed{{seed}}',{{}}).items():
        root = Path(f'seed-{{seed}}')/name
        branch = read(root/'train/status.json') or read(root/'preflight/status.json')
        if branch or phase.startswith('failed'):
            key = f'{{seed}}/{{name}}'
            progress[key] = {{k:branch[k] for k in ('status','updates','completed_epochs','error','val_pooled') if k in branch}}
            mode = 'train' if (root/'train.log').exists() else 'preflight'
            log = root/f'{{mode}}.log'
            if log.exists() and (phase.startswith('failed') or phase == 'training'):
                with log.open('rb') as handle:
                    handle.seek(max(0,log.stat().st_size-4096))
                    progress[key]['tail'] = handle.read().decode(errors='replace').splitlines()[-2:]
state['progress'] = progress
state['output_files'] = [name for name in ('paired-score-fusion/summary.json','fusion-teacher/summary.json',
                                         'seed-0-comparisons.json','seed-1-comparisons.json') if Path(name).is_file()]
print(json.dumps(state))
PY
'''))
    if save:
        (DEST / 'queue-status.json').write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    return data


def collect():
    current = status()
    names = current['output_files']
    if 'paired-score-fusion/summary.json' in names:
        names += [f'paired-score-fusion/{group}-{case}-predictions.json' for group in ('a','b','c')
                  for case in ('paired','permuted')]
    if not names:
        return
    for name, data in read_remote(REMOTE, names).items():
        destination = DEST / name
        destination.parent.mkdir(exist_ok=True)
        destination.write_bytes(data)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('deploy', 'status', 'collect'))
    action = parser.parse_args().command
    if action == 'status':
        print(json.dumps(status(), indent=2))
    else:
        {'deploy': deploy, 'collect': collect}[action]()
