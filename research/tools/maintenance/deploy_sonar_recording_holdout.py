"""Deploy, monitor and collect the 110049 recording holdout on the 5090."""

from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from deploy_camera_teacher_6_2_2 import CKPT as CAMERA_INIT, SOURCE
from deploy_sonar_2655_kd_mechanisms import TASK as PREVIOUS_TASK
from deploy_sonar_students_2655 import (
    AB, CAMERA, ENV, LIB, LIBRARY, LOCAL, REPO, ROOT, S_CHECKPOINT, TC, bash, install, powershell, read_remote, sha,
)
from prepare_scene_baselines import dump
from recording_holdout_110049 import METHODS, freeze


REMOTE = '/root/wzl/sonar-110049-holdout'
DEST = LOCAL / 'recording-holdout-110049'
TASK = 'UXOSonar110049RecordingHoldout'
PLAN = ROOT / 'experiment/plans/sonar-110049-recording-holdout.md'
RUNNER = 'run_sonar_recording_holdout.py'
FILES = (RUNNER, 'recording_holdout_110049.py', 'run_sonar_teacher_cmold_2655.py', 'run_camera_teacher_6_2_2.py',
         'run_sonar_2655_kd_mechanisms.py', 'sonar_2655_combinations_runtime.py', 'evaluate_sonar_test885.py')


def launch():
    print(powershell(f'''$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$prior = Get-ScheduledTask -TaskName '{PREVIOUS_TASK}'
$task = '{TASK}'
if (Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue) {{ throw 'Task already exists' }}
$action = New-ScheduledTaskAction -Execute 'C:/Windows/System32/wsl.exe' -Argument '-d Ubuntu-22.04 -u root -e bash {REMOTE}/run.sh'
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Days 2)
Register-ScheduledTask -TaskName $task -Action $action -Principal $prior.Principal -Settings $settings | Out-Null
Start-ScheduledTask -TaskName $task
"task=$task state=$((Get-ScheduledTask -TaskName $task).State)"
''').strip(), flush=True)


def deploy():
    DEST.mkdir(parents=True, exist_ok=True)
    receipt = DEST / 'deployment.json'
    assert not receipt.exists(), 'This holdout already has a deployment'
    frozen = DEST / 'freeze.json'
    value = freeze(SOURCE, PLAN)
    if frozen.exists():
        assert json.loads(frozen.read_bytes()) == value, 'Freeze would change'
    else:
        dump(frozen, value)
    payload = {f'scripts/{name}': LIBRARY / name for name in FILES}
    evaluator = ROOT / 'tools/analysis/evaluate_sonar_recording_holdout.py'
    payload[f'scripts/{evaluator.name}'] = evaluator
    for file in payload.values():
        compile(file.read_bytes(), str(file), 'exec')
    payload.update({'protocol.md': PLAN, 'freeze.json': frozen})
    with TemporaryDirectory() as temporary:
        launcher = Path(temporary) / 'run.sh'
        launcher.write_text(f'''#!/bin/bash
set -euo pipefail
cd {REMOTE}
exec > queue.log 2>&1
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
export PYTHONPATH="$PWD/scripts:{AB}/tools/baselines:{TC}/tools/baselines:{REPO}:{ENV}:{LIB}"
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p worker-tmp
export TMPDIR="$PWD/worker-tmp"
exec /usr/bin/python3 -B -u scripts/{RUNNER} queue \\
 --root "$PWD" --repo {REPO} --camera-init {CAMERA_INIT} --sonar-init {S_CHECKPOINT} \\
 --camera-parent {CAMERA}/data --sonar-parent {TC}/data
''', encoding='utf-8', newline='\n')
        payload['run.sh'] = launcher
        hashes = {name: sha(path) for name, path in payload.items()}
        checks = '\n'.join(f'test "$(sha256sum {REMOTE}/{name} | cut -d \' \' -f1)" = {digest}'
                           for name, digest in hashes.items())
        install(payload, f'''mkdir {REMOTE}
tar --no-same-owner -m -xf "$incoming" -C {REMOTE}
{checks}
bash -n {REMOTE}/run.sh
''')
    dump(receipt, dict(remote=REMOTE, task=TASK, payload_sha256=hashes))
    launch()


def status():
    return json.loads(bash(f'''cd {REMOTE}
/usr/bin/python3 -B - <<'PY'
import json
from pathlib import Path

def load(path):
    return json.loads(path.read_bytes()) if path.is_file() else {{}}

state = load(Path('status.json')) or dict(status='starting',jobs={{}})
state['progress'] = {{}}
for key in ('camera-teacher', *state['jobs']):
    branch = Path(key)
    for phase in ('train','preflight'):
        result = load(branch / phase / 'status.json')
        if result:
            state['progress'][key] = {{name: result[name] for name in ('status','updates','completed_epochs','error') if name in result}}
            break
if state.get('status') in ('starting','failed'):
    logs = [Path('queue.log'),*Path('camera-teacher').glob('*.log'),*Path().glob('seed-*/*/*.log')]
    state['log_tails'] = {{str(path): path.read_text(errors='replace').splitlines()[-12:]
                         for path in sorted((p for p in logs if p.is_file()),key=lambda p:p.stat().st_mtime)[-4:]}}
print(json.dumps(state))
PY
'''))


def collect():
    state = status()
    dump(DEST / 'status.json', state)
    if state['status'] != 'completed':
        print(json.dumps(state, indent=2))
        return
    groups = ['status.json', 'weights-freeze.json', 'comparisons.json', 'holdout-data/sonar-holdout-coco.json',
              'camera-teacher/train/status.json', 'camera-teacher/train/resolved_config.py']
    for seed in (0, 1):
        for name in METHODS:
            branch = f'seed-{seed}/{name}'
            for file in ('preflight/status.json', 'train/status.json', 'train/inputs.json', 'train/resolved_config.py',
                         'holdout/summary.json', 'holdout/metrics.json', 'holdout/predictions.json',
                         'train/monitor_val_actual_raw_epoch050/metrics.json'):
                groups.append(f'{branch}/{file}')
    for n in range(0, len(groups), 12):
        for name, content in read_remote(REMOTE, tuple(groups[n:n+12])).items():
            path = DEST / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
    print(json.dumps(state, indent=2))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('deploy', 'launch', 'status', 'collect'))
    command = parser.parse_args().command
    if command == 'status':
        print(json.dumps(status(), indent=2))
    else:
        {'deploy': deploy, 'launch': launch, 'collect': collect}[command]()
