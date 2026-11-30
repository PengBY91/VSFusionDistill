"""Deploy and inspect the two Train2655 mechanism experiments on the 5090."""

from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from deploy_sonar_2655_combinations import REMOTE as PREVIOUS, TASK as PREVIOUS_TASK
from deploy_sonar_students_2655 import (
    AB, CAMERA, ENV, LIB, LIBRARY, LOCAL, REPO, ROOT, S_CHECKPOINT, TC, bash, install, powershell, read_remote, sha,
)


REMOTE = '/root/wzl/sonar-2655-kd-mechanisms'
DEST = LOCAL / 'kd-mechanisms'
TASK = 'UXOSonar2655KDMechanisms'
PLAN = ROOT / 'experiment/plans/sonar-2655-kd-mechanisms.md'
FILES = ('run_sonar_teacher_cmold_2655.py', 'sonar_2655_combinations_runtime.py',
         'train_sonar_2655_fusion_teacher.py', 'run_sonar_2655_kd_mechanisms.py', 'evaluate_sonar_test885.py')


def deploy():
    DEST.mkdir(parents=True, exist_ok=True)
    receipt = DEST / 'deployment.json'
    assert not receipt.exists(), 'Mechanism queue already deployed'
    payload = {f'scripts/{name}': LIBRARY / name for name in FILES}
    for file in payload.values():
        compile(file.read_bytes(), str(file), 'exec')
    payload['protocol.md'] = PLAN
    with TemporaryDirectory() as temporary:
        launcher = Path(temporary) / 'run.sh'
        launcher.write_text(f'''#!/bin/bash
set -euo pipefail
cd {REMOTE}
exec > queue.log 2>&1
export PYTHONPATH="$PWD/scripts:{AB}/tools/baselines:{TC}/tools/baselines:{REPO}:{ENV}:{LIB}"
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec /usr/bin/python3 -B -u scripts/run_sonar_2655_kd_mechanisms.py \\
 --root "$PWD" --previous {PREVIOUS} --tc {TC} --camera {CAMERA} --repo {REPO} --checkpoint {S_CHECKPOINT}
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
    receipt.write_text(json.dumps(dict(remote=REMOTE, task=TASK, payload_sha256=hashes), indent=2) + '\n', encoding='utf-8')
    print(powershell(f'''$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$task = '{TASK}'
if (Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue) {{ throw 'Task already exists' }}
$prior = Get-ScheduledTask -TaskName '{PREVIOUS_TASK}'
$action = New-ScheduledTaskAction -Execute 'C:/Windows/System32/wsl.exe' -Argument '-d Ubuntu-22.04 -u root -e bash {REMOTE}/run.sh'
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Days 2)
Register-ScheduledTask -TaskName $task -Action $action -Principal $prior.Principal -Settings $settings | Out-Null
Start-ScheduledTask -TaskName $task
"task=$task state=$((Get-ScheduledTask -TaskName $task).State)"
''').strip(), flush=True)


def status():
    return json.loads(bash(f'''cd {REMOTE}
/usr/bin/python3 -B - <<'PY'
import json
from pathlib import Path

path = Path('status.json')
state = json.loads(path.read_bytes()) if path.is_file() else dict(status='starting', jobs={{}}, errors={{}})
state['progress'] = {{}}
for job, phase in state['jobs'].items():
    branch = Path(job) / ('preflight' if 'preflight' in phase else 'train')
    if (branch / 'status.json').is_file():
        value = json.loads((branch / 'status.json').read_bytes())
        state['progress'][job] = {{key: value[key] for key in ('status','updates','completed_epochs','val_pooled','error') if key in value}}
    if 'failed' in phase:
        log = branch.with_suffix('.log')
        if log.is_file():
            state['progress'].setdefault(job, {{}})['error_tail'] = log.read_text(errors='replace').splitlines()[-9:]
if state.get('calibration') == 'fitting' and Path('acoustic-calibration/summary.json').is_file():
    state['calibration_artifact_ready'] = True
if Path('calibration-recovery.json').is_file():
    state['calibration_recovery'] = json.loads(Path('calibration-recovery.json').read_bytes())
if state.get('status') in ('failed', 'starting') or state.get('calibration') == 'failed':
    state['log_tail'] = {{name: Path(name).read_text(errors='replace').splitlines()[-12:] for name in
                         ('queue.log','acoustic-calibration.log') if Path(name).is_file()}}
print(json.dumps(state))
PY
'''))


def collect():
    state = status()
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / 'status.json').write_text(json.dumps(state, indent=2) + '\n', encoding='utf-8')
    for path in ('comparisons.json', 'acoustic-calibration/summary.json', 'status-before-calibration-recovery.json'):
        if bash(f'test -f {REMOTE}/{path} && echo ready || true').strip() == 'ready':
            content = read_remote(REMOTE, (path,))[path]
            output = DEST / path
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(content)
    print(json.dumps(state, indent=2), flush=True)


def recover_calibration():
    recovery = f'{REMOTE}/recovery'
    task = f'{TASK}CalibrationRecovery'
    script = LIBRARY / 'run_sonar_2655_kd_mechanisms.py'
    with TemporaryDirectory() as temporary:
        launcher = Path(temporary) / 'run.sh'
        launcher.write_text(f'''#!/bin/bash
set -euo pipefail
cd {REMOTE}
exec > calibration-recovery.log 2>&1
export PYTHONPATH="$PWD/scripts:{PREVIOUS}/scripts:{AB}/tools/baselines:{TC}/tools/baselines:{REPO}:{ENV}:{LIB}"
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec /usr/bin/python3 -B -u {recovery}/queue.py --recover-calibration \\
 --root "$PWD" --previous {PREVIOUS} --tc {TC} --camera {CAMERA} --repo {REPO} --checkpoint {S_CHECKPOINT}
''', encoding='utf-8', newline='\n')
        install({'queue.py': script, 'run.sh': launcher}, f'''test ! -e {REMOTE}/calibration-recovery.json
mkdir {recovery}
tar --no-same-owner -m -xf "$incoming" -C {recovery}
test "$(sha256sum {recovery}/queue.py | cut -d ' ' -f1)" = {sha(script)}
bash -n {recovery}/run.sh
''')
    (DEST / 'calibration-recovery-deployment.json').write_text(json.dumps(dict(remote=recovery, task=task,
        queue_sha256=sha(script), dependency=f'{PREVIOUS}/scripts/evaluate_sonar_test885.py'), indent=2) + '\n')
    print(powershell(f'''$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$prior = Get-ScheduledTask -TaskName '{TASK}'
$action = New-ScheduledTaskAction -Execute 'C:/Windows/System32/wsl.exe' -Argument '-d Ubuntu-22.04 -u root -e bash {recovery}/run.sh'
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Days 2)
Register-ScheduledTask -TaskName '{task}' -Action $action -Principal $prior.Principal -Settings $settings | Out-Null
Start-ScheduledTask -TaskName '{task}'
"task={task} state=$((Get-ScheduledTask -TaskName '{task}').State)"
''').strip(), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('deploy', 'status', 'collect', 'recover-calibration'))
    action = parser.parse_args().action
    if action == 'status':
        print(json.dumps(status(), indent=2), flush=True)
    else:
        {'deploy': deploy, 'collect': collect, 'recover-calibration': recover_calibration}[action]()
