"""Deploy and inspect the frozen budget comparison on the existing 5090 runner."""

from argparse import ArgumentParser
import base64
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
from uuid import uuid4

from deploy_recording_repartition_5090 import CONFIG, HOST, bash
from prepare_scene_baselines import sha


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'runs/recording-repartition-5890/sonar-label-budget'
BASE = '/root/wzl/recording-repartition-5890'
PLAN = ROOT / 'experiment/plans/sonar-label-budget-kd.md'


def deploy(attempt):
    remote = f'/root/wzl/sonar-label-budget-{attempt}'
    task = f'SonarLabelBudget{attempt.replace("-", "")}'
    local = RUN / attempt
    local.mkdir(exist_ok=False)
    code = Path(__file__).parent
    payload = [
        (file, f'tools/baselines/{file.name}') for file in [code / name for name in (
            'run_sonar_label_budget.py', 'run_sonar_label_budget.sh', 'recording_repartition_runtime.py')]
    ]
    payload += [(RUN / 'schedule.json.gz', 'schedule.json.gz'), (PLAN, 'protocol.md')]
    manifest = {remote_name: sha(local_file) for local_file, remote_name in payload}
    name = f'sonar-budget-{uuid4().hex}.tar'
    with tempfile.TemporaryDirectory() as directory:
        package = Path(directory) / name
        with tarfile.open(package, 'w') as archive:
            for local_file, remote_name in payload:
                archive.add(local_file, arcname=remote_name)
        subprocess.run(['scp', '-q', '-F', str(CONFIG), str(package), f'{HOST}:./{name}'],
                       check=True, timeout=120)
    proof = '\n'.join(f'{digest}  {remote_name}' for remote_name, digest in manifest.items())
    print(bash(f"""set -euo pipefail
mkdir {remote}
cd {remote}
tar -xf /mnt/c/Users/Administrator/{name}
rm -- /mnt/c/Users/Administrator/{name}
ln -s {BASE}/DataSet DataSet
sha256sum -c <<'SUMS'
{proof}
SUMS
bash -n tools/baselines/run_sonar_label_budget.sh
""").strip(), flush=True)
    file = local / 'deployment.json'
    file.write_text(json.dumps(dict(remote=remote, task=task, payload_sha256=manifest), indent=2) + '\n',
                    encoding='utf-8')
    sys.path.insert(0, str(ROOT / 'tools/maintenance'))
    from launch_5090_scheduled import powershell

    print(powershell(f"""$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$task = '{task}'
if (Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue) {{ throw 'Task already exists' }}
$prior = Get-ScheduledTask -TaskName 'SonarSBaseline4787'
$action = New-ScheduledTaskAction -Execute 'C:/Windows/System32/wsl.exe' -Argument '-d Ubuntu-22.04 -u root -e bash {remote}/tools/baselines/run_sonar_label_budget.sh {remote}'
Register-ScheduledTask -TaskName $task -Action $action -Principal $prior.Principal -Settings $prior.Settings | Out-Null
Start-ScheduledTask -TaskName $task
(Get-ScheduledTask -TaskName $task).State
""").strip())


def snapshot(attempt):
    local = RUN / attempt
    remote = json.loads((local / 'deployment.json').read_bytes())['remote']
    assert remote == f'/root/wzl/sonar-label-budget-{attempt}'
    print(bash(f"""cd {remote}
for f in launch-status.json preflight-summary.json */status.json; do
    if test -f "$f"; then echo "$f $(tr -d '\n' < "$f")"; fi
done
for log in *.log; do
    if test -f "$log"; then
        echo "$log"
        tail -n 8 "$log"
    fi
done
""").strip())


def pull(attempt):
    local = RUN / attempt
    remote = json.loads((local / 'deployment.json').read_bytes())['remote']
    assert remote == f'/root/wzl/sonar-label-budget-{attempt}'
    entries = bash(f"""cd {remote}
find . -maxdepth 4 -type f \\( -name status.json -o -name checks.json -o -name preflight-summary.json \\
    -o -name launch-status.json -o -name resolved_config.py -o -name metrics.json -o -name predictions.json \\
    -o -name 'rank_diagnostics_epoch*.json' -o -path './*.log' -o -path './tools/baselines/*' \\
    -o -name protocol.md \\) | sort
""").splitlines()
    for entry in entries:
        if not entry.startswith('./'):
            continue
        assert re.fullmatch(r'\./[a-zA-Z0-9._/-]+', entry) and '..' not in Path(entry).parts
        target = local / entry[2:]
        target.parent.mkdir(parents=True, exist_ok=True)
        data = base64.b64decode(bash(f'base64 -w0 {remote}/{entry[2:]}').strip(), validate=True)
        temp = target.with_suffix(target.suffix + '.partial')
        temp.write_bytes(data)
        temp.replace(target)
    print(local)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('deploy', 'snapshot', 'pull'))
    parser.add_argument('attempt')
    args = parser.parse_args()
    assert re.fullmatch('[a-zA-Z0-9-]+', args.attempt)
    {'deploy': deploy, 'snapshot': snapshot, 'pull': pull}[args.action](args.attempt)
