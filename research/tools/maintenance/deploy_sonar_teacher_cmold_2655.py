"""Launch and inspect T and C on the same 5090 using an existing Windows task principal."""

from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from uuid import uuid4

from deploy_camera_teacher_6_2_2 import CKPT as M_CHECKPOINT, CONFIG, ENV, HOST, LIB, REMOTE as CAMERA, REPO, ROOT, SOURCE, bash, sha
from launch_5090_scheduled import powershell


NAME = 'sonar-teacher-cmold-2655'
LOCAL = ROOT / 'runs' / NAME
REMOTE = f'/root/wzl/{NAME}'
PLAN = ROOT / 'experiment/plans/sonar-teacher-cmold-2655.md'
TASK = 'UXOSonarTeacherCMOLD2655'
S_CHECKPOINT = '/root/wzl/sonar_s_baseline_4787/assets/checkpoints/yolox_s_coco.pth'
LIBRARY = ROOT / 'tools/baselines'
RUNNER = 'run_sonar_teacher_cmold_2655.py'
DEPENDENCIES = (RUNNER, 'run_camera_teacher_6_2_2.py', 'run_compact_sonar_s_student.py', 'run_rank_kd_4787.py',
                'rank_kd_runtime.py', 'run_scene_baseline.py', 'scene_baseline_runtime.py', 'scene_stratified_camera_runtime.py',
                'weak_coverage_sonar_runtime.py', 'camera_baseline_runtime.py', 'prepare_scene_baselines.py',
                'recording_repartition_runtime.py')


def launcher():
    return f'''#!/usr/bin/env bash
set -Eeuo pipefail
cd {REMOTE}
export PYTHONPATH="$PWD/tools/baselines:{REPO}:{ENV}:{LIB}"
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec > launcher.log 2>&1
mkdir -p t c worker-tmp
export TMPDIR="$PWD/worker-tmp"
phase=preflight
trap 'code=$?; printf "{{\\"exit_code\\":%s,\\"phase\\":\\"%s\\"}}\\n" "$code" "$phase" > .launcher-exit.tmp; mv .launcher-exit.tmp launcher-exit.json' EXIT
date -Is
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
for path in {REPO} {ENV} {LIB} {M_CHECKPOINT} {S_CHECKPOINT} {CAMERA}; do
    [[ $(realpath "$path") == /root/wzl/* ]]
done
common=(--data "$PWD/data" --repo {REPO} --camera {CAMERA} --plan "$PWD/protocol.md")
train_group() {{
    local group="$1" mode="$2" checkpoint="$3"
    /usr/bin/python3 -B -u "tools/baselines/{RUNNER}" "$mode" --group "$group" "${{common[@]}}" \
        --checkpoint "$checkpoint" --work-dir "$PWD/$group/$mode" > "$group/$mode.log" 2>&1
}}
train_group t preflight {M_CHECKPOINT}
train_group c preflight {S_CHECKPOINT}

/usr/bin/python3 -B - <<'PY' > concurrency-check.json
import json
from pathlib import Path
import subprocess

checks = {{group: json.loads(Path(f'{{group}}/preflight/status.json').read_bytes()) for group in ('t', 'c')}}
assert all(status['status'] == 'preflight_passed' for status in checks.values())
reserved = {{group: status['checks']['reserved_cuda_mib'] for group, status in checks.items()}}
free = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True))
margin = 1536
assert sum(reserved.values()) + margin <= free, (reserved, margin, free)
print(json.dumps(dict(reserved_mib=reserved, free_mib=free, margin_mib=margin)))
PY

phase=training
train_group t train {M_CHECKPOINT} &
t=$!
train_group c train {S_CHECKPOINT} &
c=$!
printf '{{"t":%s,"c":%s}}\\n' "$t" "$c" > launcher-pids.json
t_exit=0
c_exit=0
wait "$t" || t_exit=$?
wait "$c" || c_exit=$?
printf '{{"t_exit":%s,"c_exit":%s}}\\n' "$t_exit" "$c_exit" > branch-exits.json
(( t_exit == 0 && c_exit == 0 ))
phase=completed
date -Is
'''


def deploy():
    LOCAL.mkdir(exist_ok=True)
    assert not (LOCAL / 'deployment.json').exists()
    with TemporaryDirectory() as temporary:
        base = Path(temporary)
        data = base / 'data'
        subprocess.run([sys.executable, '-B', str(LIBRARY / RUNNER), 'stage', '--source', str(SOURCE),
                        '--data', str(data)], check=True)
        run = base / 'run.sh'
        run.write_text(launcher(), encoding='utf-8', newline='\n')
        name = f'uxo-sonar-tc-2655-{uuid4().hex[:12]}.tar'
        package = base / name
        with tarfile.open(package, 'w') as archive:
            archive.add(data, arcname='data')
            archive.add(run, arcname='run.sh')
            archive.add(PLAN, arcname='protocol.md')
            for dependency in DEPENDENCIES:
                archive.add(LIBRARY / dependency, arcname=f'tools/baselines/{dependency}')
        receipt = dict(remote=REMOTE, task=TASK, package_sha256=sha(package), plan_sha256=sha(PLAN),
                       staged_freeze_sha256=sha(data / 'dataset-freeze.json'),
                       payload_sha256={name: sha(LIBRARY / name) for name in DEPENDENCIES},
                       camera=CAMERA, interpreter='/usr/bin/python3', environment=ENV, repo=REPO)
        subprocess.run(['scp', '-F', str(CONFIG), str(package), f'{HOST}:./{name}'], check=True, timeout=300)
        print(bash(f'''set -euo pipefail
incoming=/mnt/c/Users/Administrator/{name}
test "$(sha256sum "$incoming" | cut -d ' ' -f1)" = {receipt['package_sha256']}
mkdir {REMOTE}
tar --no-same-owner -xf "$incoming" -C {REMOTE}
test "$(sha256sum {REMOTE}/data/dataset-freeze.json | cut -d ' ' -f1)" = {receipt['staged_freeze_sha256']}
bash -n {REMOTE}/run.sh
rm -- "$incoming"
printf '%s\\n' '{REMOTE}'
''').strip(), flush=True)
        (LOCAL / 'deployment.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print(powershell(f'''$ErrorActionPreference = 'Stop'
$task = '{TASK}'
if (Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue) {{ throw 'Task already exists' }}
$prior = Get-ScheduledTask -TaskName 'UXOCameraTeacherTrain2655Val885'
$action = New-ScheduledTaskAction -Execute 'C:/Windows/System32/wsl.exe' -Argument '-d Ubuntu-22.04 -u root -e bash {REMOTE}/run.sh'
Register-ScheduledTask -TaskName $task -Action $action -Principal $prior.Principal -Settings $prior.Settings | Out-Null
Start-ScheduledTask -TaskName $task
"task=$task state=$((Get-ScheduledTask -TaskName $task).State)"
''').strip(), flush=True)


def snapshot():
    output = bash(f'''cd {REMOTE}
/usr/bin/python3 -B - <<'PY'
import json
from pathlib import Path
import subprocess

def read(name):
    path = Path(name)
    return json.loads(path.read_bytes()) if path.is_file() else {{}}

def branch(group):
    preflight = read(f'{{group}}/preflight/status.json')
    train = read(f'{{group}}/train/status.json')
    status = train or preflight
    log = Path(f'{{group}}/' + ('train.log' if Path(f'{{group}}/train.log').is_file() else 'preflight.log'))
    tail = log.read_text(errors='replace').splitlines()[-4:] if log.is_file() else []
    return dict(status=status.get('status'), updates=train.get('updates'), completed_epochs=train.get('completed_epochs'),
                error=status.get('error'), tail=tail)

print(json.dumps(dict(t=branch('t'), c=branch('c'), exit=read('launcher-exit.json'),
  pids=read('launcher-pids.json'), memory=read('concurrency-check.json'),
  gpu=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.free,utilization.gpu',
                               '--format=csv,noheader'], text=True).strip(),
  compute=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory',
                                   '--format=csv,noheader'], text=True).splitlines())))
PY
''')
    status = json.loads(output)
    (LOCAL / 'launch-status.json').write_text(json.dumps(status, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(status, indent=2))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('deploy', 'status'))
    {'deploy': deploy, 'status': snapshot}[parser.parse_args().command]()
