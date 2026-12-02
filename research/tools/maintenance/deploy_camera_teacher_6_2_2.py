"""Start the 6:2:2 camera teacher on the verified workstation environment."""

from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
import json
import subprocess
import sys
import tarfile

from launch_5090_scheduled import CONFIG, HOST, powershell

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/baselines'))
from deploy_recording_repartition_5090 import bash
from prepare_scene_baselines import sha


RUN = ROOT / 'runs/camera-teacher-train2655-val885'
REMOTE = '/root/wzl/camera-teacher-train2655-val885'
SOURCE = ROOT / 'DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2'
RUNNER = ROOT / 'tools/baselines/run_camera_teacher_6_2_2.py'
PLAN = ROOT / 'experiment/plans/uxo-camera-teacher-2655-885.md'
REPO = '/root/wzl/workflow_baselines/source'
ENV = '/root/wzl/envs/site-packages'
LIB = '/root/wzl/camera-coverage/tools/baselines'
CKPT = '/root/wzl/camera-coverage/assets/yolox_m_coco_backbone_neck.pth'
TASK = 'UXOCameraTeacherTrain2655Val885'


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    receipt_path = RUN / 'deployment.json'
    if receipt_path.exists():
        raise FileExistsError(receipt_path)
    with TemporaryDirectory() as temporary:
        base = Path(temporary)
        data = base / 'data'
        subprocess.run([sys.executable, '-B', str(RUNNER), 'stage', '--source', str(SOURCE), '--data', str(data)],
                       check=True)
        launcher = base / 'run.sh'
        launcher.write_text(f'''#!/usr/bin/env bash
set -Eeuo pipefail
cd {REMOTE}
export PYTHONPATH="{LIB}:{REPO}:{ENV}"
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p worker-tmp
export TMPDIR="$PWD/worker-tmp"
exec > launcher.log 2>&1
phase=environment
trap 'code=$?; printf "{{\\"exit_code\\":%s,\\"phase\\":\\"%s\\"}}\\n" "$code" "$phase" > launcher-exit.tmp; mv launcher-exit.tmp launcher-exit.json' EXIT
date -Is
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
for item in {REPO} {ENV} {LIB} {CKPT}; do
    [[ $(realpath "$item") == /root/wzl/* ]]
done
for phase in preflight train; do
    /usr/bin/python3 -B -u train_camera.py "$phase" --data data --repo {REPO} --plan protocol.md \
        --checkpoint {CKPT} --work-dir "$phase" > "$phase.log" 2>&1
done
phase=completed
date -Is
''', encoding='utf-8', newline='\n')
        name = f'uxo-train2655-{uuid4().hex[:12]}.tar'
        package = base / name
        with tarfile.open(package, 'w') as archive:
            archive.add(data, arcname='data')
            for path, member in ((RUNNER, 'train_camera.py'), (PLAN, 'protocol.md'), (launcher, 'run.sh')):
                archive.add(path, arcname=member, recursive=False)
        tar_hash = sha(package)
        subprocess.run(['scp', '-F', str(CONFIG), str(package), f'{HOST}:./{name}'], check=True, timeout=300)
        frozen_hash = sha(data / 'dataset-freeze.json')
        extract = bash(f'''set -euo pipefail
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
incoming=/mnt/c/Users/Administrator/{name}
test "$(sha256sum "$incoming" | cut -d ' ' -f1)" = {tar_hash}
mkdir {REMOTE}
tar --no-same-owner -xf "$incoming" -C {REMOTE}
test "$(sha256sum {REMOTE}/data/dataset-freeze.json | cut -d ' ' -f1)" = {frozen_hash}
bash -n {REMOTE}/run.sh
rm -- "$incoming"
printf '%s\\n' '{REMOTE}'
''').strip()
        receipt = dict(remote=extract, task=TASK, gpu='NVIDIA GeForce RTX 5090 D v2', package_sha256=tar_hash,
                       staged_freeze_sha256=frozen_hash, runner_sha256=sha(RUNNER), plan_sha256=sha(PLAN),
                       interpreter='/usr/bin/python3', environment=ENV, repo=REPO, checkpoint=CKPT,
                       dataset=json.loads((data / 'dataset-freeze.json').read_bytes()))
        receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(powershell(f'''$ErrorActionPreference = 'Stop'
$task = '{TASK}'
if (Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue) {{ throw 'Task already exists' }}
$prior = Get-ScheduledTask -TaskName 'RecordingRepartitionHalfAB'
$action = New-ScheduledTaskAction -Execute 'C:/Windows/System32/wsl.exe' -Argument '-d Ubuntu-22.04 -u root -e bash {REMOTE}/run.sh'
Register-ScheduledTask -TaskName $task -Action $action -Principal $prior.Principal -Settings $prior.Settings | Out-Null
Start-ScheduledTask -TaskName $task
"task=$task state=$((Get-ScheduledTask -TaskName $task).State)"
''').strip())


if __name__ == '__main__':
    main()
