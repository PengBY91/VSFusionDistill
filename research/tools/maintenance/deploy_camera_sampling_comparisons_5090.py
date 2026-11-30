"""Submit a new frozen camera sampling arm to the 5090."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from uuid import uuid4

from launch_5090_scheduled import CONFIG, HOST, powershell

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/baselines'))
from deploy_recording_repartition_5090 import bash

ARMS = {
    'dense': ('frame-spacing', 'frame-spacing-dense', 'CameraFrameSpacingDense229', 'dense_manifest_sha256'),
    'fewer': ('recording-coverage-budget', 'recording-coverage-fewer-verified',
              'CameraRecordingCoverageFewerVerified229', 'candidate_manifest_sha256'),
}


def seed_one_runner(base):
    path = f'{base}/tools/baselines/run_camera_coverage_contrast.py'
    command = f'wsl.exe -d Ubuntu-22.04 -u root -- cat {path}'
    source = subprocess.check_output(['ssh', '-F', str(CONFIG), HOST, command], timeout=25)
    assert sha256(source).hexdigest() == '9302919292c6d43642b3eb1dcb93f86335b0d28c487211045900a680dcaa880b'
    before = b'    cfg, loader = recipe.configure(args)\n'
    old_identity = b'gpu=torch.cuda.get_device_name(0), seed=0,'
    assert source.count(before) == source.count(old_identity) == 1
    return source.replace(before, before + b'    cfg.randomness.seed = 1\n').replace(old_identity, old_identity.replace(b'seed=0', b'seed=1'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=(*ARMS, 'sparse'))
    parser.add_argument('--seed', choices=(0, 1), type=int, default=0)
    args = parser.parse_args()
    if args.arm == 'sparse' and args.seed == 0:
        parser.error('The sparse seed-zero arm is already frozen')
    group, arm, task, digest_key = ARMS.get(args.arm, ('frame-spacing', '', '', 'sparse_manifest_sha256'))
    run = ROOT / 'runs/recording-paper-scale/camera-coverage-controlled'
    here = run / group
    meta = json.loads((here / 'sampling.json').read_bytes())
    base = '/root/wzl/camera-coverage'
    data = here / args.arm / 'data' if args.arm != 'sparse' else run / 'b-coverage/data'
    if args.seed == 1:
        arm = f'camera-sampling-{args.arm}-seed1'
        task = f'CameraSampling{args.arm.capitalize()}Seed1'
    remote = f'{base}/runs/{arm}'
    package_name = f'camera-sampling-{uuid4().hex[:12]}.tar'
    with TemporaryDirectory() as tmp:
        package = Path(tmp) / package_name
        with tarfile.open(package, 'w') as tar:
            for path in sorted(data.glob('*.json')):
                tar.add(path, arcname=f'data/{path.name}', recursive=False)
            tar.add(here / 'sampling.json', arcname='sampling.json', recursive=False)
            tar.add(ROOT / 'tools/baselines/run_camera_frame_spacing_5090.sh', arcname='run.sh', recursive=False)
            if args.seed == 1:
                source = seed_one_runner(base)
                checksum = sha256(source).hexdigest()
                script = Path(tmp) / 'train_seed1.py'
                script.write_bytes(source)
                hashfile = Path(tmp) / 'runner-sha256'
                hashfile.write_bytes(f'{checksum}  train_seed1.py\n'.encode())
                tar.add(script, arcname=script.name, recursive=False)
                tar.add(hashfile, arcname=hashfile.name, recursive=False)
        subprocess.run(['scp', '-F', str(CONFIG), str(package), f'{HOST}:./{package_name}'], check=True, timeout=45)
    print(bash(f'''set -euo pipefail
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n1)
test "$free" -ge 12000
test "$(sha256sum {base}/runs/b-coverage/data/manifest.json | cut -d' ' -f1)" = {meta['sparse_manifest_sha256']}
test "$(sha256sum {base}/runs/dev-d622/camera-dev-coco.json | cut -d' ' -f1)" = {meta['dev_sha256']['camera-dev-coco.json']}
test "$(sha256sum {base}/runs/dev-d622/camera-dev-dataset.json | cut -d' ' -f1)" = {meta['dev_sha256']['camera-dev-dataset.json']}
mkdir {remote}
tar --keep-old-files -xf /mnt/c/Users/Administrator/{package_name} -C {remote}
bash -n {remote}/run.sh
test "$(sha256sum {remote}/data/manifest.json | cut -d' ' -f1)" = {meta[digest_key]}
echo "staged {remote} with $free MiB free GPU memory"
''').strip())
    print(powershell(f'''$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$task = '{task}'
if (Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue) {{ throw 'Task already exists' }}
$prior = Get-ScheduledTask -TaskName 'RecordingRepartitionHalfAB'
$action = New-ScheduledTaskAction -Execute 'C:/Windows/System32/wsl.exe' -Argument '-d Ubuntu-22.04 -u root -e bash {remote}/run.sh {arm}'
Register-ScheduledTask -TaskName $task -Action $action -Principal $prior.Principal -Settings $prior.Settings | Out-Null
Start-ScheduledTask -TaskName $task
"task=$task state=$((Get-ScheduledTask -TaskName $task).State)"
''').strip())
    if args.seed == 1:
        launch = here / 'seed1' / args.arm / 'launch.json'
        launch.parent.mkdir(parents=True, exist_ok=True)
        with launch.open('x', encoding='utf-8') as report:
            json.dump({'arm': arm, 'task': task, 'source_sha256': checksum,
                       'manifest_sha256': meta[digest_key], 'dev_sha256': meta['dev_sha256']}, report, indent=2)
            report.write('\n')


if __name__ == '__main__':
    main()
