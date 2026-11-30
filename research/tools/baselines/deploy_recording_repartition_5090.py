"""Stage new-split teacher/B on the existing 5090; never substitute local GPUs."""
import base64
from pathlib import Path
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[2]
REMOTE = '/root/wzl/recording-repartition-5890'
HOST = '5090-training'
CONFIG = ROOT / 'tools/maintenance/ssh-5090.conf'
OPTIONS = []  # The isolated project config prevents a global Port 2222 override.


def ssh(command, timeout=180):
    # The verified Windows SSH route; the WSL route to this LAN address times out.
    return subprocess.check_output(['ssh', '-F', str(CONFIG), *OPTIONS, HOST,
        command], timeout=timeout).decode('utf-8', 'replace')


def bash(script):
    encoded = base64.b64encode(script.encode()).decode()
    return ssh(f'wsl -d Ubuntu-22.04 -u root -e bash -lc "echo {encoded} | base64 -d | bash -e"')


def main():
    run = ROOT / 'runs/recording-repartition-5890'
    source = ROOT / 'DataSet/paired_scene_coverage_compact/recording-repartition'
    # Training needs the frozen manifest and Train/Val release files, never the
    # Test COCO/label artifacts. Test stays local until both A and B complete.
    trainval_release = [
        'build.py', 'stage.py', 'recordings.json', 'reviewed-boxes.json',
        'camera_train_coco.json', 'camera_val_coco.json',
        'sonar_train_coco.json', 'sonar_val_coco.json',
        'train.txt', 'val.txt', 'freeze.json',
    ]
    files = [run / 'data', run / 'assets', ROOT / 'tools/baselines',
             ROOT / 'dashboard/monitor.py', ROOT / 'dashboard/remote_probe.py',
             ROOT / 'experiment/plans/recording-repartition-kd-ab.md',
             *(source / name for name in trainval_release)]
    with tempfile.TemporaryDirectory() as temporary:
        package = Path(temporary) / 'recording-repartition-5890-inputs.tar'
        with tarfile.open(package, 'w') as archive:
            for file in files:
                archive.add(file, arcname=file.relative_to(ROOT).as_posix())
        remote_package = f'./{package.name}'
        subprocess.run(['scp', '-F', str(CONFIG), *OPTIONS,
                        str(package), HOST + ':' + remote_package], check=True, timeout=900)
    print(bash(f"""set -euo pipefail
if [ -e {REMOTE}/runs/recording-repartition-5890/camera-teacher/train/status.json ]; then
  echo 'Refuse to overwrite an existing teacher attempt' >&2; exit 1
fi
mkdir -p {REMOTE}
cd {REMOTE}
tar -xf /mnt/c/Users/Administrator/{package.name}
rm -- /mnt/c/Users/Administrator/{package.name}
test -d tools/baselines
mkdir -p runs/recording-repartition-5890
nohup setsid bash tools/baselines/run_recording_repartition_5090.sh > runs/recording-repartition-5890/launch.log 2>&1 < /dev/null &
echo "5090 launcher PID $!"
"""))


if __name__ == '__main__':
    main()
