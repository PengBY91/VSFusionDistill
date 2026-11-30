"""Stage and supervise the 5090 run using the existing immutable training files."""
import base64
from pathlib import Path
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[2]
AUTH = ["-i", str(Path.home() / ".ssh/id_5090_workstation"), "-o", "IdentitiesOnly=yes",
        "-o", "BatchMode=yes", "-o", "ConnectTimeout=8"]
HOST = "Administrator@workstation.example.invalid"
REMOTE_ROOT = "/root/wzl/kd-camera-blur"
TASK = "KdCameraBlur4787"


def ssh(command):
    return subprocess.check_output(["ssh", "-p", "22", *AUTH, HOST, command],
                                   timeout=60).decode("utf-8", "replace")


def bash(script):
    encoded = base64.b64encode(script.encode()).decode()
    return ssh(f'wsl -d Ubuntu-22.04 -u root -e bash -lc "echo {encoded} | base64 -d | bash -e"')


def powershell(script):
    encoded = base64.b64encode(script.encode("utf-16le")).decode()
    return ssh("powershell -NoProfile -EncodedCommand " + encoded)


def main():
    a = Path("runs/sonar_s_baseline_4787")
    m = Path("runs/cmhd50_camera_grenade_paired_4787")
    paths = (a / "data/dataset-freeze.json", a / "train/resolved_config.py",
             m / "data/dataset-freeze.json", m / "5090/train/status.json",
             m / "5090/train/resolved_config.py", m / "5090/train/raw_epoch_50.pth",
             Path("tools/baselines/run_rank_kd_blur_5090.sh"),
             Path("experiment/plans/cmold-rank-kd-blur-4787.md"))
    with tempfile.TemporaryDirectory() as temporary:
        package = Path(temporary) / "kd-camera-blur-4787-inputs.tar"
        with tarfile.open(package, "w") as archive:
            for path in (*paths, *(p.relative_to(ROOT) for p in sorted((ROOT / "tools/baselines").glob("*.py")))):
                archive.add(ROOT / path, arcname=path.as_posix())
        subprocess.run(["scp", "-P", "22", *AUTH, str(package), HOST + ":./" + package.name],
                       check=True, timeout=75)
    print(bash(f"""set -euo pipefail
mkdir {REMOTE_ROOT}
cd {REMOTE_ROOT}
mkdir -p runs/kd-camera-blur
tar -xf /mnt/c/Users/Administrator/{package.name}
rm -- /mnt/c/Users/Administrator/{package.name}
"""))
    print(powershell(f"""$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$task = '{TASK}'
if (Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue) {{ throw 'Task already exists' }}
$prior = Get-ScheduledTask -TaskName 'SonarSBaseline4787'
$action = New-ScheduledTaskAction -Execute 'C:/Windows/System32/wsl.exe' -Argument '-d Ubuntu-22.04 -u root -e bash {REMOTE_ROOT}/tools/baselines/run_rank_kd_blur_5090.sh'
Register-ScheduledTask -TaskName $task -Action $action -Principal $prior.Principal -Settings $prior.Settings | Out-Null
Start-ScheduledTask -TaskName $task
(Get-ScheduledTask -TaskName $task).State
"""))


if __name__ == "__main__":
    main()
