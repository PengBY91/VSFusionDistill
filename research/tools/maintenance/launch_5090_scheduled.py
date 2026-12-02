"""Launch the prepared new-split 5090 pipeline via a persistent Windows task.

A child process started inside `wsl.exe` from an SSH session dies when the SSH
session closes.  The prior training on this workstation used a scheduled task;
reuse that principal/settings so teacher and B survive this client.
"""
import base64
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'tools/maintenance/ssh-5090.conf'
HOST = '5090-training'
TASK = 'RecordingRepartition5890'
PRIOR = 'SonarSBaseline4787'
SCRIPT = '/root/wzl/recording-repartition-5890/tools/baselines/run_recording_repartition_5090.sh'


def powershell(script):
    encoded = base64.b64encode(script.encode('utf-16le')).decode()
    return subprocess.check_output(
        ['ssh', '-F', str(CONFIG), HOST,
         'powershell -NoProfile -EncodedCommand ' + encoded],
        timeout=90).decode('utf-8', 'replace')


def main():
    result = powershell(f"""$ErrorActionPreference = 'Stop'
$task = '{TASK}'
if (Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue) {{ throw 'Task already exists' }}
$prior = Get-ScheduledTask -TaskName '{PRIOR}'
$priorPath = $prior.Actions[0].Execute
if (-not $priorPath) {{ $priorPath = 'C:/Windows/System32/wsl.exe' }}
$action = New-ScheduledTaskAction -Execute $priorPath -Argument '-d Ubuntu-22.04 -u root -e bash {SCRIPT}'
Register-ScheduledTask -TaskName $task -Action $action -Principal $prior.Principal -Settings $prior.Settings | Out-Null
Start-ScheduledTask -TaskName $task
$state = (Get-ScheduledTask -TaskName $task).State
"task=$task state=$state action=$priorPath"
""")
    print(result.strip())


if __name__ == '__main__':
    main()
