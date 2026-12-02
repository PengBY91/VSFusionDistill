"""Stage, start and mirror the matched camera-only trials on the RTX 5090."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
from uuid import uuid4

from launch_5090_scheduled import CONFIG, HOST, powershell


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/baselines'))
from deploy_recording_repartition_5090 import bash
from run_recording_paper_scale_teacher import CANDIDATES, LIMITED_FILTER, inputs, sha


REMOTE = '/root/wzl/recording-paper-scale'
FOLLOWUP_REMOTE = f'{REMOTE}/followup'
RUN = Path('runs/recording-paper-scale')
MANIFEST = Path('DataSet/reviews/recording-paper-scale/manifest.json')
PLAN = Path('experiment/plans/recording-paper-scale.md')
FOLLOWUP_MANIFEST = MANIFEST.with_name('followup-manifest.json')
FOLLOWUP_PLAN = PLAN.with_name('recording-paper-scale-limited-filter.md')
SCRIPT = Path('tools/baselines/run_recording_paper_scale_teacher.sh')
TASKS = {'pilot': 'RecordingPaperScaleCameraPilot', 'continue': 'RecordingPaperScaleCameraContinue'}
TRANSFER = '/mnt/c/Users/Administrator'
CODE = tuple(Path('tools/baselines') / name for name in (
    'run_recording_paper_scale_teacher.py', 'prepare_scene_baselines.py',
    'recording_repartition_runtime.py', 'run_cmhd50_camera_m_teacher_lrfix.py',
    'run_scene_baseline.py', 'scene_baseline_runtime.py', 'camera_baseline_runtime.py',
    'weak_coverage_teacher_runtime.py', 'scene_stratified_camera_runtime.py',
))


def transfer(local, remote, upload):
    counterpart = f'{HOST}:./{remote}'
    sources = (str(local), counterpart) if upload else (counterpart, str(local))
    subprocess.run(['scp', '-F', str(CONFIG), *sources], timeout=180, check=True)


def stage(remote=REMOTE, manifest=MANIFEST, plan=PLAN, launch='pilot'):
    members = (*CODE, SCRIPT, plan, manifest, Path('tools/analysis/recording_repartition_report.py'))
    with tempfile.TemporaryDirectory() as temporary:
        package = Path(temporary) / f'recording-paper-scale-{uuid4().hex}.tar'
        with tarfile.open(package, 'w') as archive:
            for path in members:
                archive.add(ROOT / path, arcname=path.as_posix(), recursive=False)
        transfer(package, package.name, upload=True)
        bash(f"""set -euo pipefail
mkdir -p {remote}
cd {remote}
test ! -e {SCRIPT.as_posix()}
test ! -e {RUN.as_posix()}/{launch}-status.json
tar --keep-old-files -xf {TRANSFER}/{package.name}
rm -- {TRANSFER}/{package.name}
bash -n {SCRIPT.as_posix()}
""")


def start(phase, selection=None):
    task = TASKS[phase]
    if phase == 'pilot':
        stage()
    else:
        assert selection in ('optical-quality', 'quality-coverage')
        result = bash(f"""set -euo pipefail
cd {REMOTE}
test -s {RUN.as_posix()}/uniform/pilot/epoch_20.pth
test -s {RUN.as_posix()}/{selection}/pilot/epoch_20.pth
cat {RUN.as_posix()}/pilot-status.json
""")
        assert '"completed"' in result, result
    args = f'{REMOTE}/{SCRIPT.as_posix()} {phase}'
    if selection:
        args = f'{args} {selection}'
    submit(task, args)


def verify_followup():
    frozen = ROOT / 'runs/recording-repartition-5890/data'
    old, new = (json.loads((ROOT / path).read_bytes()) for path in (MANIFEST, FOLLOWUP_MANIFEST))
    assert new['primary_manifest_sha256'] == sha(ROOT / MANIFEST)
    for key in ('source_freeze_sha256', 'files', 'val600_sample_ids'):
        assert new[key] == old[key], key
    _, _, selected, ids = inputs(frozen, ROOT / FOLLOWUP_MANIFEST)
    assert set(selected) == {LIMITED_FILTER}
    return dict(manifest_sha256=sha(ROOT / FOLLOWUP_MANIFEST),
                primary_manifest_sha256=new['primary_manifest_sha256'],
                train=len(selected[LIMITED_FILTER]), val600=len(ids))


def check_followup_gate(phase, identity):
    sys.path.insert(0, str(ROOT / 'experiment/archive/recording-paper-scale'))
    from report_camera import measure, qualifies

    recordings = set(json.loads((ROOT / MANIFEST).read_bytes())['val600_per_recording'])
    control = measure(ROOT / RUN, 'uniform', 'pilot', 20, identity['primary_manifest_sha256'], recordings)
    if phase == 'pilot':
        for candidate in CANDIDATES[1:]:
            result = measure(ROOT / RUN, candidate, 'pilot', 20, identity['primary_manifest_sha256'], recordings)
            assert not qualifies(result, control), f'{candidate} met the primary improvement criteria'
    else:
        result = measure(ROOT / RUN, LIMITED_FILTER, 'pilot', 20, identity['manifest_sha256'], recordings)
        assert qualifies(result, control), 'The limited-filter pilot did not meet the improvement criteria'


def start_followup(phase):
    identity = verify_followup()
    assert (ROOT / FOLLOWUP_PLAN).is_file()
    check_followup_gate(phase, identity)
    proof = f'''set -euo pipefail
test -z "$(/usr/lib/wsl/lib/nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
grep -Fq '"completed"' {REMOTE}/{RUN.as_posix()}/pilot-status.json
test "$(sha256sum {REMOTE}/{MANIFEST.as_posix()} | cut -d' ' -f1)" = {identity['primary_manifest_sha256']}
'''
    if phase == 'continue':
        proof += f'''grep -Fq '"completed"' {FOLLOWUP_REMOTE}/{RUN.as_posix()}/followup-pilot-status.json
test -s {FOLLOWUP_REMOTE}/{RUN.as_posix()}/{LIMITED_FILTER}/pilot/epoch_20.pth
test "$(sha256sum {FOLLOWUP_REMOTE}/{FOLLOWUP_MANIFEST.as_posix()} | cut -d' ' -f1)" = {identity['manifest_sha256']}
'''
    bash(proof)
    if phase == 'pilot':
        stage(FOLLOWUP_REMOTE, FOLLOWUP_MANIFEST, FOLLOWUP_PLAN, 'followup-pilot')
    submit(f'RecordingPaperScaleCameraLimited{phase.title()}',
           f'{FOLLOWUP_REMOTE}/{SCRIPT.as_posix()} followup-{phase}')


def submit(task, args):
    message = powershell(f"""$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$task = '{task}'
if (Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue) {{ throw 'Task already exists' }}
$prior = Get-ScheduledTask -TaskName 'RecordingRepartitionHalfAB'
$action = New-ScheduledTaskAction -Execute 'C:/Windows/System32/wsl.exe' -Argument '-d Ubuntu-22.04 -u root -e bash {args}'
Register-ScheduledTask -TaskName $task -Action $action -Principal $prior.Principal -Settings $prior.Settings | Out-Null
Start-ScheduledTask -TaskName $task
"task=$task state=$((Get-ScheduledTask -TaskName $task).State)"
""")
    print(message.strip())


def recover_serial():
    token = uuid4().hex[:10]
    upload_name = f'recording-paper-scale-serial-{token}.sh'
    transfer(ROOT / SCRIPT, upload_name, upload=True)
    result = bash(f"""set -euo pipefail
cd {REMOTE}
run={RUN.as_posix()}
script={SCRIPT.as_posix()}
incoming={TRANSFER}/{upload_name}
bash -n "$incoming"
/root/pby/code/VSFusionDistill/.venv-gpu/bin/python -B - <<'PY'
import json
import os
from pathlib import Path
import signal
import time

run = Path('{RUN.as_posix()}')
runner = 'tools/baselines/run_recording_paper_scale_teacher.py'
candidates = {CANDIDATES!r}
state = run / 'pilot-status.json'
assert json.loads(state.read_bytes())['status'] == 'training'
pids = {{}}
for proc in Path('/proc').iterdir():
    if not proc.name.isdecimal():
        continue
    try:
        command = (proc / 'cmdline').read_bytes().split(b'\\0')
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        continue
    for candidate in candidates:
        group = run / candidate
        if runner.encode() in command and b'train' in command and str(group / 'pilot').encode() in command:
            assert candidate not in pids
            assert Path(os.readlink(proc / 'cwd')) == Path.cwd()
            status = json.loads((group / 'pilot/status.json').read_bytes())
            preflight = json.loads((group / 'preflight/status.json').read_bytes())
            assert status['status'] == 'training' and status['completed_epochs'] == 0
            assert preflight['status'] == 'preflight_passed' and status['identity'] == preflight['identity']
            pids[candidate] = int(proc.name)
assert pids.keys() == set(candidates)
for pid in pids.values():
    os.kill(pid, signal.SIGTERM)
for _ in range(40):
    if json.loads(state.read_bytes())['status'] == 'failed' and all(not Path(f'/proc/{{pid}}').exists() for pid in pids.values()):
        break
    time.sleep(.5)
else:
    raise SystemExit('Stopped workers did not finish exiting')
print('Stopped overlapping pilot workers', pids)
PY
archive="$run/parallel-attempt-{token}"
mkdir "$archive"
mv -- "$run/pilot-launch.log" "$run/pilot-status.json" "$archive/"
cp -- "$script" "$archive/launch.sh"
for candidate in {' '.join(CANDIDATES)}; do
    mkdir "$archive/$candidate"
    mv -- "$run/$candidate/pilot" "$run/$candidate/pilot.log" "$archive/$candidate/"
done
printf '%s\n' 'Three short pilot processes were stopped before epoch 1 completed. The same 5090, data, preflights, optimizer, schedule and runner are reused serially because observed throughput was approximately 2 seconds per update under overlapping GPU loads.' > "$archive/reason.txt"
cp -- "$incoming" "$script"
rm -- "$incoming"
""")
    print(result.strip())
    submit('RecordingPaperScaleCameraPilotSerial', f'{REMOTE}/{SCRIPT.as_posix()} pilot-recovery')


def retry_pilot(candidate):
    token = uuid4().hex[:10]
    script = f'{REMOTE}/{RUN.as_posix()}/retry-{token}.sh'
    bash(f"""set -euo pipefail
cd {REMOTE}
grep -Fq '"failed"' {RUN.as_posix()}/pilot-status.json
cat > {script} <<'BASH'
set -euo pipefail
export PATH="/usr/lib/wsl/lib:$PATH" PYTHONDONTWRITEBYTECODE=1
cd {REMOTE}
run={RUN.as_posix()}
group="$run/{candidate}"
exec > "$run/retry-{token}-launch.log" 2>&1
grep -Fq '"failed"' "$run/pilot-status.json"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
grep -Fq '"preflight_passed"' "$group/preflight/status.json"
test ! -f "$group/pilot/status.json" || grep -Fq '"failed"' "$group/pilot/status.json"
attempt="$group/attempt-{token}"
mkdir "$attempt"
for path in "$group/pilot" "$group/pilot.log"; do
    if [[ -e $path ]]; then
        mv -- "$path" "$attempt/"
    fi
done
python=/root/pby/code/VSFusionDistill/.venv-gpu/bin/python
"$python" -B -u tools/baselines/run_recording_paper_scale_teacher.py train \\
    --data data --manifest {MANIFEST.as_posix()} --plan {PLAN.as_posix()} \\
    --repo /root/wzl/compact_camera_m_teacher/source \\
    --checkpoint /root/wzl/recording-repartition-5890/runs/recording-repartition-5890/assets/yolox_m_coco_backbone_neck.pth \\
    --candidate {candidate} --preflight "$group/preflight" --output "$group/pilot" > "$group/pilot.log" 2>&1
complete=1
for expected in {' '.join(CANDIDATES)}; do
    grep -Fq '"completed"' "$run/$expected/pilot/status.json" || complete=0
done
if [[ $complete == 1 ]]; then
    printf '{{"status":"completed"}}\\n' > "$run/.pilot-status.tmp"
    mv "$run/.pilot-status.tmp" "$run/pilot-status.json"
fi
BASH
bash -n {script}
""")
    submit(f'RecordingPaperScaleCameraRetry{token}', script)


def show_status(remote=REMOTE):
    print(bash(f"""set -euo pipefail
cd {remote}/{RUN.as_posix()}
shopt -s nullglob
for f in *-status.json */{{preflight,pilot,continue}}/status.json; do
  /root/pby/code/VSFusionDistill/.venv-gpu/bin/python -B -c 'import json,sys; p=sys.argv[1]; s=json.load(open(p)); print(p,s.get("status"),s.get("completed_epochs",""),s.get("error","")); m=s.get("val",{{}}); print({{k: {{d: x["mAP"] for d,x in row.items()}} for k,row in m.items()}}) if m else None' "$f"
done
""").strip())


def pull(remote=REMOTE):
    with tempfile.TemporaryDirectory() as temporary:
        package = Path(temporary) / f'recording-paper-scale-report-{uuid4().hex}.tar.gz'
        bash(f"""set -euo pipefail
cd {remote}/{RUN.as_posix()}
snapshot=$(mktemp -d)
trap 'rm -rf -- "$snapshot"' EXIT
shopt -s nullglob
for f in *-status.json *-launch.log */*.log */{{preflight,pilot,continue}}/status.json \
         */attempt-*/*.log */attempt-*/pilot/status.json \
         parallel-attempt-*/*.{{json,log,txt,sh}} parallel-attempt-*/*/pilot.log \
         parallel-attempt-*/*/pilot/{{status.json,resolved_config.py}} \
         */{{preflight,pilot,continue}}/resolved_config.py \
         */{{pilot,continue}}/monitor_val_actual_raw_epoch*/*.json; do
    cp --parents -- "$f" "$snapshot"
done
tar -czf {TRANSFER}/{package.name} -C "$snapshot" .
""")
        transfer(package, package.name, upload=False)
        with tarfile.open(package, 'r:gz') as archive:
            destination = (ROOT / RUN).resolve()
            destination.mkdir(parents=True, exist_ok=True)
            for member in archive.getmembers():
                target = (destination / member.name).resolve()
                if not target.is_relative_to(destination) or (not member.isdir() and not member.isfile()):
                    raise ValueError(f'Unexpected archive entry: {member.name}')
            archive.extractall(destination, filter='data')
        bash(f'rm -- {TRANSFER}/{package.name}')
    print(ROOT / RUN)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    for mode in ('pilot', 'continue', 'recover-serial', 'retry-pilot', 'status', 'pull',
                 'followup-verify', 'followup-pilot', 'followup-continue', 'followup-status', 'followup-pull'):
        command = sub.add_parser(mode)
        if mode == 'continue':
            command.add_argument('selection', choices=CANDIDATES[1:])
        elif mode == 'retry-pilot':
            command.add_argument('candidate', choices=CANDIDATES)
    args = parser.parse_args()
    if args.mode in ('pilot', 'continue'):
        start(args.mode, getattr(args, 'selection', None))
    elif args.mode == 'recover-serial':
        recover_serial()
    elif args.mode == 'retry-pilot':
        retry_pilot(args.candidate)
    elif args.mode == 'status':
        show_status()
    elif args.mode == 'followup-verify':
        print(json.dumps(verify_followup()))
    elif args.mode in ('followup-pilot', 'followup-continue'):
        start_followup(args.mode.removeprefix('followup-'))
    elif args.mode == 'followup-status':
        show_status(FOLLOWUP_REMOTE)
    elif args.mode == 'followup-pull':
        pull(FOLLOWUP_REMOTE)
    else:
        pull()


if __name__ == '__main__':
    main()
