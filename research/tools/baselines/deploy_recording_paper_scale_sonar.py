"""Start the matched sonar A/B once a paper-scale camera teacher is frozen."""
import argparse
import base64
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
import uuid

from deploy_recording_repartition_5090 import CONFIG, HOST, bash
from prepare_scene_baselines import dump, sha
from recording_repartition_runtime import read


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'runs/recording-paper-scale'
REMOTE = '/root/wzl/recording-paper-scale'
CANDIDATES = ('uniform', 'optical-quality', 'quality-coverage', 'limited-filter')
TASK = 'RecordingPaperScaleSonarAB'
UNIFORM_PLAN = ROOT / 'experiment/plans/recording-paper-scale-sonar-uniform.md'


def launch(candidate, teacher, status, attempt):
    manifest_name = 'followup-manifest.json' if candidate == 'limited-filter' else 'manifest.json'
    material = ROOT / 'DataSet/reviews/recording-paper-scale' / manifest_name
    manifest = read(material)
    teacher_status = read(status)
    assert teacher.startswith(REMOTE + '/')
    assert all(c.isalnum() or c in '/._-' for c in teacher)
    assert teacher_status['status'] == 'completed' and teacher_status['completed_epochs'] == 50
    assert teacher_status['source_freeze_sha256'] == manifest['source_freeze_sha256']
    assert teacher_status['manifest_sha256'] == sha(material)
    assert teacher_status['identity']['candidate'] == candidate
    assert re.fullmatch('[a-f0-9]{64}', teacher_status['raw_sha256'])
    metrics = read(status.parent / 'monitor_val_actual_raw_epoch050/metrics.json')
    assert metrics['counts']['images'] == metrics['counts']['gt'] == 1045
    assert metrics['pooled']['mAP'] >= .80 and metrics['pooled']['AP50'] >= .95
    assert all(row['AP50'] >= .90 for row in metrics['per_class'].values())
    name = f'sonar-{candidate}-{attempt}'
    local = RUN / name
    remote = f'{REMOTE}/{name}'
    selection = student_manifest(candidate, material, teacher_status['raw_sha256'])
    stage(local, remote, selection,
          f'''echo '{teacher_status["raw_sha256"]}  {teacher}/raw_epoch_50.pth' | sha256sum --check''')
    task = f'{TASK}{attempt}'
    submit(task, remote, candidate, teacher)
    dump(local / 'deployment.json', dict(task=task, remote=remote, teacher=teacher))


def student_manifest(candidate, material, teacher_sha256):
    data = ROOT / 'runs/recording-repartition-5890/data'
    manifest = read(material)
    files = {**manifest['files'], **manifest['sonar_files']}
    assert all(sha(data / name) == digest for name, digest in files.items())
    ids = set(manifest['candidates'][candidate]['sample_ids'])
    rows = read(data / 'sonar-train-dataset.json')
    sample_ids = [row['sample_id'] for row in rows if row['sample_id'] in ids]
    assert len(ids) == len(sample_ids) == 1800
    contract = read(data.parent / 'early-ab/a/training-contract.json')
    return dict(source_freeze_sha256=manifest['source_freeze_sha256'], candidate=candidate, files=files,
                candidate_manifest_sha256=sha(material), teacher_sha256=teacher_sha256,
                sample_ids=sample_ids, initial_student_sha256=contract['initial_student_sha256'])


def stage(local, remote, selection, proof, protocol=None):
    local.mkdir(parents=True)
    dump(local / 'student-manifest.json', selection)
    if protocol:
        (local / 'protocol.md').write_bytes(protocol.read_bytes())
    code = Path(__file__).parent
    filename = f'paper-scale-sonar-{uuid.uuid4().hex}.tar'
    with tempfile.TemporaryDirectory() as directory:
        package = Path(directory) / filename
        with tarfile.open(package, 'w') as archive:
            for filename_to_stage in ('run_recording_paper_scale_sonar.sh',
                                      'run_recording_repartition_early_ab.py',
                                      'recording_repartition_runtime.py'):
                archive.add(code / filename_to_stage, arcname=f'tools/baselines/{filename_to_stage}')
            archive.add(local / 'student-manifest.json', arcname='student-manifest.json')
            if protocol:
                archive.add(local / 'protocol.md', arcname='protocol.md')
        subprocess.run(['scp', '-q', '-F', str(CONFIG), str(package), f'{HOST}:./{filename}'],
                       check=True, timeout=120)
    remote_base = '/root/wzl/recording-repartition-5890'
    print(bash(f'''set -euo pipefail
{proof}
mkdir {remote}
tar -xf /mnt/c/Users/Administrator/{filename} -C {remote}
rm -- /mnt/c/Users/Administrator/{filename}
ln -s {remote_base}/DataSet {remote}/DataSet
''').strip())


def submit(task, remote, candidate, teacher, reference=None):
    sys.path.insert(0, str(ROOT / 'tools/maintenance'))
    from launch_5090_scheduled import powershell

    arguments = f'{remote}/tools/baselines/run_recording_paper_scale_sonar.sh {remote} {candidate} {teacher}'
    if reference:
        arguments = f'{arguments} {reference}'
    print(powershell(f'''$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$task = '{task}'
if (Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue) {{ throw 'Task already exists' }}
$prior = Get-ScheduledTask -TaskName 'SonarSBaseline4787'
$action = New-ScheduledTaskAction -Execute 'C:/Windows/System32/wsl.exe' -Argument '-d Ubuntu-22.04 -u root -e bash {arguments}'
Register-ScheduledTask -TaskName $task -Action $action -Principal $prior.Principal -Settings $prior.Settings | Out-Null
Start-ScheduledTask -TaskName $task
(Get-ScheduledTask -TaskName $task).State
''').strip())


def launch_uniform_a(attempt, reference_attempt):
    name = f'sonar-uniform-a-{attempt}'
    local = RUN / name
    remote = f'{REMOTE}/{name}'
    reference_name = f'sonar-quality-coverage-{reference_attempt}'
    reference = RUN / reference_name
    reference_remote = f'{REMOTE}/{reference_name}'
    material = ROOT / 'DataSet/reviews/recording-paper-scale/manifest.json'
    selection = student_manifest('uniform', material, None)
    coverage_manifest = reference / 'student-manifest.json'
    coverage = read(coverage_manifest)
    status = read(reference / 'a/status.json')
    contract = reference / 'a/training-contract.json'
    assert status['status'] == 'completed' and status['updates'] == 11250
    assert status['name'] == 'recording_paper_scale_quality-coverage_a'
    assert status['manifest_sha256'] == sha(coverage_manifest)
    assert coverage['candidate_manifest_sha256'] == selection['candidate_manifest_sha256']
    assert coverage['files'] == selection['files']
    assert read(contract)['initial_student_sha256'] == selection['initial_student_sha256']
    selection.update(plan_sha256=sha(UNIFORM_PLAN), reference_student_manifest_sha256=sha(coverage_manifest),
                     reference_training_contract_sha256=sha(contract))
    proof = f'''echo '{selection["reference_training_contract_sha256"]}  {reference_remote}/a/training-contract.json' | sha256sum --check
echo '{sha(reference / 'a/status.json')}  {reference_remote}/a/status.json' | sha256sum --check'''
    stage(local, remote, selection, proof, protocol=UNIFORM_PLAN)
    task = f'RecordingPaperScaleSonarUniformA{attempt}'
    submit(task, remote, 'uniform', '-', reference_remote)
    dump(local / 'deployment.json', dict(task=task, remote=remote, reference=reference_remote))


def pull(candidate, attempt, uniform_a=False):
    name = f'sonar-uniform-a-{attempt}' if uniform_a else f'sonar-{candidate}-{attempt}'
    local = RUN / name
    remote = f'{REMOTE}/{name}'
    snapshot, *payload = bash(f'''cd {remote}
printf 'status %s\\n' "$(if test -f launch-status.json; then base64 -w0 launch-status.json; fi)"
find a b -type f \\( -name 'status.json' -o -name 'training-contract.json' -o -name 'metrics.json' \\
  -o -name 'predictions.json' -o -name 'resolved_config.py' \\) -print 2>/dev/null || true
for file in a.log b.log device-probe.json device-probe.log; do
  if test -f "$file"; then echo "$file"; fi
done
''').splitlines()
    for name_in_run in payload:
        rel = Path(name_in_run)
        assert not rel.is_absolute() and '..' not in rel.parts
        output = local / rel
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + '.partial')
        temporary.write_bytes(base64.b64decode(bash(f'base64 -w0 {remote}/{rel.as_posix()}')))
        temporary.replace(output)
    assert snapshot.startswith('status ')
    launch_bytes = base64.b64decode(snapshot.removeprefix('status '))
    if launch_bytes:
        status = local / 'launch-status.json'
        temporary = status.with_suffix('.partial')
        temporary.write_bytes(launch_bytes)
        temporary.replace(status)
        print(json.dumps(read(status)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('launch', 'pull'))
    parser.add_argument('candidate', choices=CANDIDATES)
    parser.add_argument('--attempt', type=int, default=1)
    parser.add_argument('--teacher')
    parser.add_argument('--status', type=Path)
    parser.add_argument('--uniform-a', action='store_true')
    parser.add_argument('--coverage-attempt', type=int, default=1)
    args = parser.parse_args()
    assert args.attempt > 0 and args.coverage_attempt > 0
    assert not args.uniform_a or (args.candidate == 'uniform' and args.teacher is None and args.status is None)
    if args.action == 'launch':
        if args.uniform_a:
            launch_uniform_a(args.attempt, args.coverage_attempt)
        else:
            assert args.teacher and args.status
            launch(args.candidate, args.teacher, args.status, args.attempt)
    else:
        pull(args.candidate, args.attempt, args.uniform_a)
