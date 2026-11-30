"""Run the remaining Train2655 experiments and collect frozen Test885 scores."""

from argparse import ArgumentParser
from base64 import b64decode
import json
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from uuid import uuid4

from deploy_sonar_teacher_cmold_2655 import (
    CAMERA, CONFIG, ENV, HOST, LIB, LIBRARY, LOCAL, REMOTE as TC, REPO, ROOT,
    RUNNER, S_CHECKPOINT, SOURCE, TASK as PREVIOUS_TASK, bash, powershell, sha,
)
from prepare_scene_baselines import dump
from run_sonar_teacher_cmold_2655 import stage


PLAN = ROOT / 'experiment/plans/sonar-students-2655-test885.md'
TEST = f'{TC}/test885'
AB = '/root/wzl/sonar-students-2655'
OUT = LOCAL / 'test885'
EVALUATOR = LIBRARY / 'evaluate_sonar_test885.py'
TASK = 'UXOSonarStudents2655'


def install(payload, install_script):
    with TemporaryDirectory() as temporary:
        archive = Path(temporary) / f'uxo-sonar-2655-{uuid4().hex[:12]}.tar'
        with tarfile.open(archive, 'w') as stream:
            for name, path in payload.items():
                stream.add(path, arcname=name)
        subprocess.run(['scp', '-F', str(CONFIG), str(archive), f'{HOST}:./{archive.name}'], check=True, timeout=300)
        bash(f'''set -euo pipefail
incoming=/mnt/c/Users/Administrator/{archive.name}
test "$(sha256sum "$incoming" | cut -d ' ' -f1)" = {sha(archive)}
{install_script}
rm -- "$incoming"
''')


def score_command(group, train_root, output):
    return f'''/usr/bin/python3 -B -u {TEST}/evaluate.py --train {train_root}/{group}/train \\
  --val-root {TC}/data --test-root {TEST}/data --repo {REPO} --output {output} \\
  --protocol {TEST}/protocol.md > {output}.log 2>&1'''


def test_tc():
    OUT.mkdir(exist_ok=True)
    with TemporaryDirectory() as temporary:
        data = Path(temporary) / 'data'
        stage(SOURCE, data, test=True)
        freeze = dict(source_freeze_sha256=sha(SOURCE / 'freeze.json'),
                      coco_sha256=sha(SOURCE / 'sonar_test_coco.json'), members_sha256=sha(SOURCE / 'test.txt'),
                      staged_ledger_sha256=sha(data / 'files-sha256.json'), staged_gt_sha256=sha(data / 'sonar-test-coco.json'),
                      evaluator_sha256=sha(EVALUATOR), protocol_sha256=sha(PLAN), counts={'images': 885, 'recordings': 13})
        install({'data': data, 'evaluate.py': EVALUATOR, 'protocol.md': PLAN}, f'''mkdir {TEST}
tar --no-same-owner -xf "$incoming" -C {TEST}
test "$(sha256sum {TEST}/data/files-sha256.json | cut -d ' ' -f1)" = {freeze['staged_ledger_sha256']}
test "$(sha256sum {TEST}/evaluate.py | cut -d ' ' -f1)" = {freeze['evaluator_sha256']}
test "$(sha256sum {TEST}/protocol.md | cut -d ' ' -f1)" = {freeze['protocol_sha256']}
''')
        dump(OUT / 'freeze.json', freeze)
    score_tc()


def score_tc():
    for group in ('t', 'c'):
        destination = f'{TEST}/{group}'
        statement = score_command(group, TC, destination)
        result = bash(f'''export PYTHONPATH="{TC}/tools/baselines:{REPO}:{ENV}:{LIB}"
if [[ ! -f {destination}/completion.json ]]; then
    test ! -e {destination}
    {statement} || (tail -30 {destination}.log; exit 0)
fi
if [[ -f {destination}/completion.json ]]; then echo completed; fi
''').strip()
        if result != 'completed':
            raise RuntimeError(result)
        collect(group)


def student_launcher(freeze, teacher_sha):
    eval_a = score_command('a', AB, f'{TEST}/a')
    eval_b = score_command('b', AB, f'{TEST}/b')
    return f'''#!/usr/bin/env bash
set -Eeuo pipefail
cd {AB}
export PYTHONPATH="$PWD/tools/baselines:{TC}/tools/baselines:{REPO}:{ENV}:{LIB}"
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec > launcher.log 2>&1
phase=preflight
trap 'code=$?; printf "{{\\"exit_code\\":%s,\\"phase\\":\\"%s\\"}}\\n" "$code" "$phase" > .exit.tmp; mv .exit.tmp launcher-exit.json' EXIT
date -Is
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test "$(sha256sum {TEST}/protocol.md | cut -d ' ' -f1)" = {freeze['protocol_sha256']}
test "$(sha256sum {TEST}/evaluate.py | cut -d ' ' -f1)" = {freeze['evaluator_sha256']}
mkdir a b worker-tmp
export TMPDIR="$PWD/worker-tmp"
train_group() {{
    local group="$1" mode="$2"
    /usr/bin/python3 -B -u tools/baselines/{RUNNER} "$mode" --group "$group" \\
      --data {TC}/data --repo {REPO} --camera {CAMERA} --checkpoint {S_CHECKPOINT} \\
      --plan {TEST}/protocol.md --reference {TC} --teacher-sha {teacher_sha} \\
      --work-dir "$PWD/$group/$mode" > "$group/$mode.log" 2>&1
}}
train_group a preflight
train_group b preflight

/usr/bin/python3 -B - <<'PY' > concurrency-check.json
import json
from pathlib import Path
import subprocess

statuses = [json.loads(Path(f'{{g}}/preflight/status.json').read_bytes()) for g in ('a', 'b')]
assert all(s['status'] == 'preflight_passed' for s in statuses)
a, b = (s['checks'] for s in statuses)
assert a['first_epoch_sampler_sha256'] == b['first_epoch_sampler_sha256']
for label in ('full', 'tail'):
    assert a[f'{{label}}_hard_losses'] == b[f'{{label}}_hard_losses']
    assert not a[f'{{label}}_kd_losses'] and len(b[f'{{label}}_kd_losses']) == 3
reserved = [s['checks']['reserved_cuda_mib'] for s in statuses]
free = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True))
margin = 1536
assert sum(reserved) + margin <= free, (reserved, margin, free)
print(json.dumps(dict(reserved_mib=reserved, free_mib=free, margin_mib=margin, matched_hard_losses=True,
                      sampler_sha256=a['first_epoch_sampler_sha256'])))
PY
phase=training
train_group a train & a=$!
train_group b train & b=$!
printf '{{"a":%s,"b":%s}}\\n' "$a" "$b" > launcher-pids.json
a_exit=0
b_exit=0
wait "$a" || a_exit=$?
wait "$b" || b_exit=$?
printf '{{"a_exit":%s,"b_exit":%s}}\\n' "$a_exit" "$b_exit" > branch-exits.json
phase=test
if (( a_exit == 0 )); then {eval_a} || a_exit=$?; fi
if (( b_exit == 0 )); then {eval_b} || b_exit=$?; fi
(( a_exit == 0 && b_exit == 0 ))
phase=completed
date -Is
'''


def deploy_ab(retry=False):
    receipt_path = LOCAL / 'students-deployment.json'
    if retry:
        attempt = f'preflight-{uuid4().hex[:8]}'
        archived = f'{AB}-{attempt}'
        state = status_ab(print_result=False)
        assert state['launcher'] == {'exit_code': 1, 'phase': 'preflight'}
        assert all(not state[group]['updates'] for group in ('a', 'b'))
        bash(f'''test ! -e {AB}/a/train
test ! -e {AB}/b/train
test ! -e {archived}
mv -- {AB} {archived}
''')
        state.update(archived_remote=archived, deployment=json.loads(receipt_path.read_bytes()))
        dump(LOCAL / f'students-{attempt}.json', state)
        receipt_path.unlink()
    assert not receipt_path.exists(), receipt_path
    freeze = json.loads((OUT / 'freeze.json').read_bytes())
    assert freeze['protocol_sha256'] == sha(PLAN) and freeze['evaluator_sha256'] == sha(EVALUATOR)
    proof = json.loads((LOCAL / 'completion-verification.json').read_bytes())
    teacher_sha = proof['groups']['t']['weights']['raw_epoch_50.pth']['sha256']
    payload = {f'tools/baselines/{name}': LIBRARY / name for name in (RUNNER, 'sonar_response_kd_runtime.py')}
    with TemporaryDirectory() as temporary:
        run = Path(temporary) / 'run.sh'
        run.write_text(student_launcher(freeze, teacher_sha), encoding='utf-8', newline='\n')
        payload['run.sh'] = run
        hashes = {name: sha(path) for name, path in payload.items()}
        checks = '\n'.join(f'test "$(sha256sum {AB}/{name} | cut -d \' \' -f1)" = {digest}'
                           for name, digest in hashes.items())
        install(payload, f'''mkdir {AB}
tar --no-same-owner -xf "$incoming" -C {AB}
{checks}
bash -n {AB}/run.sh
''')
    dump(receipt_path, dict(remote=AB, task=TASK, teacher_sha256=teacher_sha, payload_sha256=hashes,
                           test_freeze_sha256=sha(OUT / 'freeze.json'), plan_sha256=sha(PLAN)))
    print(powershell(f'''$ErrorActionPreference = 'Stop'
$task = '{TASK}'
$existing = Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue
$prior = Get-ScheduledTask -TaskName '{PREVIOUS_TASK}'
$action = New-ScheduledTaskAction -Execute 'C:/Windows/System32/wsl.exe' -Argument '-d Ubuntu-22.04 -u root -e bash {AB}/run.sh'
if ($existing) {{
    if (${str(retry).lower()} -ne $true -or $existing.State -ne 'Ready' -or $existing.Actions[0].Arguments -ne $action.Arguments) {{ throw 'Task already exists' }}
}} else {{
    Register-ScheduledTask -TaskName $task -Action $action -Principal $prior.Principal -Settings $prior.Settings | Out-Null
}}
Start-ScheduledTask -TaskName $task
"task=$task state=$((Get-ScheduledTask -TaskName $task).State)"
''').strip(), flush=True)


def status_ab(print_result=True):
    result = bash(f'''cd {AB}
/usr/bin/python3 -B - <<'PY'
import json
from pathlib import Path

def read(p):
    path = Path(p)
    return json.loads(path.read_bytes()) if path.is_file() else {{}}

state = {{'launcher': read('launcher-exit.json'), 'concurrency': read('concurrency-check.json')}}
for group in ('a', 'b'):
    run = read(f'{{group}}/train/status.json') or read(f'{{group}}/preflight/status.json')
    log = next((p for p in (Path(f'{{group}}/train.log'), Path(f'{{group}}/preflight.log')) if p.is_file()), None)
    state[group] = {{key: run.get(key) for key in ('status', 'updates', 'completed_epochs', 'error')}}
    state[group]['scored'] = Path(f'{TEST}/{{group}}/completion.json').is_file()
    state[group]['log_tail'] = log.read_text(errors='replace').splitlines()[-4:] if log else []
print(json.dumps(state))
PY
''')
    state = json.loads(result)
    if print_result:
        print(json.dumps(state, indent=2))
    return state


def collect(group):
    names = ('metrics.json', 'predictions.json', 'completion.json', 'val885-check/metrics.json')
    output = OUT / group
    proof = read_remote(f'{TEST}/{group}', names)
    for name, payload in proof.items():
        file = output / name
        file.parent.mkdir(parents=True, exist_ok=True)
        if file.exists():
            assert file.read_bytes() == payload, file
        else:
            file.write_bytes(payload)
    receipt = json.loads(proof['completion.json'])
    freeze = json.loads((OUT / 'freeze.json').read_bytes())
    assert receipt['test_ledger_sha256'] == freeze['staged_ledger_sha256']
    assert receipt['test_gt_sha256'] == freeze['staged_gt_sha256']
    assert receipt['source_freeze_sha256'] == freeze['source_freeze_sha256']
    assert receipt['protocol_sha256'] == freeze['protocol_sha256']
    assert receipt['evaluator_sha256'] == freeze['evaluator_sha256']
    for field in ('metrics', 'predictions'):
        assert sha(output / f'{field}.json') == receipt[f'{field}_sha256']
    print(group, json.loads(proof['metrics.json'])['pooled'], flush=True)


def read_remote(directory, names):
    data = bash(f'''cd {directory}
/usr/bin/python3 -B - <<'PY'
from base64 import b64encode
from pathlib import Path
import json
print(json.dumps({{name: b64encode(Path(name).read_bytes()).decode() for name in {names!r}}}))
PY
''')
    return {name: b64decode(value) for name, value in json.loads(data).items()}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('test-tc', 'score-tc', 'deploy-ab', 'retry-ab', 'status-ab', 'collect'))
    parser.add_argument('groups', nargs='*', choices=('t', 'c', 'a', 'b'))
    args = parser.parse_args()
    if args.command == 'collect':
        for group in args.groups or ('t', 'c', 'a', 'b'):
            collect(group)
    else:
        {'test-tc': test_tc, 'score-tc': score_tc, 'deploy-ab': deploy_ab,
         'retry-ab': lambda: deploy_ab(retry=True), 'status-ab': status_ab}[args.command]()


if __name__ == '__main__':
    main()
