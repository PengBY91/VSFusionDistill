"""Inspect the active 5090 camera teacher and recover its final artifacts."""

from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess
from time import sleep

from deploy_camera_teacher_6_2_2 import CONFIG, HOST, REMOTE, RUN, bash, sha


def snapshot():
    payload = bash(f'''cd {REMOTE}
python3 - <<'PY'
import json
from pathlib import Path

def read(path):
    return json.loads(Path(path).read_bytes()) if Path(path).exists() else {{}}

preflight = read('preflight/status.json')
train = read('train/status.json')
last = ''
for path in ('preflight.log', 'train.log'):
    if Path(path).exists():
        lines = Path(path).read_text(errors='replace').splitlines()
        last = next((line for line in reversed(lines) if 'Epoch(train)' in line), lines[-1] if lines else '')
print(json.dumps(dict(preflight=preflight.get('status'), training=train.get('status'),
      epochs=train.get('completed_epochs'), updates=train.get('updates'), val=train.get('val', {{}}),
      error=train.get('error') or preflight.get('error'), exit=read('launcher-exit.json'), latest=last)))
PY
''')
    return json.loads(payload)


def receive(name, *, checksum=None, replace=False):
    target = RUN / name
    if target.exists() and not replace:
        if checksum is not None and sha(target) != checksum:
            raise ValueError(f'Existing artifact differs from checkpoint hash: {target}')
        return target
    target.parent.mkdir(exist_ok=True, parents=True)
    temporary = target.with_name(target.name + '.part')
    command = f'wsl.exe -d Ubuntu-22.04 -u root -- cat {REMOTE}/{name}'
    with temporary.open('wb') as handle:
        subprocess.run(['ssh', '-F', str(CONFIG), '-o', 'BatchMode=yes', HOST, command],
                       stdout=handle, check=True, timeout=300)
    if checksum is not None and sha(temporary) != checksum:
        raise ValueError(f'Download checksum differs: {temporary}')
    temporary.replace(target)
    return target


def collect():
    state = snapshot()
    assert state['exit'].get('exit_code') == 0 and state['training'] == 'completed'
    training = json.loads(receive('train/status.json').read_bytes())
    preflight = json.loads(receive('preflight/status.json').read_bytes())
    deployed = json.loads((RUN / 'deployment.json').read_bytes())
    assert preflight['status'] == 'preflight_passed' and training['identity'] == preflight['identity']
    identity = training['identity']
    assert identity['counts'] == {'train': 2655, 'val': 885} and identity['total_updates'] == 16600
    assert identity['camera_data_sha256'] == deployed['dataset']['dataset_sha256']
    assert identity['source_freeze_sha256'] == deployed['dataset']['source_freeze_sha256']
    assert identity['runner_sha256'] == deployed['runner_sha256'] and identity['plan_sha256'] == deployed['plan_sha256']
    assert identity['sonar_input'] is identity['test_content_read'] is False
    assert training['completed_epochs'] == 50 and training['updates'] == 16600
    for name in ('launcher.log', 'launcher-exit.json', 'preflight.log', 'preflight/resolved_config.py',
                 'train.log', 'train/resolved_config.py'):
        receive(name)
    for epoch in (10, 20, 30, 40, 50):
        folder = f'train/monitor_val_actual_raw_epoch{epoch:03d}'
        metric = json.loads(receive(f'{folder}/metrics.json').read_bytes())
        assert metric['counts']['images'] == metric['counts']['gt'] == 885 and len(metric['per_recording']) == 11
        strict = json.loads(receive(f'{folder}/high-iou.json').read_bytes())
        assert training['val'][str(epoch)]['pooled'] == {**metric['pooled'], **strict}
        receive(f'{folder}/predictions.json')
    receive('train/' + training['raw_checkpoint'], checksum=training['raw_sha256'])
    receive('train/' + training['full_checkpoint'], checksum=training['checkpoint_sha256'])
    return training


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('status', 'wait', 'collect'))
    args = parser.parse_args()
    if args.mode == 'status':
        print(json.dumps(snapshot(), ensure_ascii=False))
        return
    if args.mode == 'wait':
        previous = None
        while True:
            status = snapshot()
            progress = (status['preflight'], status['training'], status['epochs'], status['exit'])
            if progress != previous:
                print(json.dumps(status, ensure_ascii=False), flush=True)
                previous = progress
            if status['exit']:
                break
            sleep(45)
    training = collect()
    print(json.dumps(dict(status=training['status'], updates=training['updates'],
                          raw_sha256=training['raw_sha256'], val50=training['val']['50']), indent=2))


if __name__ == '__main__':
    main()
