"""Check the 5090 camera sampling jobs and mirror their frozen evaluation."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time

from deploy_camera_sampling_comparisons_5090 import ARMS, CONFIG, HOST, ROOT, bash

RUN = ROOT / 'runs/recording-paper-scale/camera-coverage-controlled'
BASE = '/root/wzl/camera-coverage/runs'


def status(arms=tuple(item[1] for item in ARMS.values())):
    return json.loads(bash(f'''python3 - <<'PY'
import json
from pathlib import Path
root = Path('{BASE}')
out = {{}}
for arm in {arms!r}:
    path = root / arm
    training = path / 'train/status.json'
    exit_code = path / 'exit-code'
    report = json.loads(training.read_bytes()) if training.exists() else {{}}
    out[arm] = {{'training': report.get('status'), 'epochs': report.get('completed_epochs', 0),
                'val': {{n: {{m: v['pooled'][m] for m in ('mAP', 'AP50', 'AP95')}}
                        for n, v in report.get('val', {{}}).items()}},
                'exit': int(exit_code.read_text()) if exit_code.exists() else None}}
print(json.dumps(out))
PY'''))


def receive(arm, file):
    command = f'wsl.exe -d Ubuntu-22.04 -u root -- cat {BASE}/{arm}/{file}'
    return subprocess.check_output(['ssh', '-F', str(CONFIG), '-o', 'BatchMode=yes', HOST, command], timeout=25)


def collect(local, arm, data_sha, manifest_sha, *, seed=0,
            source_sha='9302919292c6d43642b3eb1dcb93f86335b0d28c487211045900a680dcaa880b'):
    names = ('train/status.json', 'train/resolved_config.py', 'preflight/status.json',
             'dev-d622/completion.json', 'dev-d622/metrics.json', 'dev-d622/predictions.json')
    files = {name: receive(arm, name) for name in names}
    training = json.loads(files['train/status.json'])
    preflight = json.loads(files['preflight/status.json'])
    completion = json.loads(files['dev-d622/completion.json'])
    identity = training['identity']
    assert training['status'] == completion['status'] == 'completed' and training['updates'] == 11250
    assert training['raw_sha256'] == completion['raw_sha256']
    assert identity['manifest_sha256'] == manifest_sha and identity['gpu'] == 'NVIDIA GeForce RTX 5090 D v2'
    assert identity['source_sha256'] == source_sha
    assert identity['seed'] == seed and not identity['test_content_read']
    assert identity == preflight['identity'] and preflight['status'] == 'preflight_passed'
    assert completion['processed_once'] == 622
    assert completion['dataset_sha256'] == data_sha['camera-dev-dataset.json']
    assert completion['coco_sha256'] == data_sha['camera-dev-coco.json']
    for key in ('metrics', 'predictions'):
        assert sha256(files[f'dev-d622/{key}.json']).hexdigest() == completion[f'{key}_sha256']
    for name, data in files.items():
        path = local / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            assert path.read_bytes() == data, path
        else:
            path.write_bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('status', 'collect', 'wait'))
    parser.add_argument('--seed', type=int, choices=(0, 1), default=0)
    args = parser.parse_args()
    jobs = {}
    if args.seed == 1:
        for path in sorted(RUN.glob('*/seed1/*/launch.json')):
            spec = json.loads(path.read_bytes())
            jobs[spec['arm']] = (path.parent, spec)
        if not jobs:
            raise SystemExit('There are no seed-one launches to check')
    while True:
        current = status(tuple(jobs)) if jobs else status()
        if args.mode != 'wait' or all(v['exit'] is not None for v in current.values()):
            print(json.dumps(current, indent=2), flush=True)
            break
        if any(v['exit'] not in (0, None) for v in current.values()):
            print(json.dumps(current, indent=2), flush=True)
            raise SystemExit('An experiment exited with an error')
        time.sleep(45)
    if args.mode == 'status':
        return
    if not all(v['exit'] == 0 for v in current.values()):
        raise SystemExit('Both evaluations must finish before collection')

    if jobs:
        for arm, (local, spec) in jobs.items():
            collect(local, arm, spec['dev_sha256'], spec['manifest_sha256'], seed=1, source_sha=spec['source_sha256'])
        return

    for key, (group, arm, _, hash_key) in ARMS.items():
        sampling = json.loads((RUN / group / 'sampling.json').read_bytes())
        collect(RUN / group / key, arm, sampling['dev_sha256'], sampling[hash_key])
    sampling = json.loads((RUN / 'frame-spacing/sampling.json').read_bytes())
    collect(RUN / 'frame-spacing/sparse-reference', 'b-coverage', sampling['dev_sha256'],
            sampling['sparse_manifest_sha256'])


if __name__ == '__main__':
    main()
