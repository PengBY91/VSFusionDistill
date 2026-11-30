"""Run the frozen sampling-model Test973 comparisons in two GPU jobs at a time."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys


def digest(path):
    result = sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            result.update(chunk)
    return result.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def main():
    output = Path(__file__).resolve().parent
    freeze = read(output / 'freeze.json')
    runs = output.parent
    test = runs / 'test973-eval'
    repo = Path('/root/wzl/workflow_baselines/source')
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], text=True).strip()
    assert gpu == freeze['gpu']
    assert all(digest(test / name) == sha for name, sha in freeze['input_sha256'].items())
    test_rows = read(test / 'camera-test-dataset.json')
    assert len(test_rows) == 973 and len({row['recording'] for row in test_rows}) == 13
    assert {row['role'] for row in test_rows} == {'test'}
    assert digest(output / 'evaluate_camera_contrast_dev.py') == freeze['evaluator_sha256']

    for record in freeze['arms']:
        arm = runs / record['run']
        status = read(arm / 'train/status.json')
        assert status['status'] == 'completed' and status['completed_epochs'] == 50 and status['updates'] == 11250
        assert status['identity']['gpu'] == freeze['gpu'] and status['identity']['seed'] == record['seed']
        assert status['raw_sha256'] == record['weight_sha256'] == digest(arm / 'train/raw_epoch_50.pth')
        assert digest(arm / 'train/resolved_config.py') == record['config_sha256']
        manifest_path = arm / 'data/manifest.json'
        assert digest(manifest_path) == record['manifest_sha256'] == status['identity']['manifest_sha256']
        manifest = read(manifest_path)
        roles = []
        for role in ('train', 'val'):
            name = f'camera-{role}-dataset.json'
            source = arm / 'data' / name
            assert digest(source) == manifest['files'][name]
            rows = read(source)
            assert {row['role'] for row in rows} == {role}
            roles.append(rows)
        for field in ('recording', 'sample_id', 'source_image_sha256'):
            train, val, held = ({row[field] for row in entries} for entries in [*roles, test_rows])
            assert not (train & val or train & held or val & held), (record['id'], field)

    def measure(record):
        key = record['id']
        with (output / f'{key}.log').open('x', encoding='utf-8') as log:
            subprocess.run([
                sys.executable, '-B', '-u', str(output / 'evaluate_camera_contrast_dev.py'),
                '--run', str(runs / record['run']), '--data', str(test), '--repo', str(repo),
                '--output', str(output / key), '--expected-count', '973',
                '--expect-sha256', record['weight_sha256'], '--source-label', 'frozen Test973',
            ], stdout=log, stderr=subprocess.STDOUT, check=True)
        print(key, 'completed', flush=True)
        return key, read(output / key / 'completion.json')

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = dict(pool.map(measure, freeze['arms']))
    (output / 'completion.json').write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
