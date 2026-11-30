"""Mirror the completed official-size pilot without modifying its checkpoints."""

from hashlib import sha256
import json
from pathlib import Path
import sys
import tarfile
import tempfile
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'runs/recording-repartition-5890/camera-diagnostics/square-resize'
REMOTE = '/root/wzl/recording-camera-diagnostics'
CASE = 'square-resize'
MEMBERS = (
    'square-resize.log',
    'square-resize-first-attempt.log',
    'failed-resource-sharer/square-resize.log',
    'failed-resource-sharer/square-resize/train/status.json',
    'square-resize/preflight/status.json',
    'square-resize/train/status.json',
    'square-resize/train/resolved_config.py',
    'square-resize/train/monitor_val_actual_raw_epoch010/metrics.json',
    'square-resize/train/monitor_val_actual_raw_epoch010/predictions.json',
    'square-resize/train/raw_epoch_10.pth',
)


def checkfiles(dest):
    train = dest / CASE / 'train'
    status = json.loads((train / 'status.json').read_bytes())
    preflight = json.loads((dest / CASE / 'preflight/status.json').read_bytes())
    assert status['status'] == 'completed' and status['run_sha256'] == preflight['run_sha256']
    assert status['total_updates'] == 4840 and status['schedule_updates'] == 24200
    metrics = json.loads((train / 'monitor_val_actual_raw_epoch010/metrics.json').read_bytes())
    assert status['val_pooled'] == metrics['pooled']
    assert metrics['counts']['images'] == metrics['counts']['gt'] == 1045
    with (train / 'raw_epoch_10.pth').open('rb') as stream:
        checksum = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(block)
    assert checksum.hexdigest() == status['raw_sha256']


def main():
    assert not OUT.exists()
    sys.path[:0] = [str(ROOT / f'tools/{folder}') for folder in ('baselines', 'maintenance')]
    from deploy_recording_repartition_5090 import bash
    from recording_paper_scale_5090 import transfer

    name = f'camera-square-resize-{uuid4().hex[:10]}.tar'
    prefix = '/mnt/c/Users/Administrator'
    status = bash(f'cat {REMOTE}/{CASE}/train/status.json')
    state = json.loads(status)
    assert state['status'] == 'completed', state['status']
    sha_lines = bash(f'''set -e
        cd {REMOTE}
        sha256sum {CASE}/train/epoch_10.pth {CASE}/train/raw_epoch_10.pth
        tar -cf {prefix}/{name} {' '.join(MEMBERS)}
    ''')
    digests = {}
    for line in sha_lines.splitlines():
        if line.strip():
            digest, name_in_archive = line.split(maxsplit=1)
            digests[name_in_archive] = digest
    assert digests[f'{CASE}/train/epoch_10.pth'] == state['checkpoint_sha256']
    assert digests[f'{CASE}/train/raw_epoch_10.pth'] == state['raw_sha256']

    with tempfile.TemporaryDirectory(dir=OUT.parent) as tmp:
        package = Path(tmp) / name
        transfer(package, name, upload=False)
        unpacked = Path(tmp) / 'mirror'
        with tarfile.open(package) as archive:
            assert set(archive.getnames()) == set(MEMBERS)
            archive.extractall(unpacked, filter='data')
        checkfiles(unpacked)
        unpacked.rename(OUT)
    (OUT / 'remote-sha256.json').write_text(json.dumps(digests, indent=2) + '\n', encoding='utf8')
    print(OUT)


if __name__ == '__main__':
    main()
