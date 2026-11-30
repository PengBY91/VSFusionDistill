"""Copy completed pilot predictions and raw checkpoints with hash verification."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tarfile
import tempfile
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[3]
DEST = ROOT / 'runs/recording-repartition-5890/camera-localization-followup'
REMOTE = '/root/wzl/recording-camera-localization-followup'
ARMS = ('control', 'l1', 'affine', 'horizontal', 'seed1-control', 'seed1-affine')


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def collect(arm):
    sys.path[:0] = [str(ROOT / f'tools/{p}') for p in ('baselines','maintenance')]
    from deploy_recording_repartition_5090 import bash
    from recording_paper_scale_5090 import transfer

    case = DEST / arm
    if case.exists():
        status = read(case / 'status.json')
        assert status['status'] == 'completed' and digest(case / 'raw.pth') == status['raw_sha256']
        return

    epochs = 4 if arm.startswith('seed1-') else 2
    members = [f'{arm}/status.json', f'{arm}/raw.pth', f'{arm}/resolved_config.py']
    for epoch in range(1, epochs + 1):
        pre = f'{arm}/monitor_val_actual_raw_epoch{epoch:03d}'
        members.extend([f'{pre}/predictions.json', f'{pre}/metrics.json'])
    support = f'{arm}.log'
    if arm == 'control':
        members.extend(['first-launch/control.log', 'finetune.py'])
    if arm == 'horizontal':
        members.append('finetune-horizontal.py')
    if arm == 'seed1-control':
        members.append('finetune-replication.py')
    members.append(support)

    name = f'camera-localization-{arm}-{uuid4().hex[:10]}.tar'
    response = bash(f'''cd {REMOTE}
grep -q '"status": "completed"' {arm}/status.json
sha256sum {arm}/epoch_{epochs}.pth
tar -cf /mnt/c/Users/Administrator/{name} {' '.join(members)}
''')
    checkpoint_sha = response.strip().split()[0]
    with tempfile.TemporaryDirectory(dir=DEST) as tmp:
        package = Path(tmp) / name
        transfer(package, name, upload=False)
        with tarfile.open(package) as archive:
            assert set(archive.getnames()) == set(members)
            archive.extractall(tmp, filter='data')
        directory = Path(tmp) / arm
        summary = read(directory / 'status.json')
        assert summary['status'] == 'completed' and summary['steps'] == 484 * epochs
        assert summary['checkpoint_sha256'] == checkpoint_sha and not summary['test_content_read']
        assert digest(directory / 'raw.pth') == summary['raw_sha256']
        assert digest(directory / 'resolved_config.py') == summary['config_sha256']
        for e in range(1, epochs + 1):
            info = read(directory / f'monitor_val_actual_raw_epoch{e:03d}/metrics.json')
            assert info['counts']['gt'] == info['counts']['images'] == 1045
        (Path(tmp) / support).rename(directory / 'train.log')
        for code in ('finetune.py', 'finetune-horizontal.py', 'finetune-replication.py'):
            if (Path(tmp) / code).is_file():
                assert digest(Path(tmp) / code) == summary['source_sha256']
                (Path(tmp) / code).rename(directory / 'training-source.py')
        if (Path(tmp) / 'first-launch').is_dir():
            (Path(tmp) / 'first-launch').rename(directory / 'first-launch')
        directory.rename(case)
    print(arm, 'completed; artifact hashes verified', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arms', nargs='+', choices=ARMS)
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    for item in args.arms:
        collect(item)
