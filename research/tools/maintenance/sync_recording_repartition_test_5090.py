"""Upload the frozen Test-to-5090 only after both new-split students finish.

This is a one-way diagnostic transport, not a training step.  It refuses to
materialize or transmit Test until both A and B status files are completed,
both point at a readable raw epoch-50 file, and the completed Train/Val copy
still verifies byte-for-byte.  Test labels then travel to the 5090 only for the
already declared post-training evaluation.
"""
import base64
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[2]
REMOTE = '/root/wzl/recording-repartition-5890'
DATA = ROOT / 'runs/recording-repartition-5890/data'
REMOTE_DATA = f'{REMOTE}/runs/recording-repartition-5890/data'
CONFIG = ROOT / 'tools/maintenance/ssh-5090.conf'
HOST = '5090-training'
PYTHON = '/root/pby/code/VSFusionDistill/.venv-gpu/bin/python'
LOCAL_A_TRAIN = ROOT / 'runs/recording-repartition-5890/student-a/train'
LOCAL_B_TRAIN = ROOT / 'runs/recording-repartition-5890/student-b/train'
REMOTE_A_STATUS = (f'{REMOTE}/runs/recording-repartition-5890/'
                   'student-a/train/status.json')
REMOTE_B_STATUS = (f'{REMOTE}/runs/recording-repartition-5890/'
                   'student-b/train/status.json')

sys.path.insert(0, str(ROOT / 'tools/baselines'))
from prepare_scene_baselines import sha
from recording_repartition_runtime import prepare_test, read, verify_test, verify_trainval


def ssh(command, timeout=900):
    return subprocess.check_output(
        ['ssh', '-F', str(CONFIG), HOST, command],
        timeout=timeout,
    ).decode('utf-8', 'replace')


def bash(script, timeout=900):
    encoded = base64.b64encode(script.encode()).decode()
    return ssh(f'wsl -d Ubuntu-22.04 -u root -e bash -lc '
               f'"echo {encoded} | base64 -d | bash -e"', timeout=timeout)


def assert_completed():
    a = read(ROOT / 'runs/recording-repartition-5890/student-a/train/status.json')
    b_text = ssh(f'wsl -d Ubuntu-22.04 -u root -e cat {REMOTE_B_STATUS}')
    b = json.loads(b_text)
    for group, status in (('a', a), ('b', b)):
        assert status['status'] == 'completed', f'{group} is not completed'
        assert status['test_content_read'] is False, f'{group} already read Test'
        assert status['raw_sha256'] and status['val_pooled'], f'{group} lacks frozen raw/Val evidence'
    a_raw = ROOT / 'runs/recording-repartition-5890/student-a/train/raw_epoch_50.pth'
    assert a_raw.is_file() and sha(a_raw) == a['raw_sha256'], 'a raw hash mismatch'
    b_hash = ssh(f'wsl -d Ubuntu-22.04 -u root -e sha256sum '
                 f'{REMOTE}/runs/recording-repartition-5890/student-b/train/raw_epoch_50.pth')
    assert b_hash.split()[0] == b['raw_sha256'], 'b raw hash mismatch'
    verify_trainval(DATA)
    return a, b, b_text


def mirror_b_status(status_text, status):
    """Persist the remote B status locally, with provenance, for the Test gate.

    The local file is a transport mirror, not a local training run.  The Test gate
    in recording_repartition_runtime.prepare_test reads this fixed path.
    """
    target = LOCAL_B_TRAIN / 'status.json'
    provenance = LOCAL_B_TRAIN / 'status-mirror.json'
    payload = status_text.encode('utf-8')
    digest = hashlib.sha256(payload).hexdigest()
    record = {
        'kind': 'remote_training_status_mirror',
        'not_a_local_training_run': True,
        'remote_host': '5090-training',
        'remote_path': REMOTE_B_STATUS,
        'remote_sha256': digest,
        'raw_sha256': status['raw_sha256'],
        'val_pooled': status['val_pooled'],
        'test_content_read': status['test_content_read'],
        'mirrored_at_utc': datetime.now(timezone.utc).isoformat(),
    }
    if target.exists():
        current = target.read_bytes()
        assert current == payload, (
            'local B status exists but differs from the remote completed status; '
            'refusing to overwrite without a matching provenance record'
        )
        if provenance.exists():
            prior = json.loads(provenance.read_text(encoding='utf-8'))
            assert prior.get('remote_sha256') == digest, 'B mirror provenance mismatch'
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix('.json.tmp')
        temporary.write_bytes(payload)
        temporary.replace(target)
    previous_meta = provenance.read_text(encoding='utf-8') if provenance.exists() else None
    record_text = json.dumps(record, ensure_ascii=False, indent=2) + '\n'
    if previous_meta != record_text:
        temporary = provenance.with_suffix('.json.tmp')
        temporary.write_text(record_text, encoding='utf-8')
        temporary.replace(provenance)
    return record


def mirror_a_status_to_remote():
    """Place the completed local A status beside the remote B status for Test.

    Remote evaluation of B needs both completed status files in the same run
    directory to enforce the Test gate.  This is an evidence mirror of the local
    A run, not an A training artifact on the 5090; a provenance sidecar records
    the local source path and SHA-256.
    """
    source = LOCAL_A_TRAIN / 'status.json'
    payload = source.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    status = json.loads(payload)
    assert status['status'] == 'completed' and status['test_content_read'] is False
    assert status['raw_sha256'], 'A lacks raw evidence'
    record = {
        'kind': 'local_training_status_mirror',
        'not_a_5090_training_run': True,
        'source_host': 'workflow-win',
        'source_path': str(source),
        'source_sha256': digest,
        'raw_sha256': status['raw_sha256'],
        'val_pooled': status['val_pooled'],
        'test_content_read': status['test_content_read'],
        'mirrored_at_utc': datetime.now(timezone.utc).isoformat(),
    }
    remote_hash = bash(f"""set -euo pipefail
if [ -f {REMOTE_A_STATUS} ]; then sha256sum {REMOTE_A_STATUS} | cut -d' ' -f1; else echo ABSENT; fi
""").strip()
    if remote_hash == digest:
        return record
    assert remote_hash == 'ABSENT', (
        'remote A status exists with a different hash; refusing to overwrite it'
    )
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary) / 'a-status'
        target = root / 'student-a/train'
        target.mkdir(parents=True)
        (target / 'status.json').write_bytes(payload)
        (target / 'status-mirror.json').write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'
        )
        package = Path(temporary) / 'recording-repartition-a-status.tar'
        with tarfile.open(package, 'w') as archive:
            archive.add(root / 'student-a', arcname='student-a')
        subprocess.run(
            ['scp', '-F', str(CONFIG), str(package), HOST + ':./' + package.name],
            check=True, timeout=900,
        )
    print(bash(f"""set -euo pipefail
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
tar -xf /mnt/c/Users/Administrator/recording-repartition-a-status.tar -C "$stage"
mkdir -p {REMOTE}/runs/recording-repartition-5890/student-a/train
cp -a "$stage/student-a/train/." {REMOTE}/runs/recording-repartition-5890/student-a/train/
sha256sum {REMOTE_A_STATUS} | cut -d' ' -f1
"""))
    return record


def materialize_local():
    names = [f'{side}-test-{kind}.json' for side in ('camera', 'sonar') for kind in ('coco', 'dataset')]
    if not any((DATA / name).exists() for name in names):
        prepare_test(DATA)
    else:
        assert all((DATA / name).exists() for name in names), 'partially materialized Test copy'
    verify_test(DATA)


def upload():
    ledger = read(DATA / 'test-files-sha256.json')
    metadata = ['test-members.json', 'test-files-sha256.json', 'test-freeze.json']
    files = [DATA / name for name in sorted(ledger)] + [DATA / name for name in metadata]
    for path in files:
        assert path.is_file(), path
        if path.name in ledger:
            assert sha(path) == ledger[path.name], path
    remote_state = bash(f"""set -euo pipefail
D={REMOTE_DATA}
if [ -f "$D/test-freeze.json" ]; then
  cd {REMOTE}/tools/baselines
  if {PYTHON} -c "from recording_repartition_runtime import verify_test; import sys; verify_test(sys.argv[1])" "$D" >/dev/null 2>&1
  then echo PRESENT
  else echo ABSENT
  fi
else
  echo ABSENT
fi
""").strip()
    if remote_state != 'PRESENT':
        with tempfile.TemporaryDirectory() as temporary:
            package = Path(temporary) / 'recording-repartition-test.tar'
            with tarfile.open(package, 'w') as archive:
                for path in files:
                    relative = path.relative_to(DATA).as_posix()
                    archive.add(path, arcname=f'test-upload/data/{relative}')
            subprocess.run(
                ['scp', '-F', str(CONFIG), str(package), HOST + ':./' + package.name],
                check=True, timeout=900,
            )
        print(bash(f"""set -euo pipefail
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
tar -xf /mnt/c/Users/Administrator/recording-repartition-test.tar -C "$stage"
mkdir -p {REMOTE_DATA}
cp -a "$stage/test-upload/data/." {REMOTE_DATA}/
"""))
    print(bash(f"""set -euo pipefail
cd {REMOTE}/tools/baselines
{PYTHON} - <<'PY'
from recording_repartition_runtime import verify_test
print(verify_test('{REMOTE_DATA}'))
PY
"""))


def main():
    _a, b, b_text = assert_completed()
    mirror = mirror_b_status(b_text, b)
    materialize_local()
    upload()
    remote_a = mirror_a_status_to_remote()
    print(json.dumps(dict(remote=REMOTE, data=REMOTE_DATA, test_count=973,
                          b_mirror=mirror, a_remote_mirror=remote_a,
                          gate='A and B completed before Test materialization'),
                     ensure_ascii=False))


if __name__ == '__main__':
    main()
