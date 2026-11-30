"""Evaluate the frozen 6:2:2 camera teacher once on Test885."""

from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from uuid import uuid4
import json
import subprocess
import tarfile

from deploy_camera_teacher_6_2_2 import CONFIG, HOST, REMOTE, RUN, SOURCE, REPO, ENV, LIB, ROOT, bash, sha
from collect_camera_teacher_6_2_2 import receive
from prepare_scene_baselines import CLASSES, dump
from recording_repartition_runtime import read


PLAN = ROOT / 'experiment/plans/uxo-camera-teacher-test885.md'
EVALUATOR = Path(__file__).with_name('evaluate_camera_contrast_dev.py')
DEST = RUN / 'test885'
GPU = 'NVIDIA GeForce RTX 5090 D v2'


def stage(data, frozen):
    from PIL import Image

    for name in ('test.txt', 'camera_test_coco.json', 'pairs.jsonl'):
        assert sha(SOURCE / name) == frozen['manifest_sha256'][name], name
    members = (SOURCE / 'test.txt').read_text().splitlines()
    coco = read(SOURCE / 'camera_test_coco.json')
    assert len(members) == len(set(members)) == 885 and [im['sample'] for im in coco['images']] == members
    assert [c['name'] for c in coco['categories']] == CLASSES
    annotations = {ann['image_id']: ann for ann in coco['annotations']}
    assert len(annotations) == len(coco['annotations']) == 885
    pair_by_sample = {}
    identities = defaultdict(lambda: defaultdict(set))
    with (SOURCE / 'pairs.jsonl').open(encoding='utf-8') as handle:
        for line in handle:
            pair = json.loads(line)
            role = pair['role']
            for field in ('sample', 'recording'):
                identities[field][role].add(pair[field])
            for field in ('file_sha256', 'pixel_sha256'):
                identities[field][role].add(pair['camera'][field])
            if role == 'test':
                assert pair['sample'] not in pair_by_sample
                pair_by_sample[pair['sample']] = pair
    assert len(identities['recording']['test']) == 13 and set(pair_by_sample) == set(members)
    for scopes in identities.values():
        assert not (scopes['train'] & scopes['val'] or scopes['train'] & scopes['test'] or scopes['val'] & scopes['test'])

    (data / 'camera').mkdir(parents=True)
    ledger, rows = {}, []
    for im in coco['images']:
        pair = pair_by_sample[im['sample']]
        camera = pair['camera']
        a = annotations[im['id']]
        assert im['id'] == pair['image_id'] and im['recording'] == pair['recording']
        assert im['file_name'] == camera['file_name'] and a['category_id'] == pair['category_id']
        relative = Path(im['file_name'])
        assert relative.parent.as_posix() == 'images/camera/test' and relative.stem == im['sample']
        source = SOURCE / relative
        assert sha(source) == camera['file_sha256']
        with Image.open(source) as image:
            assert image.size == (im['width'], im['height']) == (640, 360)
            assert sha256(image.tobytes()).hexdigest() == camera['pixel_sha256']
        x, y, w, h = a['bbox']
        assert 0 <= x < x + w <= 640 and 0 <= y < y + h <= 360
        name = f'camera/{relative.name}'
        copyfile(source, data / name)
        im['file_name'] = name
        ledger[name] = camera['file_sha256']
        rows.append(dict(sample_id=im['sample'], recording=im['recording'], role='test', scene_id=im['scene'],
                         width=640, height=360, fp_camera=name, fp_sonar=None, boxes_camera=[a['bbox']],
                         labels_camera=[a['category_id']-1], boxes_sonar=[], labels_sonar=[],
                         coco_camera_image_id=im['id'], source_image_sha256=camera['file_sha256'], deg_level='d0', deg_seed=0))
    for name, value in (('camera-test-dataset.json', rows), ('camera-test-coco.json', coco)):
        dump(data / name, value)
        ledger[name] = sha(data / name)
    dump(data / 'files-sha256.json', ledger)
    return ledger


def main():
    DEST.mkdir()
    training = read(RUN / 'train/status.json')
    source_freeze = SOURCE / 'freeze.json'
    assert training['status'] == 'completed' and training['completed_epochs'] == 50 and training['updates'] == 16600
    assert training['identity']['source_freeze_sha256'] == sha(source_freeze)
    assert sha(RUN / 'train/raw_epoch_50.pth') == training['raw_sha256']
    protocol = dict(gpu=GPU, source_freeze_sha256=sha(source_freeze), actual_raw_sha256=training['raw_sha256'],
                    config_sha256=sha(RUN / 'train/resolved_config.py'), evaluator_sha256=sha(EVALUATOR),
                    plan_sha256=sha(PLAN), split='test', count=885, recordings=13)
    with TemporaryDirectory() as temporary:
        folder = Path(temporary)
        data = folder / 'data'
        hashes = stage(data, read(source_freeze))
        protocol.update(input_sha256=hashes, input_ledger_sha256=sha(data / 'files-sha256.json'))
        dump(DEST / 'freeze.json', protocol)
        package = folder / f'uxo-test885-{uuid4().hex[:12]}.tar'
        with tarfile.open(package, 'w') as archive:
            for path, name in ((data, 'data'), (EVALUATOR, 'evaluate.py'), (PLAN, 'protocol.md'),
                               (DEST / 'freeze.json', 'freeze.json')):
                archive.add(path, arcname=name)
        digest = sha(package)
        subprocess.run(['scp', '-F', str(CONFIG), str(package), f'{HOST}:./{package.name}'], check=True, timeout=180)
        print(bash(f'''set -euo pipefail
cd {REMOTE}
test "$(nvidia-smi --query-gpu=name --format=csv,noheader)" = '{GPU}'
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test "$(sha256sum train/raw_epoch_50.pth | cut -d ' ' -f1)" = {protocol['actual_raw_sha256']}
test "$(sha256sum train/resolved_config.py | cut -d ' ' -f1)" = {protocol['config_sha256']}
incoming=/mnt/c/Users/Administrator/{package.name}
test "$(sha256sum "$incoming" | cut -d ' ' -f1)" = {digest}
mkdir test885
tar --no-same-owner -xf "$incoming" -C test885
rm -- "$incoming"
test "$(sha256sum test885/evaluate.py | cut -d ' ' -f1)" = {protocol['evaluator_sha256']}
test "$(sha256sum test885/data/files-sha256.json | cut -d ' ' -f1)" = {protocol['input_ledger_sha256']}
export PYTHONPATH={LIB}:{REPO}:{ENV} PYTHONDONTWRITEBYTECODE=1
/usr/bin/python3 -B -u test885/evaluate.py --run . --data test885/data --repo {REPO} --output test885/result --weight train/raw_epoch_50.pth --config train/resolved_config.py --expected-count 885 --expect-sha256 {protocol['actual_raw_sha256']} --source-label 'frozen Test885' > test885/eval.log 2>&1
tail -n 4 test885/eval.log
''').strip())
    artifact = {name: receive(f'test885/result/{name}.json') for name in ('completion', 'predictions', 'metrics')}
    receive('test885/eval.log')
    completion = read(artifact['completion'])
    assert completion['status'] == 'completed' and completion['processed_once'] == 885
    assert completion['raw_sha256'] == protocol['actual_raw_sha256']
    assert completion['dataset_sha256'] == hashes['camera-test-dataset.json']
    assert completion['coco_sha256'] == hashes['camera-test-coco.json']
    assert all(sha(artifact[name]) == completion[f'{name}_sha256'] for name in ('metrics', 'predictions'))
    print(json.dumps(read(artifact['metrics'])['pooled'], indent=2))


if __name__ == '__main__':
    main()
