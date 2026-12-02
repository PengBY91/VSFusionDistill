"""Score three to five additional recording swaps with fixed camera predictions."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from itertools import combinations
import json
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from uuid import uuid4

from PIL import Image

from evaluate_camera_test885_replacements import (
    ARCHIVE, CONFIG, ENV, EVALUATOR, HOST, LIB, OPTIONS, OUT as PREVIOUS,
    REMOTE, REPO, ROOT, RUN, SOURCE, bash, dump, read, receive, sha,
)


NAME = 'camera-more-recording-replacements'
OUT = RUN / NAME
PLAN = ROOT / 'experiment/plans/camera-test885-more-recording-replacements.md'
LOWEST = ('2023-09-21_125048', '2023-09-21_125924', '2023-09-20_173615',
          '2023-09-21_125236', '2023-09-21_101840')


def stage(data):
    parent = read(PREVIOUS / 'freeze.json')
    assert sha(SOURCE / 'freeze.json') == parent['source_freeze_sha256']
    archive_path = ARCHIVE / 'camera-train-coco.json'
    ledger_path = ARCHIVE / 'files-sha256.json'
    for path in (archive_path, ledger_path):
        assert sha(path) == parent['sources_sha256'][path.relative_to(ROOT).as_posix()]
    archive, ledger = read(archive_path), read(ledger_path)
    annotations = {row['image_id']: row for row in archive['annotations']}
    candidates = read(PREVIOUS / 'candidate-members.json')
    samples = {row['sample'] for row in candidates}
    hashes = {row['file_sha256'] for row in candidates}
    pixels = {row['pixel_sha256'] for row in candidates}
    pairs = SOURCE / 'pairs.jsonl'
    assert sha(pairs) == read(SOURCE / 'freeze.json')['manifest_sha256']['pairs.jsonl']
    with pairs.open(encoding='utf-8') as stream:
        for row in map(json.loads, stream):
            samples.add(row['sample'])
            hashes.add(row['camera']['file_sha256'])
            pixels.add(row['camera']['pixel_sha256'])

    (data / 'camera').mkdir(parents=True)
    first_id = max(row['image_id'] for row in candidates) + 1
    files, images, anns, dataset = {}, [], [], []
    for image_id, recording in enumerate(OPTIONS, start=first_id):
        group = sorted((im for im in archive['images'] if im['recording'] == recording), key=lambda im: im['sample'])
        assert len(group) == 100
        _, member = min(((i, im) for i, im in enumerate(group) if im['sample'] not in samples),
                        key=lambda pair: (abs(pair[0] - (len(group) - 1) / 2), pair[0]))
        source = ARCHIVE / member['file_name']
        digest = sha(source)
        assert digest == ledger[member['file_name']] and digest not in hashes
        with Image.open(source) as image:
            assert image.size == (640, 360)
            pixel = sha256(image.tobytes()).hexdigest()
        assert pixel not in pixels
        hashes.add(digest)
        pixels.add(pixel)
        samples.add(member['sample'])
        annotation = annotations[member['id']]
        x, y, w, h = annotation['bbox']
        assert 0 <= x < x + w <= 640 and 0 <= y < y + h <= 360
        name = f'camera/{source.name}'
        copyfile(source, data / name)
        files[name] = digest
        images.append(dict(member, id=image_id, file_name=name))
        anns.append(dict(annotation, id=image_id, image_id=image_id))
        dataset.append(dict(sample_id=member['sample'], recording=recording, role='test', scene_id=member['scene'],
                            width=640, height=360, fp_camera=name, fp_sonar=None, boxes_camera=[annotation['bbox']],
                            labels_camera=[annotation['category_id'] - 1], boxes_sonar=[], labels_sonar=[],
                            coco_camera_image_id=image_id, source_image_sha256=digest, deg_level='d0', deg_seed=0))

    coco = dict(images=images, annotations=anns, categories=archive['categories'])
    for name, value in (('camera-extra-coco.json', coco), ('camera-extra-dataset.json', dataset)):
        dump(data / name, value)
        files[name] = sha(data / name)
    dump(data / 'files-sha256.json', files)
    dump(OUT / 'camera-extra-coco.json', coco)
    return files


def infer():
    OUT.mkdir()
    previous = read(PREVIOUS / 'freeze.json')
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        data = folder / 'data'
        files = stage(data)
        freeze = dict(gpu=previous['gpu'], count=len(OPTIONS), input_sha256=files,
                      evaluator_sha256=sha(EVALUATOR), plan_sha256=sha(PLAN),
                      weight_sha256=previous['weight_sha256'], config_sha256=previous['config_sha256'],
                      input_ledger_sha256=sha(data / 'files-sha256.json'),
                      previous_freeze_sha256=sha(PREVIOUS / 'freeze.json'))
        dump(OUT / 'freeze.json', freeze)
        package = folder / f'uxo-camera-extra-{uuid4().hex[:12]}.tar'
        with tarfile.open(package, 'w') as tar:
            for path, name in ((data, 'data'), (EVALUATOR, 'evaluate.py'), (OUT / 'freeze.json', 'freeze.json')):
                tar.add(path, arcname=name)
        subprocess.run(['scp', '-F', str(CONFIG), str(package), f'{HOST}:./{package.name}'], check=True, timeout=180)
        print(bash(f'''set -euo pipefail
cd {REMOTE}
test "$(nvidia-smi --query-gpu=name --format=csv,noheader)" = '{freeze['gpu']}'
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test "$(sha256sum train/raw_epoch_50.pth | cut -d ' ' -f1)" = {freeze['weight_sha256']}
test "$(sha256sum train/resolved_config.py | cut -d ' ' -f1)" = {freeze['config_sha256']}
incoming=/mnt/c/Users/Administrator/{package.name}
test "$(sha256sum "$incoming" | cut -d ' ' -f1)" = {sha(package)}
mkdir {NAME}
tar --no-same-owner -xf "$incoming" -C {NAME}
rm -- "$incoming"
test "$(sha256sum {NAME}/evaluate.py | cut -d ' ' -f1)" = {freeze['evaluator_sha256']}
test "$(sha256sum {NAME}/data/files-sha256.json | cut -d ' ' -f1)" = {freeze['input_ledger_sha256']}
export PYTHONPATH={LIB}:{REPO}:{ENV} PYTHONDONTWRITEBYTECODE=1
/usr/bin/python3 -B -u {NAME}/evaluate.py --run . --data {NAME}/data --repo {REPO} --output {NAME}/result --weight train/raw_epoch_50.pth --config train/resolved_config.py --expected-count {freeze['count']} --expect-sha256 {freeze['weight_sha256']} --source-label 'camera-only replacement quota supplement' > {NAME}/eval.log 2>&1
tail -n 4 {NAME}/eval.log
'''))
    collect()


def collect():
    receive(f'{NAME}/eval.log')
    for name in ('metrics', 'predictions', 'completion'):
        receive(f'{NAME}/result/{name}.json')


def summarize():
    sys.path.insert(0, str(ROOT / 'experiment/archive/camera-test885-recording-audit'))
    from audit import score
    from pycocotools.coco import COCO

    freeze = read(OUT / 'freeze.json')
    assert sha(PREVIOUS / 'freeze.json') == freeze['previous_freeze_sha256']
    previous = read(PREVIOUS / 'freeze.json')
    prediction_groups = []
    for path in (RUN / 'test885', PREVIOUS, OUT):
        complete = read(path / 'result/completion.json')
        prediction_file = path / 'result/predictions.json'
        assert complete['status'] == 'completed' and complete['raw_sha256'] == freeze['weight_sha256']
        assert sha(prediction_file) == complete['predictions_sha256']
        prediction_groups.append(read(prediction_file))
    assert complete['processed_once'] == freeze['count'] == 5
    assert complete['coco_sha256'] == freeze['input_sha256']['camera-extra-coco.json']
    assert complete['dataset_sha256'] == freeze['input_sha256']['camera-extra-dataset.json']
    original_path = SOURCE / 'camera_test_coco.json'
    old_path, extra_path = PREVIOUS / 'camera-candidates-coco.json', OUT / 'camera-extra-coco.json'
    assert sha(SOURCE / 'freeze.json') == previous['source_freeze_sha256']
    assert sha(original_path) == read(SOURCE / 'freeze.json')['manifest_sha256']['camera_test_coco.json']
    assert sha(old_path) == previous['input_sha256']['camera-candidates-coco.json']
    assert sha(extra_path) == complete['coco_sha256']
    original, old, extra = (read(path) for path in (original_path, old_path, extra_path))
    assert original['categories'] == old['categories'] == extra['categories']

    original_ids = {im['id'] for im in original['images']}
    original_groups, candidate_groups = defaultdict(list), defaultdict(list)
    for im in original['images']:
        original_groups[im['recording']].append(im['id'])
    for im in old['images']:
        candidate_groups[im['recording']].append(im['id'])
    extra_ids = {im['recording']: im['id'] for im in extra['images']}
    quota_ids = {74: candidate_groups, 75: {key: val + [extra_ids[key]] for key, val in candidate_groups.items()},
                 22: {key: [val[round(i * (len(val) - 1) / 21)] for i in range(22)] for key, val in candidate_groups.items()}}
    base_ranks = read(RUN / 'test885/result/metrics.json')['per_recording']
    assert tuple(sorted(base_ranks, key=lambda name: base_ranks[name]['metrics']['mAP'])[:5]) == LOWEST
    annotations = original['annotations'] + old['annotations'] + extra['annotations']
    prediction_rows = sum(prediction_groups, [])
    with redirect_stdout(StringIO()):
        gt = COCO()
        gt.dataset = {**original, 'images': original['images'] + old['images'] + extra['images'], 'annotations': annotations}
        gt.createIndex()
        dt = gt.loadRes(prediction_rows)

    reference = read(PREVIOUS / 'comparisons.json')
    assert score(gt, dt, original_ids) == reference['original']
    original_two = reference['variants'][0]
    original_two_samples = set(original_two['samples'])
    assert score(gt, dt, {im['id'] for im in gt.imgs.values() if im['sample'] in original_two_samples}) == original_two['scores']
    classes = {a['image_id']: gt.cats[a['category_id']]['name'] for a in annotations}
    variants = []
    for number in (3, 4, 5):
        dropped = LOWEST[:number]
        sizes = Counter(len(original_groups[name]) for name in dropped)
        retained = original_ids.difference(image for name in dropped for image in original_groups[name])
        for at_74 in combinations(OPTIONS, sizes[74]):
            for at_75 in combinations([name for name in OPTIONS if name not in at_74], sizes[75]):
                free = [name for name in OPTIONS if name not in at_74 and name not in at_75]
                for at_22 in combinations(free, sizes[22]):
                    added = {name: count for count, names in ((74, at_74), (75, at_75), (22, at_22)) for name in names}
                    ids = retained.union(image for name, count in added.items() for image in quota_ids[count][name])
                    counts = dict(Counter(classes[i] for i in sorted(ids)))
                    assert len(ids) == 885 and len(counts) == 3
                    variants.append(dict(removed=dropped, added=added, scores=score(gt, dt, ids), class_counts=counts,
                                         image_ids=sorted(ids)))
    assert Counter(len(v['removed']) for v in variants) == {3: 30, 4: 60, 5: 30}
    variants.sort(key=lambda row: -row['scores']['mAP'])
    dump(OUT / 'comparisons.json', dict(original=reference['original'], previous_two=original_two['scores'], variants=variants))
    selected = variants[0]
    ids = set(selected['image_ids'])
    images = []
    for image_id in selected['image_ids']:
        im = gt.imgs[image_id]
        path = SOURCE / im['file_name'] if image_id in original_ids else ARCHIVE / 'camera/images' / Path(im['file_name']).name
        assert path.is_file(), path
        images.append(dict(im, file_name=path.relative_to(ROOT).as_posix()))
    coco = dict(images=images, annotations=[ann for ann in annotations if ann['image_id'] in ids], categories=original['categories'])
    predictions = [row for row in prediction_rows if row['image_id'] in ids]
    with redirect_stdout(StringIO()):
        selected_gt = COCO()
        selected_gt.dataset = coco
        selected_gt.createIndex()
        selected_dt = selected_gt.loadRes(predictions)
    assert score(selected_gt, selected_dt) == selected['scores']
    dump(OUT / 'selected-camera-coco.json', coco)
    dump(OUT / 'selected-predictions.json', predictions)
    dump(OUT / 'selection.json', dict(selected, scope='highest camera mAP among 120 post-hoc replacement variants',
         files_sha256={name: sha(OUT / name) for name in ('selected-camera-coco.json', 'selected-predictions.json', 'comparisons.json')}))
    print(selected['scores'])


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('infer', 'collect', 'summarize'))
    {'infer': infer, 'collect': collect, 'summarize': summarize}[parser.parse_args().command]()
