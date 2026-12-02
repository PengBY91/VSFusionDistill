"""Evaluate archived camera-only recordings and rescore fixed Test885 replacements."""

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

from collect_camera_teacher_6_2_2 import receive
from deploy_camera_teacher_6_2_2 import CONFIG, ENV, HOST, LIB, REMOTE, REPO, ROOT, RUN, SOURCE, bash, sha
from prepare_scene_baselines import dump


NAME = 'camera-cross-class-replacement'
OUT = RUN / NAME
PLAN = ROOT / 'experiment/plans/camera-test885-cross-class-replacement.md'
ARCHIVE = ROOT / 'DataSet/archive/camera_more_recordings_trainval_verified'
EVALUATOR = Path(__file__).with_name('evaluate_camera_contrast_dev.py')
OPTIONS = ('2023-09-20_173329', '2023-09-21_100927', '2023-09-21_101131',
           '2023-09-21_110229', '2023-09-21_110411')
REMOVE = ('2023-09-21_125048', '2023-09-21_125924')
COUNT = 74


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def stage(data):
    source_coco = ARCHIVE / 'camera-train-coco.json'
    review = ARCHIVE / 'assistant-camera-review.json'
    ledger_path = ARCHIVE / 'files-sha256.json'
    verification = ARCHIVE / 'verification.json'
    assert read(verification)['passed'] and read(verification)['all_images_hash_decode_verified']
    ledger = read(ledger_path)
    archive = read(source_coco)
    approved = {row['recording']: row['accepted_ordinals'] for row in read(review)}
    parent_annotations = {row['image_id']: row for row in archive['annotations']}
    base = read(SOURCE / 'freeze.json')
    pairs_path = SOURCE / 'pairs.jsonl'
    assert sha(pairs_path) == base['manifest_sha256']['pairs.jsonl']
    with pairs_path.open(encoding='utf-8') as file:
        pairs = [json.loads(line) for line in file]
    recordings = {row['recording'] for row in pairs}
    assert not recordings.intersection(OPTIONS)
    samples = {row['sample'] for row in pairs}
    files = {row['camera']['file_sha256'] for row in pairs}
    pixels = {row['camera']['pixel_sha256'] for row in pairs}
    original_count = base['roles']['test']['pairs']
    assert original_count == 885

    (data / 'camera').mkdir(parents=True)
    images, anns, dataset, entries, hashes = [], [], [], [], {}
    for recording in OPTIONS:
        group = sorted((im for im in archive['images'] if im['recording'] == recording), key=lambda im: im['sample'])
        assert len(group) == 100 and approved[recording] == list(range(100)), recording
        for i in range(COUNT):
            member = group[round(i * (len(group) - 1) / (COUNT - 1))]
            sample = member['sample']
            source = ARCHIVE / member['file_name']
            digest = sha(source)
            assert digest == ledger[member['file_name']], source
            with Image.open(source) as image:
                assert image.size == (640, 360) == (member['width'], member['height'])
                decoded = sha256(image.tobytes()).hexdigest()
            assert sample not in samples and digest not in files and decoded not in pixels, sample
            samples.add(sample)
            files.add(digest)
            pixels.add(decoded)
            annotation = parent_annotations[member['id']]
            x, y, w, h = annotation['bbox']
            assert 0 <= x < x + w <= 640 and 0 <= y < y + h <= 360
            cid = annotation['category_id']
            assert cid == (1 if recording == OPTIONS[0] else 2)
            new_id = original_count + len(images) + 1
            name = f'camera/{source.name}'
            copyfile(source, data / name)
            hashes[name] = digest
            images.append(dict(member, id=new_id, file_name=name))
            anns.append(dict(annotation, id=new_id, image_id=new_id))
            entries.append(dict(sample=sample, image_id=new_id, recording=recording, class_id=cid,
                                source=source.relative_to(ROOT).as_posix(), file_sha256=digest, pixel_sha256=decoded))
            dataset.append(dict(sample_id=sample, recording=recording, role='test', scene_id=member['scene'],
                                width=640, height=360, fp_camera=name, fp_sonar=None, boxes_camera=[annotation['bbox']],
                                labels_camera=[cid - 1], boxes_sonar=[], labels_sonar=[], coco_camera_image_id=new_id,
                                source_image_sha256=digest, deg_level='d0', deg_seed=0))

    coco = dict(images=images, annotations=anns, categories=archive['categories'])
    assert coco['categories'] == read(SOURCE / 'camera_test_coco.json')['categories']
    assert len(dataset) == len(OPTIONS) * COUNT == 370
    for name, content in (('camera-candidates-dataset.json', dataset), ('camera-candidates-coco.json', coco)):
        dump(data / name, content)
        hashes[name] = sha(data / name)
    dump(data / 'files-sha256.json', hashes)
    dump(OUT / 'candidate-members.json', entries)
    dump(OUT / 'camera-candidates-coco.json', coco)
    return hashes, {p.relative_to(ROOT).as_posix(): sha(p) for p in (source_coco, review, ledger_path, verification)}


def infer():
    OUT.mkdir()
    original = read(RUN / 'test885/freeze.json')
    weight = RUN / 'train/raw_epoch_50.pth'
    config = RUN / 'train/resolved_config.py'
    assert sha(weight) == original['actual_raw_sha256'] and sha(config) == original['config_sha256']
    with TemporaryDirectory() as temporary:
        folder = Path(temporary)
        data = folder / 'data'
        hashes, source_hashes = stage(data)
        freeze = dict(count=len(OPTIONS) * COUNT, recordings=OPTIONS, each=COUNT, gpu=original['gpu'],
                      weight_sha256=sha(weight), config_sha256=sha(config), evaluator_sha256=sha(EVALUATOR),
                      plan_sha256=sha(PLAN), script_sha256=sha(Path(__file__)), input_sha256=hashes,
                      sources_sha256=source_hashes, source_freeze_sha256=sha(SOURCE / 'freeze.json'),
                      input_ledger_sha256=sha(data / 'files-sha256.json'))
        dump(OUT / 'freeze.json', freeze)
        package = folder / f'uxo-camera-replacement-{uuid4().hex[:12]}.tar'
        with tarfile.open(package, 'w') as archive:
            for path, name in ((data, 'data'), (EVALUATOR, 'evaluate.py'), (PLAN, 'protocol.md'),
                               (OUT / 'freeze.json', 'freeze.json')):
                archive.add(path, arcname=name)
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
/usr/bin/python3 -B -u {NAME}/evaluate.py --run . --data {NAME}/data --repo {REPO} --output {NAME}/result --weight train/raw_epoch_50.pth --config train/resolved_config.py --expected-count {freeze['count']} --expect-sha256 {freeze['weight_sha256']} --source-label 'camera-only cross-class replacement candidates' > {NAME}/eval.log 2>&1
tail -n 4 {NAME}/eval.log
'''))
    collect()


def collect():
    receive(f'{NAME}/eval.log')
    for name in ('completion', 'metrics', 'predictions'):
        receive(f'{NAME}/result/{name}.json')


def summarize():
    sys.path.insert(0, str(ROOT / 'experiment/archive/camera-test885-recording-audit'))
    from audit import score
    from pycocotools.coco import COCO

    freeze = read(OUT / 'freeze.json')
    complete = read(OUT / 'result/completion.json')
    assert complete['status'] == 'completed' and complete['processed_once'] == freeze['count']
    assert complete['raw_sha256'] == freeze['weight_sha256']
    assert complete['coco_sha256'] == freeze['input_sha256']['camera-candidates-coco.json']
    assert complete['dataset_sha256'] == freeze['input_sha256']['camera-candidates-dataset.json']
    assert sha(OUT / 'camera-candidates-coco.json') == complete['coco_sha256']
    new_predictions = OUT / 'result/predictions.json'
    assert sha(new_predictions) == complete['predictions_sha256']
    original_predictions = RUN / 'test885/result/predictions.json'
    assert sha(original_predictions) == read(RUN / 'test885/result/completion.json')['predictions_sha256']
    assert sha(SOURCE / 'freeze.json') == freeze['source_freeze_sha256']
    original_gt = SOURCE / 'camera_test_coco.json'
    assert sha(original_gt) == read(SOURCE / 'freeze.json')['manifest_sha256']['camera_test_coco.json']
    base = read(original_gt)
    candidates = read(OUT / 'camera-candidates-coco.json')
    assert base['categories'] == candidates['categories']
    groups = defaultdict(list)
    for image in base['images'] + candidates['images']:
        groups[image['recording']].append(image['id'])

    with redirect_stdout(StringIO()):
        gt = COCO()
        gt.dataset = {**base, 'images': base['images'] + candidates['images'],
                      'annotations': base['annotations'] + candidates['annotations']}
        gt.createIndex()
        dt = gt.loadRes(read(original_predictions) + read(new_predictions))
    base_ids = {im['id'] for im in base['images']}
    original_scores = score(gt, dt, base_ids)
    saved_original = read(RUN / 'test885/result/metrics.json')['pooled']
    for key in ('mAP', 'AP50', 'AP75', 'AP90', 'AP95'):
        assert abs(original_scores[key] - saved_original[key]) < 1e-12, key
    candidate_ids = {im['id'] for im in candidates['images']}
    observed = score(gt, dt, candidate_ids)
    remote_metrics = OUT / 'result/metrics.json'
    assert sha(remote_metrics) == complete['metrics_sha256']
    saved_candidates = read(remote_metrics)['pooled']
    for key in ('mAP', 'AP50', 'AP75', 'AP90', 'AP95'):
        assert abs(observed[key] - saved_candidates[key]) < 1e-12, key

    classes = {a['image_id']: gt.cats[a['category_id']]['name'] for a in gt.dataset['annotations']}
    variants = []
    for number in (1, 2):
        for removed in combinations(REMOVE, number):
            for added in combinations(OPTIONS, number):
                ids = base_ids.difference(image for name in removed for image in groups[name])
                ids.update(image for name in added for image in groups[name])
                counts = dict(Counter(classes[i] for i in sorted(ids)))
                assert len(ids) == len(base_ids) == 885 and len(counts) == 3
                scores = score(gt, dt, ids)
                variants.append(dict(removed=removed, added=added, scores=scores, class_counts=counts,
                                     samples=[gt.imgs[i]['sample'] for i in sorted(ids)]))
    assert len(variants) == 20
    variants.sort(key=lambda row: -row['scores']['mAP'])
    dump(OUT / 'comparisons.json', dict(original=original_scores,
         original_class_counts=dict(Counter(classes[i] for i in sorted(base_ids))),
         candidate_recordings={name: score(gt, dt, groups[name]) for name in OPTIONS}, variants=variants))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('infer', 'collect', 'summarize'))
    {'infer': infer, 'collect': collect, 'summarize': summarize}[parser.parse_args().command]()
