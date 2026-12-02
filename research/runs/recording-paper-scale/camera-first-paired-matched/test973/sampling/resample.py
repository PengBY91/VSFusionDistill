"""Freeze two recording-based Test973 subsets and score fixed predictions."""

import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
SOURCE = ROOT / 'DataSet/paired_scene_coverage_compact/recording-repartition'
TARGET = 200
PER_RECORDING = 100
FILES = ('camera_test_coco.json', 'sonar_test_coco.json', 'test.txt', 'verification.json')


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(path, payload):
    with path.open('x', encoding='utf-8', newline='\n') as handle:
        handle.write(json.dumps(payload, indent=2, ensure_ascii=False) + '\n')


def identity(coco):
    categories = {item['image_id']: item['category_id'] for item in coco['annotations']}
    return {
        item['id']: (item['sample'], item['recording'], categories[item['id']])
        for item in coco['images']
    }


def quotas_for_all(by_recording):
    quotas = dict.fromkeys(sorted(by_recording), 0)
    remaining = TARGET
    while remaining:
        active = [name for name, count in quotas.items() if count < len(by_recording[name])]
        assert active, 'Insufficient class capacity'
        for name in active[:remaining]:
            quotas[name] += 1
            remaining -= 1
    return quotas


def midpoint_sample(images, quota):
    ordered = sorted(images, key=lambda item: int(item['sample'].rsplit('_', 1)[1]))
    assert 0 < quota <= len(ordered)
    return [ordered[((2 * i + 1) * len(ordered)) // (2 * quota)] for i in range(quota)]


def freeze():
    source_freeze = read(SOURCE / 'freeze.json')
    hashes = {name: sha(SOURCE / name) for name in FILES}
    assert all(hashes[name] == source_freeze['release_sha256'][name] for name in FILES)
    camera = read(SOURCE / 'camera_test_coco.json')
    sonar = read(SOURCE / 'sonar_test_coco.json')
    release_ids = identity(camera)
    test_pairs = (SOURCE / 'test.txt').read_text(encoding='utf-8').splitlines()
    assert release_ids == identity(sonar)
    assert len(release_ids) == len(test_pairs) == 973
    assert {item[0] for item in release_ids.values()} == set(test_pairs)
    by_class = defaultdict(lambda: defaultdict(list))
    for image in camera['images']:
        category = release_ids[image['id']][2]
        by_class[category][image['recording']].append(image)

    two, all_recordings = {}, {}
    for recordings in by_class.values():
        eligible = {name: PER_RECORDING for name, images in sorted(recordings.items())
                    if len(images) >= PER_RECORDING}
        assert len(eligible) == TARGET // PER_RECORDING
        two.update(eligible)
        all_recordings.update(quotas_for_all(recordings))
    grouped = {name: items for category in by_class.values() for name, items in category.items()}
    panels = {}
    for name, quotas in [('six_recordings', two), ('all_recordings', all_recordings)]:
        rows = sorted((image for rec, quota in quotas.items()
                       for image in midpoint_sample(grouped[rec], quota)), key=lambda image: image['id'])
        ids = [image['id'] for image in rows]
        assert len(ids) == len(set(ids)) == len(by_class) * TARGET == 600
        assert Counter(release_ids[i][2] for i in ids) == dict.fromkeys(by_class, TARGET)
        panels[name] = {
            'recording_quotas': quotas,
            'scene_counts': dict(sorted(Counter(image['scene'] for image in rows).items())),
            'sample_ids': [image['sample'] for image in rows],
            'image_ids': ids,
        }
    assert len(panels['all_recordings']['recording_quotas']) == len(grouped) == 13
    links = read(SOURCE / 'verification.json')['repeated_or_duplicate_recording_links']
    write_new(HERE / 'manifest.json', {
        'source_sha256': hashes,
        'repeated_recording_links': [pair for pair in links if set(pair) <= grouped.keys()],
        'sampling_basis': 'ARIS frame index order and centered sample-rank quantiles',
        'panels': panels,
    })


def score():
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    manifest_path = HERE / 'manifest.json'
    manifest = read(manifest_path)
    for name, digest in manifest['source_sha256'].items():
        assert sha(SOURCE / name) == digest
    parent = HERE.parent
    proof = read(parent / 'completion.json')
    predictions = parent / 'predictions.json'
    assert sha(predictions) == proof['predictions_sha256']
    assert sha(parent / 'metrics.json') == proof['metrics_sha256']

    with redirect_stdout(io.StringIO()):
        gt = COCO(str(SOURCE / 'camera_test_coco.json'))
        dt = gt.loadRes(str(predictions))

    def evaluate(ids, category=None):
        with redirect_stdout(io.StringIO()):
            evaluator = COCOeval(gt, dt, 'bbox')
            evaluator.params.imgIds = ids
            if category is not None:
                evaluator.params.catIds = [category]
            evaluator.evaluate()
            evaluator.accumulate()
            evaluator.summarize()
        precision = evaluator.eval['precision'][:, :, :, 0, -1]
        keys = ['mAP', 'AP50', 'AP75', 'APsmall', 'APmedium', 'APlarge',
                'AR1', 'AR10', 'AR100', 'ARsmall', 'ARmedium', 'ARlarge']
        metrics = dict(zip(keys, map(float, evaluator.stats)))
        for index in (8, 9):
            valid = precision[index][precision[index] >= 0]
            metrics[f'AP{round(evaluator.params.iouThrs[index] * 100)}'] = float(valid.mean())
        return metrics

    full = evaluate(sorted(gt.imgs))
    original = read(parent / 'metrics.json')['pooled']
    assert all(abs(value - original[key]) < 1e-10 for key, value in full.items())
    panels = {'test973': {'pooled': full}}
    for name, info in manifest['panels'].items():
        ids = info['image_ids']
        assert len(ids) == 600 and [gt.imgs[i]['sample'] for i in ids] == info['sample_ids']
        panels[name] = {
            'pooled': evaluate(ids),
            'per_class': {c['name']: evaluate(ids, k) for k, c in gt.cats.items()},
        }
    write_new(HERE / 'metrics.json', {
        'manifest_sha256': sha(manifest_path),
        'predictions_sha256': proof['predictions_sha256'],
        'raw_sha256': proof['raw_sha256'],
        'panels': panels,
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['freeze', 'score'])
    {'freeze': freeze, 'score': score}[parser.parse_args().stage]()
