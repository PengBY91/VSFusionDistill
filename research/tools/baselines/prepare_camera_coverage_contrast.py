"""Build the coverage-vs-frames control: data packages for arms A/B and dev D622.

Rules are frozen in experiment/plans/camera-coverage-vs-frames.md.
Never reads model predictions.
"""
from __future__ import annotations

import json
import hashlib
import shutil
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'runs/recording-repartition-5890/data'
OUT = ROOT / 'runs/recording-paper-scale/camera-coverage-controlled'
MATCHED = ROOT / 'DataSet/reviews/camera-first-paired-matched'

DEV_RECORDINGS = [
    '2023-09-20_172513', '2023-09-20_172851', '2023-09-21_101622',
    '2023-09-21_121124', '2023-09-21_121327',
    '2023-09-21_155609', '2023-09-21_160146',
]
# Val recordings used by the existing 1,800-pair groups; B trains on none of them.
VALIDATION_RECORDINGS = {
    '2023-09-20_175506', '2023-09-20_181139',
    '2023-09-21_104749', '2023-09-21_105230',
    '2023-09-21_121539', '2023-09-21_121124', '2023-09-21_123500',
}
CLASSES = ['100lbs_aircraft_bomb', 'mortar_shell', 'incindiary_grenade']


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with open(tmp, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write('\n')
    tmp.replace(path)


def renumber(rows, coco):
    """Renumber a subset of dataset rows + coco into a standalone 1-based package."""
    rows = sorted(rows, key=lambda r: r['sample_id'])
    old_ids = [r['coco_camera_image_id'] for r in rows]
    mapping = {old: new for new, old in enumerate(old_ids, start=1)}
    images = {i['id']: i for i in coco['images']}
    anns = {a['image_id']: a for a in coco['annotations']}
    new_images, new_anns, new_rows = [], [], []
    for row in rows:
        old = row['coco_camera_image_id']
        image = dict(images[old])
        ann = dict(anns[old])
        image['id'] = mapping[old]
        ann['image_id'] = mapping[old]
        new_images.append(image)
        new_anns.append(ann)
        row = dict(row)
        row['coco_camera_image_id'] = mapping[old]
        new_rows.append(row)
    return new_rows, dict(images=new_images, annotations=new_anns, categories=coco['categories'])


def allocate(by_recording, total=600):
    """Proportional allocation with largest remainder; at least one per recording."""
    pairs = {r: len(v) for r, v in by_recording.items()}
    pool = sum(pairs.values())
    quota = {r: total * n / pool for r, n in pairs.items()}
    base = {r: max(1, min(pairs[r], int(quota[r]))) for r in quota}
    while sum(base.values()) < total:
        candidates = [r for r in pairs if base[r] < pairs[r]]
        r = max(candidates, key=lambda k: (quota[k] - base[k], k))
        base[r] += 1
    while sum(base.values()) > total:
        candidates = [r for r in pairs if base[r] > 1]
        r = min(candidates, key=lambda k: (quota[k] - base[k], k))
        base[r] -= 1
    return base


def evenly(rows_sorted, n):
    N = len(rows_sorted)
    picked, used = [], set()
    for k in range(n):
        idx = min(N - 1, int(k * N / n + 0.5))
        while idx in used:
            idx = (idx + 1) % N
        used.add(idx)
        picked.append(rows_sorted[idx])
    return picked


def main():
    freeze = read(SRC / 'dataset-freeze.json')
    assert sha(SRC / 'files-sha256.json') == freeze['dataset_sha256']
    ledger = read(SRC / 'files-sha256.json')
    train_rows = read(SRC / 'camera-train-dataset.json')
    train_coco = read(SRC / 'camera-train-coco.json')
    val_rows = read(SRC / 'camera-val-dataset.json')
    val_coco = read(SRC / 'camera-val-coco.json')
    assert len(train_rows) == 3872 and len(val_rows) == 1045
    cat_name = {c['id']: c['name'] for c in train_coco['categories']}
    assert [cat_name[i] for i in sorted(cat_name)] == CLASSES

    # ---- dev D622 ----
    dev_rows = [r for r in val_rows if r['recording'] in DEV_RECORDINGS]
    dev_rows, dev_coco = renumber(dev_rows, val_coco)
    assert len(dev_rows) == 622
    dev_dir = OUT / 'dev-d622'
    dev_dir.mkdir(parents=True, exist_ok=True)
    dump(dev_dir / 'camera-dev-dataset.json', dev_rows)
    dump(dev_dir / 'camera-dev-coco.json', dev_coco)

    # ---- arm A: reuse the frozen matched manifest byte-for-byte ----
    a_dir = OUT / 'a-matched/data'
    a_dir.mkdir(parents=True, exist_ok=True)
    for name in ('manifest.json', 'camera-train-coco.json', 'camera-train-dataset.json',
                 'camera-val-coco.json', 'camera-val-dataset.json'):
        shutil.copyfile(MATCHED / name, a_dir / name)
    assert sha(a_dir / 'manifest.json') == 'beb8ba3deea947478084a8442727cbdb5a5d8369448a28503dd609bcdf7f0d9b'

    # ---- arm B: 27 recordings, 600 pairs per class ----
    train_recs = sorted({r['recording'] for r in train_rows})
    assert len(train_recs) == 34
    pool_recs = [r for r in train_recs if r not in VALIDATION_RECORDINGS]
    assert len(pool_recs) == 28
    pool = [r for r in train_rows if r['recording'] in pool_recs]
    by_class = defaultdict(lambda: defaultdict(list))
    for row in pool:
        cls = row['labels_camera'][0]
        by_class[cls][row['recording']].append(row)
    picked = []
    alloc = {}
    for cls in range(3):
        recs = by_class[cls]
        assert sum(len(v) for v in recs.values()) >= 600
        quota = allocate(recs, 600)
        alloc[CLASSES[cls]] = quota
        for rec, n in quota.items():
            rows = sorted(recs[rec], key=lambda r: r['sample_id'])
            picked.extend(evenly(rows, n))
    assert len(picked) == 1800
    assert Counter(r['labels_camera'][0] for r in picked) == {0: 600, 1: 600, 2: 600}
    for row in picked:
        row['role'] = 'train'
        row['fp_sonar'] = None
        row['boxes_sonar'] = []
        row['labels_sonar'] = []
    train_b, coco_b = renumber(picked, train_coco)
    b_dir = OUT / 'b-coverage/data'
    b_dir.mkdir(parents=True, exist_ok=True)
    dump(b_dir / 'camera-train-dataset.json', train_b)
    dump(b_dir / 'camera-train-coco.json', coco_b)
    for name in ('camera-val-coco.json', 'camera-val-dataset.json'):
        shutil.copyfile(MATCHED / name, b_dir / name)
    manifest_b = {
        'protocol': 'recording_coverage_expansion',
        'source_freeze_sha256': freeze['source_freeze_sha256'],
        'test_content_read': False,
        'counts': {'train': 1800, 'val': 600},
        'files': {name: sha(b_dir / name) for name in
                  ('camera-train-coco.json', 'camera-train-dataset.json',
                   'camera-val-coco.json', 'camera-val-dataset.json')},
        'membership': {
            'train': [r['sample_id'] for r in train_b],
            'val': [r['sample_id'] for r in read(b_dir / 'camera-val-dataset.json')],
        },
        'recording_allocation': {
            'train_recordings': pool_recs,
            'per_class_pairs_per_recording': alloc,
            'excluded_validation_recordings': sorted(VALIDATION_RECORDINGS),
        },
    }
    dump(b_dir / 'manifest.json', manifest_b)

    # ---- conditional arm C: same 20 recordings as A, all available frames ----
    a_manifest = read(MATCHED / 'manifest.json')
    a_train_recs = {x['recording'] for c in a_manifest['recordings'].values() for x in c['train']}
    a_val_recs = {x['recording'] for c in a_manifest['recordings'].values() for x in c['val']}
    assert len(a_train_recs) == 20 and a_train_recs.isdisjoint(a_val_recs)
    off = max(i['id'] for i in train_coco['images']) + 1
    tr_rows = [dict(r) for r in train_rows if r['recording'] in a_train_recs]
    va_rows = []
    for r in val_rows:
        if r['recording'] in a_train_recs:
            r = dict(r)
            r['coco_camera_image_id'] += off
            va_rows.append(r)
    pool_c = tr_rows + va_rows
    for row in pool_c:
        row['role'] = 'train'
        row['fp_sonar'] = None
        row['boxes_sonar'] = []
        row['labels_sonar'] = []
    assert len(pool_c) == len({r['sample_id'] for r in pool_c})
    merged = {
        'images': train_coco['images'] + [dict(i, id=i['id'] + off) for i in val_coco['images']],
        'annotations': train_coco['annotations'] + [dict(a, image_id=a['image_id'] + off) for a in val_coco['annotations']],
        'categories': train_coco['categories'],
    }
    train_c, coco_c = renumber(pool_c, merged)
    assert len(coco_c['annotations']) == len(coco_c['images']) == len(train_c)
    c_dir = OUT / 'c-frames/data'
    c_dir.mkdir(parents=True, exist_ok=True)
    dump(c_dir / 'camera-train-dataset.json', train_c)
    dump(c_dir / 'camera-train-coco.json', coco_c)
    for name in ('camera-val-coco.json', 'camera-val-dataset.json'):
        shutil.copyfile(MATCHED / name, c_dir / name)
    manifest_c = {
        'protocol': 'recording_frame_expansion',
        'source_freeze_sha256': freeze['source_freeze_sha256'],
        'test_content_read': False,
        'counts': {'train': len(train_c), 'val': 600},
        'files': {name: sha(c_dir / name) for name in
                  ('camera-train-coco.json', 'camera-train-dataset.json',
                   'camera-val-coco.json', 'camera-val-dataset.json')},
        'membership': {'train': [r['sample_id'] for r in train_c],
                       'val': [r['sample_id'] for r in read(c_dir / 'camera-val-dataset.json')]},
    }
    dump(c_dir / 'manifest.json', manifest_c)

    # ---- conditional arm D: 28 recordings, all available frames ----
    pool_d = [dict(r) for r in train_rows if r['recording'] in pool_recs]
    for row in pool_d:
        row['role'] = 'train'
        row['fp_sonar'] = None
        row['boxes_sonar'] = []
        row['labels_sonar'] = []
    train_d, coco_d = renumber(pool_d, train_coco)
    d_dir = OUT / 'd-coverage-frames/data'
    d_dir.mkdir(parents=True, exist_ok=True)
    dump(d_dir / 'camera-train-dataset.json', train_d)
    dump(d_dir / 'camera-train-coco.json', coco_d)
    for name in ('camera-val-coco.json', 'camera-val-dataset.json'):
        shutil.copyfile(MATCHED / name, d_dir / name)
    manifest_d = {
        'protocol': 'recording_frame_expansion',
        'source_freeze_sha256': freeze['source_freeze_sha256'],
        'test_content_read': False,
        'counts': {'train': len(train_d), 'val': 600},
        'files': {name: sha(d_dir / name) for name in
                  ('camera-train-coco.json', 'camera-train-dataset.json',
                   'camera-val-coco.json', 'camera-val-dataset.json')},
        'membership': {'train': [r['sample_id'] for r in train_d],
                       'val': [r['sample_id'] for r in read(d_dir / 'camera-val-dataset.json')]},
    }
    dump(d_dir / 'manifest.json', manifest_d)

    summary = {
        'dev_d622': {
            'images': len(dev_rows),
            'recordings': {r: sum(1 for x in dev_rows if x['recording'] == r)
                           for r in sorted({x['recording'] for x in dev_rows})},
            'sha256': {'camera-dev-dataset.json': sha(dev_dir / 'camera-dev-dataset.json'),
                       'camera-dev-coco.json': sha(dev_dir / 'camera-dev-coco.json')},
        },
        'arm_a': {'manifest_sha256': sha(a_dir / 'manifest.json'), 'pairs': 1800, 'recordings': 20},
        'arm_b': {
            'manifest_sha256': sha(b_dir / 'manifest.json'),
            'pairs': 1800,
            'train_recordings': len(pool_recs),
            'recording_allocation': alloc,
        },
        'arm_c': {'manifest_sha256': sha(c_dir / 'manifest.json'), 'pairs': len(train_c),
                  'recordings': len(a_train_recs)},
        'arm_d': {'manifest_sha256': sha(d_dir / 'manifest.json'), 'pairs': len(train_d),
                  'recordings': len(pool_recs)},
        'sampling_rule': 'class-balanced 600/class; proportional to available pairs; largest remainder; '
                         'frames chosen by evenly spaced indices over sample_id-sorted rows; no score input',
    }
    dump(OUT / 'build-summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
