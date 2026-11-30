"""Freeze dense sampling against the existing coverage group's exact quotas."""
from collections import Counter, defaultdict
import shutil
from statistics import median

from prepare_camera_coverage_contrast import OUT, dump, read, renumber, sha


def verified_input(data):
    manifest = read(data / 'manifest.json')
    assert all(sha(data / name) == digest for name, digest in manifest['files'].items())
    return manifest, read(data / 'camera-train-dataset.json')


def frame(row):
    return int(row['sample_id'].rsplit('_', 1)[-1])


def by_recording(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['recording']].append(row)
    return grouped


def dense_rows(sparse, candidates):
    origin, last = min(map(frame, candidates)), max(map(frame, candidates))

    def segment(row):
        return (frame(row) - origin) * 5 // (last - origin + 1)

    quota = Counter(map(segment, sparse))
    per_segment = defaultdict(list)
    for row in sorted(candidates, key=frame):
        per_segment[segment(row)].append(row)
    picked = []
    for slot, count in sorted(quota.items()):
        choices = per_segment[slot]
        midpoint = (frame(choices[0]) + frame(choices[-1])) / 2
        start = min(range(len(choices) - count + 1), key=lambda i: (
            frame(choices[i + count - 1]) - frame(choices[i]),
            abs((frame(choices[i + count - 1]) + frame(choices[i])) / 2 - midpoint), i))
        picked.extend(choices[start:start + count])
    assert Counter(map(segment, picked)) == quota
    return picked, dict(sorted(quota.items()))


def gap_stats(rows):
    groups = by_recording(rows)
    ordered = [sorted(map(frame, rec)) for rec in groups.values()]
    gaps = [b - a for frames in ordered for a, b in zip(frames, frames[1:])]
    return {'median': median(gaps), 'under_3_fraction': sum(g < 3 for g in gaps) / len(gaps)} if gaps else None


def freeze_arm(arm, sparse_manifest, sparse, selected, sampling):
    sparse_dir = OUT / 'b-coverage/data'
    pool_dir = OUT / 'd-coverage-frames/data'
    assert Counter(row['labels_camera'][0] for row in selected) == {0: 600, 1: 600, 2: 600}
    assert len({row['sample_id'] for row in selected}) == len({row['source_image_sha256'] for row in selected}) == 1800
    dev_dir = OUT / 'dev-d622'
    for name, holdout in [('D622', read(dev_dir / 'camera-dev-dataset.json')),
                          ('Val600', read(sparse_dir / 'camera-val-dataset.json'))]:
        for field in ('recording', 'sample_id', 'source_image_sha256'):
            assert not {row[field] for row in [*sparse, *selected]} & {row[field] for row in holdout}, (name, field)

    # The sparse and pool packages have different COCO IDs for the same sample.
    pool_rows = {r['sample_id']: r for r in read(pool_dir / 'camera-train-dataset.json')}
    source_rows = [pool_rows[row['sample_id']] for row in selected]
    for old, source in zip(selected, source_rows, strict=True):
        for field in ('recording', 'labels_camera', 'boxes_camera', 'source_image_sha256'):
            assert old[field] == source[field], (old['sample_id'], field)
    rows, coco = renumber(source_rows, read(pool_dir / 'camera-train-coco.json'))
    annotation = {ann['image_id']: ann for ann in coco['annotations']}
    for row in rows:
        ann = annotation[row['coco_camera_image_id']]
        assert [ann['category_id'] - 1] == row['labels_camera'] and [ann['bbox']] == row['boxes_camera']
    data = arm / 'data'
    data.mkdir(parents=True, exist_ok=False)
    dump(data / 'camera-train-coco.json', coco)
    dump(data / 'camera-train-dataset.json', rows)
    for name in ('camera-val-coco.json', 'camera-val-dataset.json'):
        shutil.copyfile(sparse_dir / name, data / name)
    allocation = defaultdict(Counter)
    for row in rows:
        allocation[str(row['labels_camera'][0])][row['recording']] += 1
    if sampling == 'dense_windows_matched_to_sparse_recording_time_quotas':
        allocation = sparse_manifest['recording_allocation']
    manifest = dict(sparse_manifest, files={name: sha(data / name) for name in sparse_manifest['files']},
                    membership=dict(sparse_manifest['membership'], train=[row['sample_id'] for row in rows]),
                    recording_allocation=allocation, sampling=sampling)
    dump(data / 'manifest.json', manifest)
    return {
        'sparse_manifest_sha256': sha(sparse_dir / 'manifest.json'),
        'pool_manifest_sha256': sha(pool_dir / 'manifest.json'),
        'candidate_manifest_sha256': sha(data / 'manifest.json'),
        'train_images_shared': len({r['sample_id'] for r in sparse} & {r['sample_id'] for r in selected}),
        'dev_sha256': {name: sha(dev_dir / name) for name in ('camera-dev-coco.json', 'camera-dev-dataset.json')},
    }


def main():
    sparse_dir = OUT / 'b-coverage/data'
    pool_dir = OUT / 'd-coverage-frames/data'
    sparse_manifest, sparse = verified_input(sparse_dir)
    pool_manifest, pool = verified_input(pool_dir)
    assert sparse_manifest['source_freeze_sha256'] == pool_manifest['source_freeze_sha256']
    assert len(sparse) == 1800 and len(pool) == 3085
    indexed_pool = {row['sample_id']: row for row in pool}
    for row in sparse:
        same = indexed_pool[row['sample_id']]
        for field in ('recording', 'labels_camera', 'boxes_camera', 'source_image_sha256'):
            assert row[field] == same[field]
    groups, candidates = by_recording(sparse), by_recording(pool)
    assert groups.keys() == candidates.keys() and len(groups) == 28
    per_recording, dense = {}, []
    for recording, rows in sorted(groups.items()):
        chosen, quotas = dense_rows(rows, candidates[recording])
        assert Counter(tuple(row['labels_camera']) for row in rows) == Counter(tuple(row['labels_camera']) for row in chosen)
        per_recording[recording] = {'quota_by_window': quotas, 'sparse': gap_stats(rows), 'dense': gap_stats(chosen)}
        dense.extend(chosen)
    stats = {
        name: {arm: gap_stats([row for row in rows if row['labels_camera'] == [cid]])
               for arm, rows in [('sparse', sparse), ('dense', dense)]}
        for cid, name in enumerate(('bomb', 'mortar', 'grenade'))
    }
    assert stats['grenade']['dense']['median'] < stats['grenade']['sparse']['median']
    arm = OUT / 'frame-spacing' / 'dense'
    freeze = freeze_arm(arm, sparse_manifest, sparse, dense, 'dense_windows_matched_to_sparse_recording_time_quotas')
    dump(arm.parent / 'sampling.json', {
        'sparse_manifest_sha256': freeze['sparse_manifest_sha256'],
        'pool_manifest_sha256': freeze['pool_manifest_sha256'],
        'dense_manifest_sha256': freeze['candidate_manifest_sha256'],
        'train_images_shared': freeze['train_images_shared'],
        'dev_sha256': freeze['dev_sha256'],
        'by_class': stats,
        'by_recording': per_recording,
    })
    print(stats)


if __name__ == '__main__':
    main()
