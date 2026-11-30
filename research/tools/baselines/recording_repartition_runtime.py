"""Prepare the frozen 3,872/1,045/973 paired split; no model selection here."""
import json
from pathlib import Path
import shutil

from prepare_scene_baselines import CLASSES, dump, sha

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'DataSet/paired_scene_coverage_compact/recording-repartition'
COUNTS = {'train': 3872, 'val': 1045, 'test': 973}
M_SHA = 'eaab1cad97fa5f3b404db01e75e7cd7931b6d81a21b4c0fbee7be4eefea11488'
ARCHIVE_SHA = 'a98bc17267ee479245acaa310349979146ce711816e67429f11ffd6f1c1fbcf6'


def read(path):
    return json.loads(Path(path).read_bytes())


TEST_ONLY_RELEASES = {
    'camera_test_coco.json', 'sonar_test_coco.json', 'test.txt', 'verification.json'
}


def verify_freeze(require_test=None):
    """Verify the frozen release; a training-only copy omits Test artifacts.

    The local authoritative source has every release file and verifies all of
    them.  A remote training copy deliberately lacks Test COCO/labels until
    A/B are complete.  Pass require_test=False for that copy, or True when
    preparing Test.  None verifies all files only when the complete set exists.
    """
    frozen = read(SOURCE / 'freeze.json')
    assert frozen['sizes'] == COUNTS and frozen['recording_count'] == 58
    present = all((SOURCE / name).is_file() for name in TEST_ONLY_RELEASES
                  if name in frozen['release_sha256'])
    if require_test is None:
        require_test = present
    if require_test:
        missing = [name for name in TEST_ONLY_RELEASES
                   if name in frozen['release_sha256'] and not (SOURCE / name).is_file()]
        assert not missing, f'Missing frozen Test artifacts: {missing}'
    for name, expected in frozen['release_sha256'].items():
        if name in TEST_ONLY_RELEASES and not require_test:
            continue
        assert sha(SOURCE / name) == expected, name
    return frozen


def prepare(output, include_test=False):
    """Materialize Train/Val; Test is a separate, explicitly post-training action."""
    from PIL import Image
    frozen = verify_freeze()
    output = output.resolve()
    if include_test:
        return prepare_test(output)
    if output.exists():
        assert not any((output / name).exists() for name in ('dataset-freeze.json', 'files-sha256.json', 'trainval-members.json')), 'Refuse to resume an apparently complete dataset'
    output.mkdir(parents=True, exist_ok=True)
    hashes, members, seen, aligned = {}, {}, {}, {}
    for side in ('camera', 'sonar'):
        for role, expected in COUNTS.items():
            if role == 'test' and not include_test:
                continue
            source = read(SOURCE / f'{side}_{role}_coco.json')
            coco = json.loads(json.dumps(source))
            assert [(c['id'], c['name']) for c in coco['categories']] == list(enumerate(CLASSES, 1))
            assert len(coco['images']) == len(coco['annotations']) == expected
            annotations = {a['image_id']: a for a in coco['annotations']}
            assert set(annotations) == {i['id'] for i in coco['images']}
            rows, identity = [], {}
            for image in coco['images']:
                sample = image['sample']
                assert Path(sample).name == sample and sample not in identity
                original = (ROOT / image['file_name']).resolve()
                assert original.is_relative_to((ROOT / 'DataSet').resolve()) and original.is_file()
                relative = f'{side}/{sample}{original.suffix.lower()}'
                target = output / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                digest = sha(original)
                if target.exists():
                    assert target.is_file(), f'Unexpected directory at {target}'
                    assert sha(target) == digest, f'Existing partial file differs: {target}'
                else:
                    shutil.copyfile(original, target)
                assert sha(target) == digest
                key = (side, digest)
                assert key not in seen or seen[key] == role, 'Cross-role exact image duplicate'
                seen[key] = role
                with Image.open(target) as im:
                    im.load()
                    assert im.size == (image['width'], image['height'])
                    if side == 'camera':
                        assert im.size == (640, 360)
                annotation = annotations[image['id']]
                x, y, w, h = annotation['bbox']
                assert 0 <= x < x + w <= image['width'] and 0 <= y < y + h <= image['height']
                assert annotation['category_id'] in (1, 2, 3)
                image['file_name'] = relative
                identity[sample] = (image['recording'], annotation['category_id'])
                row = dict(sample_id=sample, recording=image['recording'], role=role,
                           scene_id=image.get('scene_id') or image['scene'],
                           width=image['width'], height=image['height'],
                           fp_camera=None, fp_sonar=None, boxes_camera=[], labels_camera=[],
                           boxes_sonar=[], labels_sonar=[], deg_level='d0', deg_seed=0,
                           source_image_sha256=digest)
                row.update({f'fp_{side}': relative, f'coco_{side}_image_id': image['id'],
                            f'boxes_{side}': [annotation['bbox']],
                            f'labels_{side}': [annotation['category_id'] - 1]})
                rows.append(row)
                hashes[relative] = digest
            if role not in aligned:
                aligned[role] = identity
            else:
                assert aligned[role] == identity, f'{role} paired identity mismatch'
            for suffix, payload in (('coco', coco), ('dataset', rows)):
                name = f'{side}-{role}-{suffix}.json'
                dump(output / name, payload)
                hashes[name] = sha(output / name)
            members[role] = sorted((dict(sample=s, recording=v[0], category=CLASSES[v[1]-1], role=role)
                                    for s, v in identity.items()), key=lambda r: r['sample'])
    for field in ('sample', 'recording'):
        train = {r[field] for r in members['train']}
        for role in ('val', 'test'):
            if role in members:
                assert train.isdisjoint(r[field] for r in members[role]), field
    for side in ('camera', 'sonar'):
        assert not {s for (modality, s), role in seen.items() if modality == side and role == 'train'} & \
                   {s for (modality, s), role in seen.items() if modality == side and role == 'val'}
    dump(output / 'trainval-members.json', members)
    hashes['trainval-members.json'] = sha(output / 'trainval-members.json')
    dump(output / 'files-sha256.json', hashes)
    dump(output / 'dataset-freeze.json', dict(
        counts={r: n for r, n in COUNTS.items() if r in members}, classes=CLASSES,
        source_freeze_sha256=sha(SOURCE / 'freeze.json'),
        source_sha256={name: sha(SOURCE / name) for name in frozen['release_sha256']},
        dataset_sha256=sha(output / 'files-sha256.json'),
        all_images_decoded=True, all_copies_hash_match=True, bbox_bounds_valid=True,
        test_content_read=include_test, same_scene_development_comparison=True))
    print(json.dumps(dict(prepared=str(output), counts=COUNTS, test_included=include_test,
                          files=len(hashes)), ensure_ascii=False))


IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.bmp'}


def prepare_test(output):
    """Append Test only after both student runs completed; leave Train/Val byte-identical."""
    from PIL import Image
    frozen = verify_freeze(require_test=True)
    output = Path(output).resolve()
    verify_trainval(output)
    for group in ('a', 'b'):
        status = read(output.parent / f'student-{group}/train/status.json')
        assert status['status'] == 'completed', f'Test is gated on completed {group.upper()}'
        assert status['test_content_read'] is False
        assert status['raw_sha256'] and status['val_pooled'], f'{group.upper()} lacks frozen raw/Val evidence'
    names = [f'{side}-test-{kind}.json' for side in ('camera', 'sonar') for kind in ('coco', 'dataset')]
    assert not any((output / name).exists() for name in names), 'Test already materialized'
    members = read(output / 'trainval-members.json')
    assert set(members) == {'train', 'val'}
    role_by_sample = {row['sample']: role for role, rows in members.items() for row in rows}
    seen = {}
    trainval_hashes = read(output / 'files-sha256.json')
    for relative, digest in trainval_hashes.items():
        parts = Path(relative).parts
        if len(parts) != 2 or parts[0] not in ('camera', 'sonar') or Path(relative).suffix.lower() not in IMAGE_SUFFIXES:
            continue
        role = role_by_sample.get(Path(relative).stem)
        assert role in ('train', 'val'), relative
        key = (parts[0], digest)
        assert key not in seen or seen[key] == role, 'Train/Val exact image duplicate'
        seen[key] = role

    hashes, test_identity = {}, {}
    for side in ('camera', 'sonar'):
        source = read(SOURCE / f'{side}_test_coco.json')
        coco = json.loads(json.dumps(source))
        expected = COUNTS['test']
        assert [(c['id'], c['name']) for c in coco['categories']] == list(enumerate(CLASSES, 1))
        assert len(coco['images']) == len(coco['annotations']) == expected
        annotations = {a['image_id']: a for a in coco['annotations']}
        assert set(annotations) == {i['id'] for i in coco['images']}
        rows, identity = [], {}
        for image in coco['images']:
            sample = image['sample']
            assert Path(sample).name == sample and sample not in identity
            original = (ROOT / image['file_name']).resolve()
            assert original.is_relative_to((ROOT / 'DataSet').resolve()) and original.is_file()
            relative = f'{side}/{sample}{original.suffix.lower()}'
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = sha(original)
            if target.exists():
                assert target.is_file() and sha(target) == digest, f'Existing partial file differs: {target}'
            else:
                shutil.copyfile(original, target)
            assert sha(target) == digest
            key = (side, digest)
            assert key not in seen, 'Test image is duplicated in Train/Val or the other modality'
            seen[key] = 'test'
            with Image.open(target) as im:
                im.load()
                assert im.size == (image['width'], image['height'])
                if side == 'camera':
                    assert im.size == (640, 360)
            annotation = annotations[image['id']]
            x, y, w, h = annotation['bbox']
            assert 0 <= x < x + w <= image['width'] and 0 <= y < y + h <= image['height']
            assert annotation['category_id'] in (1, 2, 3)
            image['file_name'] = relative
            identity[sample] = (image['recording'], annotation['category_id'])
            row = dict(sample_id=sample, recording=image['recording'], role='test',
                       scene_id=image.get('scene_id') or image['scene'],
                       width=image['width'], height=image['height'],
                       fp_camera=None, fp_sonar=None, boxes_camera=[], labels_camera=[],
                       boxes_sonar=[], labels_sonar=[], deg_level='d0', deg_seed=0,
                       source_image_sha256=digest)
            row.update({f'fp_{side}': relative, f'coco_{side}_image_id': image['id'],
                        f'boxes_{side}': [annotation['bbox']],
                        f'labels_{side}': [annotation['category_id'] - 1]})
            rows.append(row)
            hashes[relative] = digest
        if side == 'camera':
            test_identity = identity
        else:
            assert test_identity == identity, 'test paired identity mismatch'
        for suffix, payload in (('coco', coco), ('dataset', rows)):
            name = f'{side}-test-{suffix}.json'
            dump(output / name, payload)
            hashes[name] = sha(output / name)
        members['test'] = sorted((dict(sample=s, recording=v[0], category=CLASSES[v[1] - 1], role='test')
                                  for s, v in identity.items()), key=lambda r: r['sample'])
    trainval = [row for role in ('train', 'val') for row in members[role]]
    for field in ('sample', 'recording'):
        assert {r[field] for r in trainval}.isdisjoint(r[field] for r in members['test']), field
    dump(output / 'test-members.json', {'test': members['test']})
    dump(output / 'test-files-sha256.json', hashes)
    dump(output / 'test-freeze.json', dict(
        counts={'test': COUNTS['test']}, classes=CLASSES,
        source_freeze_sha256=sha(SOURCE / 'freeze.json'),
        source_sha256={name: sha(SOURCE / name) for name in frozen['release_sha256']},
        dataset_sha256=sha(output / 'test-files-sha256.json'),
        trainval_dataset_sha256=sha(output / 'files-sha256.json'),
        trainval_freeze_sha256=sha(output / 'dataset-freeze.json'),
        all_images_decoded=True, all_copies_hash_match=True, bbox_bounds_valid=True,
        test_content_read=True, same_scene_development_comparison=True))
    print(json.dumps(dict(prepared=str(output), counts={'test': COUNTS['test']},
                          test_included=True, files=len(hashes)), ensure_ascii=False))


def verify_test(data):
    data = Path(data).resolve()
    verify_trainval(data)
    frozen = read(data / 'test-freeze.json')
    assert frozen['counts'] == {'test': COUNTS['test']} and frozen['test_content_read'] is True
    assert frozen['trainval_dataset_sha256'] == sha(data / 'files-sha256.json')
    assert frozen['trainval_freeze_sha256'] == sha(data / 'dataset-freeze.json')
    assert sha(data / 'test-files-sha256.json') == frozen['dataset_sha256']
    for name, digest in read(data / 'test-files-sha256.json').items():
        assert sha(data / name) == digest, name
    members = read(data / 'test-members.json')['test']
    trainval = read(data / 'trainval-members.json')
    for field in ('sample', 'recording'):
        assert {r[field] for role in ('train', 'val') for r in trainval[role]}.isdisjoint(
            r[field] for r in members), field
    identities = []
    for side in ('camera', 'sonar'):
        rows = read(data / f'{side}-test-dataset.json')
        coco = read(data / f'{side}-test-coco.json')
        assert len(rows) == len(coco['images']) == len(coco['annotations']) == COUNTS['test']
        identity = {}
        for row in rows:
            assert row['role'] == 'test' and row[f'fp_{side}']
            other = 'sonar' if side == 'camera' else 'camera'
            assert row[f'fp_{other}'] is None and not row[f'boxes_{other}'] and not row[f'labels_{other}']
            identity[row['sample_id']] = (row['recording'], row[f'labels_{side}'][0] + 1)
        identities.append(identity)
    assert identities[0] == identities[1]
    return frozen


def verify_trainval(data, *, require_test=None):
    data = Path(data).resolve()
    frozen = read(data / 'dataset-freeze.json')
    assert frozen['counts'] == {'train': 3872, 'val': 1045}
    assert not frozen['test_content_read']
    assert sha(data / 'files-sha256.json') == frozen['dataset_sha256']
    ledger = read(data / 'files-sha256.json')
    for name, digest in ledger.items():
        assert sha(data / name) == digest, name
    assert verify_freeze(require_test=require_test)['sizes'] == COUNTS
    for side in ('camera', 'sonar'):
        for role in ('train', 'val'):
            rows = read(data / f'{side}-{role}-dataset.json')
            coco = read(data / f'{side}-{role}-coco.json')
            assert len(rows) == len(coco['images']) == len(coco['annotations']) == COUNTS[role]
            images = {i['id']: i for i in coco['images']}
            annotations = {a['image_id']: a for a in coco['annotations']}
            assert len(annotations) == len(rows)
            for row in rows:
                assert row['role'] == role and row[f'fp_{side}']
                other = 'sonar' if side == 'camera' else 'camera'
                assert row[f'fp_{other}'] is None and not row[f'boxes_{other}'] and not row[f'labels_{other}']
                image = images[row[f'coco_{side}_image_id']]
                a = annotations[image['id']]
                assert image['sample'] == row['sample_id'] and image['file_name'] == row[f'fp_{side}']
                assert row[f'boxes_{side}'] == [a['bbox']]
                assert row[f'labels_{side}'] == [a['category_id'] - 1]
    for left, right in (('camera', 'sonar'), ('sonar', 'camera')):
        a = {r['sample_id']: (r['recording'], r[f'labels_{left}']) for r in read(data / f'{left}-train-dataset.json')}
        b = {r['sample_id']: (r['recording'], r[f'labels_{right}']) for r in read(data / f'{right}-train-dataset.json')}
        assert a == b
    return frozen


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--include-test', action='store_true')
    args = parser.parse_args()
    prepare(args.output, args.include_test)
