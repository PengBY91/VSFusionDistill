"""Freeze and stage the development-only UXO recording holdout."""

from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path

from prepare_scene_baselines import CLASSES, dump, sha
from recording_repartition_runtime import read


RECORDING = '2023-09-21_110049'
COUNTS = {'train': 2601, 'val': 885}
RECORDING_COUNTS = {'train': 31, 'val': 11}
HOLDOUT_COUNT = 54
METHODS = ('c-flip', 'c-obj-flip', 'a-flip')


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def fingerprint(coco, hashes):
    annotations = {a['image_id']: a for a in coco['annotations']}
    assert len(coco['images']) == len(coco['annotations']) == len(annotations)
    assert [row['name'] for row in coco['categories']] == CLASSES
    return digest([(im['sample'], im['recording'], im['id'], im['width'], im['height'],
                    annotations[im['id']]['category_id'], annotations[im['id']]['bbox'], hashes[im['sample']])
                   for im in coco['images']])


def freeze(source, protocol):
    parent = read(source / 'freeze.json')
    projection = {}
    groups = {}
    paths = {'pairs.jsonl', 'recordings.json'}
    paths.update(name for role in COUNTS for name in (f'{role}.txt', f'camera_{role}_coco.json', f'sonar_{role}_coco.json'))
    for name in paths:
        assert sha(source / name) == parent['manifest_sha256'][name], name
    with (source / 'pairs.jsonl').open(encoding='utf-8') as stream:
        pairs = [pair for pair in map(json.loads, stream) if pair['role'] in COUNTS]
    for role in COUNTS:
        selected = [pair for pair in pairs if pair['role'] == role]
        assert [p['sample'] for p in selected] == (source / f'{role}.txt').read_text(encoding='utf-8').splitlines()
        groups[role] = selected
    held = [p for p in groups['train'] if p['recording'] == RECORDING]
    groups['train'] = [p for p in groups['train'] if p['recording'] != RECORDING]
    groups['holdout'] = held
    assert {k: len(rows) for k, rows in groups.items()} == {**COUNTS, 'holdout': HOLDOUT_COUNT}
    assert {p['category_id'] for p in held} == {2}
    assert all(len({p['recording'] for p in groups[k]}) == n for k, n in RECORDING_COUNTS.items())
    assert not {p['recording'] for p in groups['train']}.intersection(p['recording'] for p in groups['val'])
    assert len({p['sample'] for p in pairs}) == len(pairs)
    records = read(source / 'recordings.json')
    assert not records[RECORDING]['original_research_held_out']
    assert records[RECORDING]['source_group'] == records['2023-09-21_105856']['source_group'] == '20230921-0012'
    for modality in ('camera', 'sonar'):
        projection[modality] = {}
        for kind in ('file_sha256', 'pixel_sha256'):
            signatures = {k: {p[modality][kind] for p in rows} for k, rows in groups.items()}
            assert not signatures['holdout'].intersection(signatures['train'] | signatures['val']), (modality, kind)
        for role in COUNTS:
            coco = read(source / f'{modality}_{role}_coco.json')
            original = [p for p in pairs if p['role'] == role]
            for image, pair in zip(coco['images'], original, strict=True):
                assert (image['sample'], image['recording'], image['id'], image['file_name']) == (
                    pair['sample'], pair['recording'], pair['image_id'], pair[modality]['file_name'])
            projection[modality][role] = fingerprint(coco, {p['sample']: p[modality]['file_sha256'] for p in original})
    return dict(recording=RECORDING, registered_source_group=records[RECORDING]['source_group'],
                development_keep_recording='2023-09-21_105856', counts={**COUNTS, 'holdout': HOLDOUT_COUNT},
                recordings={**RECORDING_COUNTS, 'holdout': 1}, frozen_test_used=False,
                class_counts={k: dict(Counter(CLASSES[p['category_id'] - 1] for p in rows)) for k, rows in groups.items()},
                membership={k: [p['sample'] for p in rows] for k, rows in groups.items()},
                heldout_sonar_coco_ids=[p['image_id'] for p in held], parent_projection_sha256=projection,
                parent_input_sha256={name: parent['manifest_sha256'][name] for name in sorted(paths)},
                parent_freeze_sha256=sha(source / 'freeze.json'), protocol_sha256=sha(protocol))


def stage(root, parents):
    frozen = read(root / 'freeze.json')
    assert frozen['recording'] == RECORDING and frozen['counts'] == {**COUNTS, 'holdout': HOLDOUT_COUNT}
    assert not frozen['frozen_test_used'] and sha(root / 'protocol.md') == frozen['protocol_sha256']
    output = {'camera': root / 'camera-teacher/data', 'sonar': root / 'sonar-data', 'holdout': root / 'holdout-data'}
    ledgers = {key: {} for key in output}
    for kind, path in output.items():
        (path / ('camera' if kind == 'camera' else 'sonar')).mkdir(parents=True)
    for modality, parent in parents.items():
        prior = read(parent / 'dataset-freeze.json')
        assert prior['source_freeze_sha256'] == frozen['parent_freeze_sha256']
        assert prior['dataset_sha256'] == sha(parent / 'files-sha256.json')
        ledger = read(parent / 'files-sha256.json')
        for role in COUNTS:
            prefix = f'{modality}-{role}'
            paths = [parent / f'{prefix}-{kind}.json' for kind in ('dataset', 'coco')]
            assert all(sha(p) == ledger[p.name] for p in paths)
            rows, coco = map(read, paths)
            photos = {}
            for row, im in zip(rows, coco['images'], strict=True):
                assert (row['recording'], row['role'], row['sample_id'], row[f'coco_{modality}_image_id']) == (
                    im['recording'], role, im['sample'], im['id'])
                name = row[f'fp_{modality}']
                assert name == im['file_name'] and Path(name).parent == Path(modality) and Path(name).stem == im['sample']
                photos[row['sample_id']] = ledger[name]
                assert ledger[name] == row['source_image_sha256'] == sha(parent / name)
            assert fingerprint(coco, photos) == frozen['parent_projection_sha256'][modality][role]
            variants = [(modality, role)]
            if modality == 'sonar' and role == 'train':
                variants.append(('holdout', 'holdout'))
            for target, new_role in variants:
                members = frozen['membership'][new_role]
                examples = set(members)
                filtered = [dict(row, role=new_role) for row in rows if row['sample_id'] in examples]
                images = [im for im in coco['images'] if im['sample'] in examples]
                assert [row['sample_id'] for row in filtered] == members == [im['sample'] for im in images]
                ids = {im['id'] for im in images}
                annotations = [a for a in coco['annotations'] if a['image_id'] in ids]
                sample_annotations = {a['image_id']: a for a in annotations}
                assert len(rows) == prior['counts'][role] and len(members) == len(ids) == len(sample_annotations)
                for row in filtered:
                    a = sample_annotations[row[f'coco_{modality}_image_id']]
                    assert row[f'labels_{modality}'] == [a['category_id'] - 1]
                    assert row[f'boxes_{modality}'] == [a['bbox']]
                    name = row[f'fp_{modality}']
                    os.link(parent / name, output[target] / name)
                    ledgers[target][name] = ledger[name]
                trimmed = dict(coco, images=images, annotations=annotations)
                for form, value in (('dataset', filtered), ('coco', trimmed)):
                    path = output[target] / f'{modality}-{new_role}-{form}.json'
                    dump(path, value)
                    ledgers[target][path.name] = sha(path)
    for kind, path in output.items():
        roles = ['holdout'] if kind == 'holdout' else list(COUNTS)
        ledger_path = path / 'files-sha256.json'
        dump(ledger_path, ledgers[kind])
        proof = {field: {r: frozen[field][r] for r in roles} for field in ('counts', 'membership', 'recordings')}
        proof.update(source_freeze_sha256=sha(root / 'freeze.json'), dataset_sha256=sha(ledger_path),
                     only_sonar_trainval=kind == 'sonar', test_content_read=False,
                     modalities=['camera' if kind == 'camera' else 'sonar'])
        dump(path / 'dataset-freeze.json', proof)
    return {k: read(p / 'dataset-freeze.json')['dataset_sha256'] for k, p in output.items()}
