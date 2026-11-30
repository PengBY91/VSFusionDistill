"""Freeze a paired 1,800/600 camera-first candidate using only frozen Train."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import csv
import re

from inputs import DATA, FROZEN, ROOT, digest, dump, load_frames, read


def pose(notes):
    values = [re.search(pattern, notes, re.IGNORECASE) for pattern in
              (r'\bz:\s*(-?\d+)', r'\btilt:\s*(-?\d+)', r'\broll:\s*(-?\d+)')]
    return tuple(int(value[1]) for value in values) if all(values) else None


def distance(a, b):
    return abs(a[0]-b[0])/250 + abs(a[1]-b[1])/8 + abs(a[2]-b[2])/90


def samples(rows, count):
    ordered = sorted(rows, key=lambda row: int(row['sample'].rsplit('_', 1)[-1]))
    return [ordered[(2*i+1)*len(ordered)//(2*count)]['sample'] for i in range(count)]


def allocate(capacity, count):
    total = sum(capacity.values())
    if total < count:
        raise ValueError(f'{total} eligible frames available for {count} slots')
    counts = {rec: count*size//total for rec, size in capacity.items()}
    priority = sorted(counts, key=lambda rec: (-(count*capacity[rec] % total), rec))
    for rec in priority[:count-sum(counts.values())]:
        counts[rec] += 1
    return counts


def choose_temporal(pool, native):
    ordered = {rec: sorted(rows, key=lambda row: native[row['sample']]['aris_time_us'])
               for rec, rows in pool.items()}
    def time(row):
        return native[row['sample']]['aris_time_us']

    shares = allocate({rec: len(rows) for rec, rows in ordered.items()
                       if time(rows[-1])-time(rows[0]) >= 12_000_000}, 200)
    train, val, proof = {}, {}, {}
    for rec, rows in ordered.items():
        count = shares.get(rec, 0)
        val[rec] = rows[-count:] if count else []
        if count:
            start = time(val[rec][0])
            first_sd = min(native[row['sample']]['sd_index'] for row in val[rec])
            train[rec] = [row for row in rows[:-count]
                          if start-time(row) >= 2_000_000
                          and first_sd-native[row['sample']]['sd_index'] >= 60]
        else:
            train[rec] = rows
        proof[rec] = dict(capacity=len(train[rec]), val=count)
    counts = allocate({rec: len(rows) for rec, rows in train.items()}, 600)
    for rec, count in counts.items():
        proof[rec]['train'] = count
    return ([sample for rec, count in counts.items() for sample in samples(train[rec], count)],
            [row['sample'] for rows in val.values() for row in rows], proof)


def make_groups(recordings, verification, clips, rows):
    parent = {r: r for r in recordings}

    def root(r):
        while parent[r] != r:
            r = parent[r]
        return r

    def link(a, b):
        parent[root(a)] = root(b)

    for a, b in verification['repeated_or_duplicate_recording_links']:
        if a in parent and b in parent:
            link(a, b)
    shared = {}
    for rec in recordings:
        clip = clips[rec]['gopro_file']
        if clip:
            link(rec, shared.setdefault(('clip', clip), rec))
    for row in rows:
        rec = row['recording']
        for key in ('camera_pixel_sha256', 'sonar_pixel_sha256'):
            link(rec, shared.setdefault((key, row[key]), rec))
    return {r: root(r) for r in parent}


def choose(by_recording, poses, scenes, groups, matched=False):
    qualified = []
    for val in combinations(sorted(by_recording), 2):
        if min(len(by_recording[r]) for r in val) < 100 or groups[val[0]] == groups[val[1]]:
            continue
        train = sorted(r for r in by_recording if groups[r] not in {groups[v] for v in val})
        total = sum(len(by_recording[r]) for r in train)
        support = [[r for r in train if scenes[r] == scenes[v]] for v in val]
        if total < 600 or not all(support):
            continue
        nearest = [min(s, key=lambda r: (distance(poses[v], poses[r]), r)) for v, s in zip(val, support)]
        deviations = [distance(poses[v], poses[r]) for v, r in zip(val, nearest)]
        objective = (sum(d != 0 for d in deviations), sum(deviations), -len(train), -total, val)
        if matched:
            exact = [sum(len(by_recording[r]) for r in s if poses[r] == poses[v])
                     for v, s in zip(val, support)]
            objective = (sum(d != 0 for d in deviations), sum(deviations),
                         -min(exact), -sum(exact), -total, -len(train), val)
        qualified.append((objective, train, val, nearest, deviations, total))
    if not qualified:
        raise ValueError('No feasible two-recording holdout within this class')
    _, train, val, nearest, deviations, total = min(qualified)
    counts = allocate({r: len(by_recording[r]) for r in train}, 600)
    assert all(counts.values())
    return counts, val, nearest, deviations, len(qualified)


def prepare(output, temporal=False, matched=False):
    original_root = ROOT / 'DataSet/sources/camera_temporal_all'
    source_path = original_root / 'manifest-resolved.json'
    native = {i['sample']: i for i in read(source_path)['items']}
    recordings = read(FROZEN / 'recordings.json')
    verification = read(FROZEN / 'verification.json')
    mapping_path = ROOT / 'related_work/uxo/sd-fhd-trace/matches.csv'
    with mapping_path.open(encoding='utf-8', newline='') as stream:
        mapping = {row['aris_file'].split('/')[-1]: row for row in csv.DictReader(stream)}

    roles = ('train', 'val') if matched else ('train',)
    rows = [row for role in roles for row in load_frames(role)]
    poses, excluded = {}, {}
    for rec in sorted({row['recording'] for row in rows}):
        meta = recordings[rec]
        assert meta['role'] in roles
        notes = mapping.get(rec, {}).get('notes', '')
        condition = pose(notes)
        flagged = re.search(r'incorrect gopro offset|not sure about gopro offset|gopro offset based on previous|needs repeat', notes, re.I)
        if meta['original_research_held_out'] or meta['source_inferred'] or not condition or flagged:
            excluded[rec] = ('original holdout or inferred source' if meta['original_research_held_out'] or meta['source_inferred']
                             else 'missing pose or uncertain pairing in published notes')
        else:
            poses[rec] = condition
    eligible = defaultdict(lambda: defaultdict(list))
    label_hashes = {}
    label_exclusions = Counter()
    for row in rows:
        rec, sample = row['recording'], row['sample']
        if rec in excluded:
            continue
        source = native.get(sample, {})
        path = original_root / source.get('label_copy', '')
        if not path.is_file():
            label_exclusions[rec] += 1
            continue
        assert digest(path) == source['original_label_sha256_before']
        label = read(path)
        x, y, right, bottom = [label[axis] for axis in ('x_min', 'y_min', 'x_max', 'y_max')]
        if [x, y, right-x, bottom-y] != row['annotation']['bbox']:
            label_exclusions[rec] += 1
            continue
        cat = row['annotation']['category_id']
        assert label['class'] == row['scene'].split('|')[0]
        label_hashes[sample] = source['original_label_sha256_before']
        eligible[cat][rec].append(row)

    train_recordings = {row['recording'] for row in rows}
    groups = make_groups({r for r in train_recordings if r in mapping}, verification, mapping,
                         [row for row in rows if row['recording'] in mapping])
    membership = {'train': [], 'val': []}
    evidence = {}
    for cat in (1, 2, 3):
        pool = eligible[cat]
        if temporal:
            train_ids, val_ids, evidence[cat] = choose_temporal(pool, native)
            membership['train'].extend(train_ids)
            membership['val'].extend(val_ids)
            continue
        try:
            counts, held, nearest, deviations, feasible = choose(
                pool, poses, {r: records['scene'] for r, records in recordings.items()}, groups, matched)
        except ValueError as exc:
            raise ValueError(f'Category {cat}: {exc}') from exc
        for r, count in counts.items():
            membership['train'].extend(samples(pool[r], count))
        for r in held:
            membership['val'].extend(samples(pool[r], 100))
        evidence[cat] = dict(feasible_recording_pairs=feasible,
            train=[dict(recording=r, frames=n, available=len(pool[r]), pose=poses[r],
                        scene=recordings[r]['scene']) for r, n in counts.items()],
            val=[dict(recording=r, frames=100, pose=poses[r], scene=recordings[r]['scene'],
                      nearest_train=p, nearest_train_pose=poses[p], distance=d)
                 for r, p, d in zip(held, nearest, deviations)])
    frames = {r['sample']: r for r in rows}
    train, val = [set(membership[role]) for role in ('train', 'val')]
    assert len(train) == 1800 and len(val) == 600 and not train & val
    for key in ('camera_pixel_sha256', 'sonar_pixel_sha256', 'camera_file_sha256', 'sonar_file_sha256'):
        assert not {frames[s][key] for s in train} & {frames[s][key] for s in val}
    temporal_proof = {}
    if temporal:
        clip_members = {'train': defaultdict(list), 'val': defaultdict(list)}
        for role, ids in membership.items():
            for sample in ids:
                rec = frames[sample]['recording']
                clip_members[role][mapping[rec]['gopro_file']].append((rec, native[sample]))
        for clip in set(clip_members['train']) & set(clip_members['val']):
            left, right = clip_members['train'][clip], clip_members['val'][clip]
            recordings_in_clip = {rec for rec, _ in left+right}
            assert len(recordings_in_clip) == 1, clip
            gap_us = min(i['aris_time_us'] for _, i in right) - max(i['aris_time_us'] for _, i in left)
            gap_sd = min(i['sd_index'] for _, i in right) - max(i['sd_index'] for _, i in left)
            assert gap_us >= 2_000_000 and gap_sd >= 60
            temporal_proof[next(iter(recordings_in_clip))] = dict(
                aris_gap_us=gap_us, go_pro_sd_gap_frames=gap_sd, published_clip=clip)
    else:
        assert not {groups[frames[s]['recording']] for s in train} & {groups[frames[s]['recording']] for s in val}
    output.mkdir(parents=True, exist_ok=False)
    for side in ('camera', 'sonar'):
        images, annotations, dataset = {}, {}, {}
        for source_role in roles:
            source = read(DATA / f'{side}-{source_role}-coco.json')
            anns = {a['image_id']: a for a in source['annotations']}
            for i in source['images']:
                images[i['sample']] = i
                annotations[i['sample']] = anns[i['id']]
            dataset.update({r['sample_id']: r for r in read(DATA / f'{side}-{source_role}-dataset.json')})
        for role, ids in membership.items():
            rows = [dict(dataset[s], role=role) for s in ids]
            selected = [dict(images[s]) for s in ids]
            anns = [dict(annotations[s]) for s in ids]
            if matched:
                for new_id, (image, ann, row) in enumerate(zip(selected, anns, rows), 1):
                    image['id'] = ann['id'] = ann['image_id'] = row[f'coco_{side}_image_id'] = new_id
            dump(output / f'{side}-{role}-coco.json', dict(source, images=selected, annotations=anns))
            dump(output / f'{side}-{role}-dataset.json', rows)
    manifest = dict(source_freeze_sha256=digest(FROZEN / 'freeze.json'),
        source_native_manifest_sha256=digest(source_path), source_release_mapping_sha256=digest(mapping_path),
        files={p.name: digest(p) for p in sorted(output.glob('*.json'))},
        recordings=evidence, exclusion_by_recording=excluded, absent_or_mismatched_native_label=label_exclusions,
        membership=membership, original_label_sha256={s: label_hashes[s] for s in sorted(train|val)},
        test_content_read=False)
    if temporal:
        manifest.update(protocol='within_recording_temporal', temporal_gap_verification=temporal_proof)
    if matched:
        manifest.update(protocol='maximum_pose_support_recording_holdout',
                        parent_val_recordings_in_train=sorted({frames[s]['recording'] for s in train
                            if recordings[frames[s]['recording']]['role'] == 'val'}))
    dump(output / 'manifest.json', manifest)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    protocol = parser.add_mutually_exclusive_group()
    protocol.add_argument('--temporal', action='store_true')
    protocol.add_argument('--matched', action='store_true')
    args = parser.parse_args()
    prepare(args.output, args.temporal, args.matched)
