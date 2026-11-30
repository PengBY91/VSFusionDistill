"""Build a temporally spaced, self-contained subset of a frozen paired dataset."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import csv
import json

from build_equal_recording_pairs import MODES, PARENT, ROLES, ROOT, digest, frame_number, read, spaced, views, write
from build_coverage_first_uxo_pairs import verify


SOURCE = PARENT / 'recording-pairs-110-topup'
OUTPUT = PARENT / 'recording-pairs-cap85'
CAP = 85
RATIO_OUTPUT = PARENT / 'recording-pairs-6-2-2'


def load_inputs(source):
    state = read(source / 'freeze.json')
    names = ['recordings.json', 'pairs.jsonl', *(f'{role}.txt' for role in ROLES),
             *(f'{mode}_{role}_coco.json' for role in ROLES for mode in MODES)]
    hashes = {name: digest(source / name) for name in names}
    if any(value != state['manifest_sha256'][name] for name, value in hashes.items()):
        raise ValueError('Source manifest changed')
    hashes['freeze.json'] = digest(source / 'freeze.json')
    registry = read(source / 'recordings.json')
    pairs = defaultdict(list)
    by_sample = {}
    for line in (source / 'pairs.jsonl').read_bytes().splitlines():
        row = json.loads(line)
        sample = row['sample']
        rec = row['recording']
        if (sample in by_sample or row['aris_frame'] != frame_number(sample)
                or sample.rpartition('_')[0] != rec or registry[rec]['role'] != row['role']):
            raise ValueError(f'Invalid source member: {sample}')
        pairs[rec].append(sample)
        by_sample[sample] = row
    if len(by_sample) != sum(entry['pairs'] for entry in state['roles'].values()):
        raise ValueError('Source count differs from freeze')
    return registry, pairs, by_sample, hashes, state['roles']


def allocate_quotas(registry, cap, targets):
    available = {rec: min(cap, entry['selected_pairs']) for rec, entry in registry.items()}
    quotas = {}
    for role in ROLES:
        records = sorted(rec for rec, entry in registry.items() if entry['role'] == role)
        target = targets[role]
        if not (sum(min(2, available[r]) for r in records) <= target <= sum(available[r] for r in records)):
            raise ValueError(f'Split target cannot preserve coverage and endpoints: {role}')
        common = max(n for n in range(2, cap + 1) if sum(min(available[r], n) for r in records) <= target)
        limits = {r: min(available[r], common) for r in records}
        remainder = target - sum(limits.values())
        if remainder:
            by_scene = defaultdict(list)
            for rec in records:
                if available[rec] > common:
                    by_scene[registry[rec]['scene']].append(rec)
            size = sum(map(len, by_scene.values()))
            shares = {scene: divmod(remainder * len(group), size) for scene, group in by_scene.items()}
            missing = remainder - sum(a for a, _ in shares.values())
            extra = set(sorted(shares, key=lambda scene: (-shares[scene][1], scene))[:missing])
            for scene, group in by_scene.items():
                for rec in group[:shares[scene][0] + (scene in extra)]:
                    limits[rec] += 1
        if sum(limits.values()) != target:
            raise ValueError(f'Integer quotas differ from split target: {role}')
        quotas.update(limits)
    return quotas


def build(source, output, cap, *, split_targets=None):
    if cap < 2:
        raise ValueError('Cap must allow both recording endpoints')
    if output.exists():
        raise FileExistsError(output)
    source_registry, samples, by_sample, hashes, source_stats = load_inputs(source)
    quotas = allocate_quotas(source_registry, cap, split_targets) if split_targets else {}
    registry = {}
    selected = defaultdict(set)
    for rec, entry in source_registry.items():
        before = samples[rec]
        if len(before) != entry['selected_pairs']:
            raise ValueError(f'Source count differs from recording registry: {rec}')
        limit = quotas.get(rec, cap)
        kept = spaced(before, limit) if len(before) > limit else before
        first_last = [min(map(frame_number, kept)), max(map(frame_number, kept))] if kept else []
        if before and first_last != [min(map(frame_number, before)), max(map(frame_number, before))]:
            raise ValueError(f'Temporal endpoints lost: {rec}')
        selected[entry['role']].update(kept)
        fields = ('role', 'scene', 'source_group', 'source_inferred', 'original_research_held_out',
                  'frame_time_us', 'original_aris_frames', 'reason')
        registry[rec] = {**{field: entry[field] for field in fields},
                         'original_parent_pairs': entry.get('original_parent_pairs', entry['parent_pairs']),
                         'parent_pairs': len(before),
                         'parent_retained': len(kept), 'parent_removed': len(before) - len(kept),
                         'new_pairs': 0, 'selected_pairs': len(kept), 'selected_aris_span': first_last}
    stats = {}
    with TemporaryDirectory(prefix='.build-cap-pairs-', dir=output.parent) as temporary:
        package = Path(temporary) / output.name
        package.mkdir()
        with (package / 'pairs.jsonl').open('w', encoding='utf-8', newline='\n') as handle:
            for role in ROLES:
                members = (source / f'{role}.txt').read_text().splitlines()
                if set(members) != {s for s, row in by_sample.items() if row['role'] == role}:
                    raise ValueError(f'Source split does not match pair membership: {role}')
                keep = [s for s in members if s in selected[role]]
                new_coco = {}
                src_coco = {}
                for mode in MODES:
                    coco = read(source / f'{mode}_{role}_coco.json')
                    src_coco[mode] = views(coco)
                    if list(src_coco[mode]) != members:
                        raise ValueError(f'Source COCO order does not match: {mode} {role}')
                    new_coco[mode] = {**coco, 'images': [], 'annotations': []}
                    (package / 'images' / mode / role).mkdir(parents=True)
                categories = new_coco['camera']['categories']
                counts = Counter()
                for index, sample in enumerate(keep, start=1):
                    old = by_sample[sample]
                    row = {**old, 'image_id': index, 'source_image_id': old['image_id'],
                           'new_pair': False, 'source_new_pair': old.get('source_new_pair', old['new_pair'])}
                    for mode in MODES:
                        image, ann = src_coco[mode][sample]
                        name = old[mode]['file_name']
                        path = (source / name).resolve()
                        if (not path.is_relative_to(source) or Path(name).parent.as_posix() != f'images/{mode}/{role}'
                                or image['file_name'] != name or image['id'] != old['image_id']):
                            raise ValueError(f'Source pair disagrees with COCO: {mode} {sample}')
                        copyfile(path, package / name)
                        new_coco[mode]['images'].append(dict(image, id=index))
                        new_coco[mode]['annotations'].append(dict(ann, id=index, image_id=index))
                    counts[row['category_id']] += 1
                    handle.write(json.dumps(row, ensure_ascii=False) + '\n')
                (package / f'{role}.txt').write_bytes(('\n'.join(keep) + '\n').encode())
                for mode in MODES:
                    write(package / f'{mode}_{role}_coco.json', new_coco[mode])
                stats[role] = {**source_stats[role], 'pairs': len(keep), 'new_pairs': 0,
                               'classes': {entry['name']: counts[entry['id']] for entry in categories}}

        write(package / 'recordings.json', registry)
        fields = ('role', 'scene', 'original_aris_frames', 'original_parent_pairs', 'parent_pairs',
                  'parent_removed', 'selected_pairs', 'reason')
        with (package / 'recordings.csv').open('w', newline='', encoding='utf-8-sig') as handle:
            writer = csv.DictWriter(handle, ('recording', *fields))
            writer.writeheader()
            for rec, entry in registry.items():
                writer.writerow({'recording': rec, **{field: entry[field] for field in fields}})
        targets = {'split_pair_targets': split_targets} if split_targets else {}
        write(package / 'freeze.json', {'parent': source.relative_to(ROOT).as_posix(), 'parent_input_sha256': hashes, **targets,
              'maximum_pairs_per_recording': cap, 'roles': stats, 'builder_sha256': digest(Path(__file__)),
              'selection': 'nearest_to_evenly_spaced_aris_frame_numbers_with_endpoints',
              'manifest_sha256': {file.name: digest(file) for file in sorted(package.iterdir()) if file.is_file()}})
        verify(package)
        package.rename(output)
    return stats


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--verify', type=Path, metavar='DATASET')
    mode.add_argument('--split-6-2-2', action='store_true', help='Preserve Train and trim Val and Test to a 6:2:2 pair ratio.')
    args = parser.parse_args()
    if args.verify:
        stats = verify(args.verify)
    elif args.split_6_2_2:
        train = read(OUTPUT / 'freeze.json')['roles']['train']['pairs']
        held_out, remainder = divmod(train, 3)
        if remainder:
            raise ValueError('Exact 6:2:2 requires Train to be divisible by three')
        stats = build(OUTPUT.resolve(), RATIO_OUTPUT, CAP,
                      split_targets={'train': train, 'val': held_out, 'test': held_out})
    else:
        stats = build(SOURCE.resolve(), OUTPUT, CAP)
    print(json.dumps({role: {k: entry[k] for k in ('pairs', 'recordings', 'classes')}
                      for role, entry in stats.items()}, indent=2))
