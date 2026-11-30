"""Build a self-contained equal-quota subset of the frozen UXO recording split."""
from argparse import ArgumentParser
from bisect import bisect_left
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
PARENT = ROOT / 'DataSet/paired_scene_coverage_compact/recording-repartition'
ROLES = ('train', 'val', 'test')
MODES = ('camera', 'sonar')
MATCH_FIELDS = ('sample', 'recording', 'scene', 'source_group', 'annotation_lineage')


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.write_bytes((json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode('utf-8'))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def views(coco):
    by_id = {im['id']: im for im in coco['images']}
    by_sample = {im['sample']: im for im in coco['images']}
    anns = {ann['image_id']: ann for ann in coco['annotations']}
    if len(by_id) != len(by_sample) or len(by_id) != len(coco['images']):
        raise ValueError('Duplicate image or sample ID')
    if len(anns) != len(coco['annotations']) or anns.keys() != by_id.keys():
        raise ValueError('Expected one annotation per image')
    return {key: (im, anns[im['id']]) for key, im in by_sample.items()}


def valid_box(image, annotation):
    x, y, w, h = annotation['bbox']
    return (all(math.isfinite(v) for v in (x, y, w, h)) and w > 0 and h > 0
            and 0 <= x <= x + w <= image['width'] and 0 <= y <= y + h <= image['height']
            and annotation['area'] == w * h and not annotation['iscrowd'])


def frame_number(sample):
    return int(sample.rsplit('_', 1)[1])


def spaced(samples, quota):
    ordered = sorted(samples, key=frame_number)
    frames = list(map(frame_number, ordered))
    picked = []
    minimum = 0
    for i in range(quota):
        maximum = len(ordered) - quota + i
        target = frames[0] + i * (frames[-1] - frames[0]) / (quota - 1) if quota > 1 else frames[0]
        right = min(maximum, bisect_left(frames, target, minimum, maximum + 1))
        index = min((max(minimum, right - 1), right), key=lambda j: (abs(frames[j] - target), j))
        picked.append(ordered[index])
        minimum = index + 1
    return picked


def scan_recording(item, metadata, role_views, proof, category_names):
    rec, samples = item
    entry = metadata[rec]
    if entry['source_inferred']:
        return rec, ['pair_source_inferred']
    errors = []
    data = role_views[entry['role']]
    for sample in samples:
        cam, son = (data[mode].get(sample) for mode in MODES)
        if cam is None or son is None:
            errors.append(f'{sample}:missing_paired_view')
            continue
        if (any(cam[0][field] != son[0][field] for field in MATCH_FIELDS)
                or cam[0]['recording'] != rec or cam[0]['scene'] != entry['scene']
                or cam[0]['source_group'] != entry['source_group']
                or cam[0]['annotation_lineage'] != proof['sample_lineage'][sample]['kind']
                or cam[1]['category_id'] != son[1]['category_id']
                or category_names[cam[1]['category_id']] != entry['scene'].split('|')[0]):
            errors.append(f'{sample}:identity_or_class_mismatch')
            continue
        for mode, (image, ann) in zip(MODES, (cam, son), strict=True):
            original = (ROOT / image['file_name']).resolve()
            fingerprints = proof['source_frame_file_and_pixel_sha256'].get(image['file_name'])
            if not valid_box(image, ann):
                errors.append(f'{sample}:{mode}:invalid_box')
            if (not original.is_relative_to(ROOT) or not original.is_file()
                    or not fingerprints or digest(original) != fingerprints[0]):
                errors.append(f'{sample}:{mode}:source_file_unverified')
    return rec, errors


def choose_quota(eligible, recordings, samples_by_rec, classes):
    options = []
    coverage = {(role, category) for role in ROLES for category in classes}
    for quota in range(1, max(len(samples_by_rec[rec]) for rec in eligible) + 1):
        counts = Counter((recordings[r]['role'], recordings[r]['scene'].split('|')[0])
                         for r in eligible if len(samples_by_rec[r]) >= quota)
        if all(counts[key] >= 2 for key in coverage):
            options.append((sum(counts.values()) * quota, quota))
    if not options:
        raise ValueError('No quota preserves two recordings per class and role')
    return max(options)[1]


def verify(output):
    state = read(output / 'freeze.json')
    for name, fingerprint in state['manifest_sha256'].items():
        if digest(output / name) != fingerprint:
            raise ValueError(f'Package manifest fingerprint mismatch: {name}')
    quota = state['pairs_per_recording']
    registry = read(output / 'recordings.json')
    pairs = defaultdict(list)
    for line in (output / 'pairs.jsonl').read_bytes().splitlines():
        row = json.loads(line)
        pairs[row['role']].append(row)
    seen = defaultdict(set)
    image_checks = []
    for role in ROLES:
        split = (output / f'{role}.txt').read_text(encoding='utf-8').splitlines()
        outputs = {mode: views(read(output / f'{mode}_{role}_coco.json')) for mode in MODES}
        if list(outputs['camera']) != split or list(outputs['sonar']) != split:
            raise ValueError(f'COCO membership mismatch: {role}')
        if [row['sample'] for row in pairs[role]] != split:
            raise ValueError(f'Pair membership mismatch: {role}')
        counts = Counter(pair['recording'] for pair in pairs[role])
        if dict(counts) != {rec: quota for rec, record in registry.items() if record['role'] == role and record['selected_pairs']}:
            raise ValueError(f'Invalid recording quotas: {role}')
        current = defaultdict(set, sample=set(split), recording=set(counts))
        for index, pair in enumerate(pairs[role], start=1):
            for mode in MODES:
                im, ann = outputs[mode][pair['sample']]
                view = pair[mode]
                if (im['id'] != pair['image_id'] or pair['image_id'] != index
                        or ann['image_id'] != index or ann['category_id'] != pair['category_id']
                        or im['file_name'] != view['file_name'] or im['recording'] != pair['recording']
                        or not valid_box(im, ann)):
                    raise ValueError(f'Pair or annotation mismatch: {pair["sample"]} {mode}')
                path = (output / view['file_name']).resolve()
                if not path.is_relative_to(output):
                    raise ValueError(f'Image outside package: {path}')
                image_checks.append((path, im, view))
                for field in ('file_sha256', 'pixel_sha256'):
                    current[(mode, field)].add(view[field])
        for key, values in current.items():
            if seen[key] & values:
                raise ValueError(f'Cross-role duplicate: {role} {key}')
            seen[key].update(values)
        if len(split) != state['roles'][role]['pairs'] or len(counts) != state['roles'][role]['recordings']:
            raise ValueError(f'Counts differ from freeze: {role}')

    def check(task):
        path, im, view = task
        if digest(path) != view['file_sha256']:
            raise ValueError(f'Copied image digest mismatch: {path}')
        with Image.open(path) as decoded:
            if (decoded.size != (im['width'], im['height'])
                    or sha256(decoded.tobytes()).hexdigest() != view['pixel_sha256']):
                raise ValueError(f'Decoded image mismatch: {path}')

    with ThreadPoolExecutor(max_workers=6) as pool:
        for _ in pool.map(check, image_checks):
            pass
    return state


def build():
    recordings = read(PARENT / 'recordings.json')
    proof = read(PARENT / 'verification.json')
    inputs = {name: digest(PARENT / name) for name in ('freeze.json', 'verification.json', 'recordings.json')}
    role_views = {}
    samples_by_rec = defaultdict(list)
    for role in ROLES:
        role_views[role] = {}
        split = PARENT / f'{role}.txt'
        inputs[split.name] = digest(split)
        for sample in split.read_text(encoding='utf-8').splitlines():
            rec = sample.rsplit('_', 1)[0]
            if recordings[rec]['role'] != role:
                raise ValueError(f'Frozen role mismatch: {sample}')
            samples_by_rec[rec].append(sample)
        for mode in MODES:
            path = PARENT / f'{mode}_{role}_coco.json'
            inputs[path.name] = digest(path)
            if inputs[path.name] != proof['file_sha256'][path.name]:
                raise ValueError(f'Frozen annotation fingerprint mismatch: {path}')
            coco = read(path)
            role_views[role][mode] = views(coco)
            categories = coco['categories']
    if Counter({r: len(s) for r, s in samples_by_rec.items()}) != Counter({r: m['pairs'] for r, m in recordings.items()}):
        raise ValueError('Frozen recording counts changed')
    if len({s for bundle in samples_by_rec.values() for s in bundle}) != 5890:
        raise ValueError('Unexpected frozen sample membership')
    class_names = {c['id']: c['name'] for c in categories}

    def scan(item):
        return scan_recording(item, recordings, role_views, proof, class_names)

    with ThreadPoolExecutor(max_workers=6) as pool:
        errors = dict(pool.map(scan, sorted(samples_by_rec.items())))
    eligible = [r for r in recordings if not errors[r]]
    quota = choose_quota(eligible, recordings, samples_by_rec, class_names.values())
    output = PARENT / f'equal-pairs-{quota}'
    if output.exists():
        raise FileExistsError(output)
    registry = {}
    by_role = defaultdict(list)
    for rec, info in sorted(recordings.items()):
        n = len(samples_by_rec[rec])
        reason = errors[rec]
        if not reason and n < quota:
            reason = ['insufficient_pairs']
        chosen = [] if reason else spaced(samples_by_rec[rec], quota)
        by_role[info['role']].extend(chosen)
        registry[rec] = {**info, 'available_pairs': n, 'selected_pairs': len(chosen), 'exclusion_reasons': reason}

    stats = {}
    with TemporaryDirectory(prefix='.build-equal-pairs-', dir=PARENT) as temporary:
        staging = Path(temporary) / output.name
        staging.mkdir()
        with (staging / 'pairs.jsonl').open('w', encoding='utf-8', newline='\n') as pairs:
            for role in ROLES:
                selected = by_role[role]
                role_coco = {mode: {'images': [], 'annotations': [], 'categories': categories} for mode in MODES}
                class_counts = Counter()
                selected_records = set()
                for mode in MODES:
                    (staging / 'images' / mode / role).mkdir(parents=True)
                for index, sample in enumerate(selected, start=1):
                    pair = {'image_id': index, 'sample': sample, 'role': role, 'aris_frame': frame_number(sample)}
                    for mode in MODES:
                        im, ann = role_views[role][mode][sample]
                        original = ROOT / im['file_name']
                        target = Path('images') / mode / role / (sample + original.suffix.lower())
                        file_sha, pixel_sha = proof['source_frame_file_and_pixel_sha256'][im['file_name']]
                        copyfile(original, staging / target)
                        info = role_coco[mode]
                        info['images'].append(dict(im, id=index, file_name=target.as_posix()))
                        info['annotations'].append(dict(ann, id=index, image_id=index))
                        pair[mode] = {'file_name': target.as_posix(), 'source_file': im['file_name'],
                                      'file_sha256': file_sha, 'pixel_sha256': pixel_sha}
                    pair['recording'] = im['recording']
                    pair['scene'] = im['scene']
                    pair['source_group'] = im['source_group']
                    pair['category_id'] = ann['category_id']
                    selected_records.add(pair['recording'])
                    class_counts[class_names[pair['category_id']]] += 1
                    pairs.write(json.dumps(pair, ensure_ascii=False) + '\n')
                stats[role] = {'pairs': len(selected), 'recordings': len(selected_records), 'classes': dict(class_counts)}
                for mode in MODES:
                    write(staging / f'{mode}_{role}_coco.json', role_coco[mode])
                (staging / f'{role}.txt').write_bytes(('\n'.join(selected) + '\n').encode())
        write(staging / 'recordings.json', registry)
        write(staging / 'freeze.json', {
            'parent': PARENT.relative_to(ROOT).as_posix(), 'parent_input_sha256': inputs,
            'pairs_per_recording': quota, 'roles': stats,
            'source_groups_by_role': {role: sorted({r['source_group'] for r in registry.values()
                                                   if r['role'] == role and r['selected_pairs']}) for role in ROLES},
            'builder_sha256': digest(Path(__file__)),
            'manifest_sha256': {p.name: digest(p) for p in sorted(staging.iterdir()) if p.is_file()},
        })
        verify(staging.resolve())
        staging.rename(output)
    print(output)
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--verify', type=Path, metavar='DATASET')
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(args.verify.resolve())['roles'], indent=2))
    else:
        build()
