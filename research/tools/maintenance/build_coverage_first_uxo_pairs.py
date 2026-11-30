"""Build and verify the UXO subset that retains sparse recordings and caps dense ones."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfile, copytree
from tempfile import TemporaryDirectory
import csv
import json
import math

from PIL import Image

from build_equal_recording_pairs import MODES, PARENT, ROLES, ROOT, digest, frame_number, read, spaced, valid_box, views, write
from review_sparse_uxo_pairs import CAMERA_SIZE, EXTRACTED, PROCESSED, SONAR_DISPLAY, decode, rows


CAP = 90
OUTPUT = PARENT / 'coverage-first-pairs'
PUBLISHED_CAMERA = 'published_camera_box'
VISUAL = 'assistant_visual_box'


def pixels(path):
    from hashlib import sha256
    with Image.open(path) as image:
        return image.size, sha256(image.tobytes()).hexdigest()


def new_views(staging, candidate, decision, info, category_id):
    sample = candidate['sample']
    sonar_w, sonar_h = candidate['sonar_size']
    x, y, right, bottom = decision['sonar_display_xyxy']
    if not 0 <= x < right <= SONAR_DISPLAY[0] or not 0 <= y < bottom <= SONAR_DISPLAY[1]:
        raise ValueError(f'Invalid review coordinates: {sample}')
    sonar = [math.floor(x * sonar_w / SONAR_DISPLAY[0]), math.floor(y * sonar_h / SONAR_DISPLAY[1]),
             math.ceil(right * sonar_w / SONAR_DISPLAY[0]), math.ceil(bottom * sonar_h / SONAR_DISPLAY[1])]
    camera = decision.get('camera_xyxy', candidate['camera_xyxy'])
    descriptors = {'camera': (CAMERA_SIZE, camera, VISUAL if 'camera_xyxy' in decision else PUBLISHED_CAMERA),
                   'sonar': ((sonar_w, sonar_h), sonar, VISUAL)}
    pair = {}
    for mode, ((width, height), (x0, y0, x1, y1), lineage) in descriptors.items():
        source = staging / 'frames' / f'{sample}-{mode}.png'
        fingerprint = digest(source)
        if fingerprint != candidate[f'{mode}_png_sha256']:
            raise ValueError(f'Reviewed frame changed: {source}')
        size, pixel_sha = pixels(source)
        if size != (width, height):
            raise ValueError(f'Reviewed frame size changed: {source}')
        image = {'sample': sample, 'recording': candidate['recording'], 'width': width, 'height': height,
                 'scene': info['scene'], 'source_group': info['source_group'], 'annotation_lineage': lineage}
        ann = {'category_id': category_id, 'bbox': [x0, y0, x1 - x0, y1 - y0],
               'area': (x1 - x0) * (y1 - y0), 'iscrowd': 0}
        pair[mode] = (image, ann, source, fingerprint, pixel_sha)
    return pair


def verify_expansions(inventory, decisions, staging):
    fingerprints = {}
    for rec, scan in inventory['recordings'].items():
        accepted = [c for c in scan['reviewed_candidates'] if isinstance(decisions[c['sample']], dict)]
        if not accepted:
            continue
        clip = Path(scan['published_clip'])
        table = Path(scan['frame_table'])
        if digest(clip) != scan['published_clip_sha256'] or digest(table) != scan['frame_table_sha256']:
            raise ValueError(f'Source changed since review: {rec}')
        times = {int(r['FrameIndex']): int(r['FrameTime']) for r in rows(table)}
        onset = times[scan['aris_onset']]
        for candidate in accepted:
            aris = candidate['aris_frame']
            recalculated = (times[aris] - onset) * 30000 // 1001000000 + scan['go_pro_offset']
            camera_source_valid = (digest(Path(candidate['published_label'])) == candidate['published_label_sha256']
                                   if 'published_label' in candidate else
                                   bool(candidate.get('camera_anchor_samples'))
                                   and 'camera_xyxy' in decisions[candidate['sample']])
            if (recalculated != candidate['sd_frame'] or times[aris] != candidate['aris_time_us']
                    or not camera_source_valid or digest(Path(candidate['aris_raw'])) != candidate['aris_raw_sha256']):
                raise ValueError(f'Time mapping or source mismatch: {candidate["sample"]}')
            with Image.open(candidate['aris_raw']) as source, Image.open(
                    staging / 'frames' / f'{candidate["sample"]}-sonar.png') as rendered:
                if source.convert('L').tobytes() != rendered.tobytes():
                    raise ValueError(f'Sonar export mismatch: {candidate["sample"]}')
        middle = accepted[len(accepted) // 2]
        sd = middle['sd_frame']
        with Image.open(staging / 'frames' / f'{middle["sample"]}-camera.png') as exported:
            if exported.tobytes() != decode(clip, [sd])[sd].tobytes():
                raise ValueError(f'Independent camera decode mismatch: {middle["sample"]}')
        fingerprints[rec] = middle['sample']
    return fingerprints


def load_parent():
    proof = read(PARENT / 'verification.json')
    inputs = {name: digest(PARENT / name) for name in ('freeze.json', 'verification.json', 'recordings.json')}
    samples = defaultdict(list)
    lookups = {}
    for role in ROLES:
        split = PARENT / f'{role}.txt'
        inputs[split.name] = digest(split)
        for sample in split.read_text().splitlines():
            samples[sample.rsplit('_', 1)[0]].append(sample)
        for mode in MODES:
            path = PARENT / f'{mode}_{role}_coco.json'
            inputs[path.name] = digest(path)
            if inputs[path.name] != proof['file_sha256'][path.name]:
                raise ValueError(f'Frozen annotation fingerprint mismatch: {path}')
            coco = read(path)
            categories = coco['categories']
            lookups[role, mode] = views(coco)
    return proof, inputs, samples, lookups, categories


def inherited_views(proof, lookups, role, sample):
    pair = {}
    for mode in MODES:
        view, ann = lookups[role, mode][sample]
        source = ROOT / view['file_name']
        fhash, phash = proof['source_frame_file_and_pixel_sha256'][view['file_name']]
        pair[mode] = (view, ann, source, fhash, phash)
    return pair


def retain_spaced(existing, quota, prior_members):
    if not prior_members:
        return spaced(existing, quota)
    picked = [s for s in existing if s in prior_members]
    remaining = set(existing) - set(picked)
    if len(picked) > quota:
        raise ValueError('New cap cannot hold all prior samples')
    if not picked:
        return spaced(existing, quota)
    while len(picked) < quota:
        selected = max(remaining, key=lambda s: (min(abs(frame_number(s) - frame_number(p)) for p in picked),
                                                  -frame_number(s)))
        picked.append(selected)
        remaining.remove(selected)
    return picked


def build(staging, output, *, cap=CAP, retain_from=None):
    if output.exists():
        raise FileExistsError(output)
    recordings = read(PARENT / 'recordings.json')
    proof, inputs, samples, lookups, categories = load_parent()
    category_ids = {c['name']: c['id'] for c in categories}
    inventory = read(staging / 'candidates.json')
    decisions = read(staging / 'review-decisions.json')
    candidate_ids = {c['sample'] for item in inventory['recordings'].values() for c in item['reviewed_candidates']}
    if candidate_ids != decisions.keys() or sum(len(s) for s in samples.values()) != 5890:
        raise ValueError('Unexpected parent or review membership')
    prior_members = {role: set((retain_from / f'{role}.txt').read_text().splitlines()) if retain_from else set()
                     for role in ROLES}
    camera_decode_checks = verify_expansions(inventory, decisions, staging)
    stats = {}
    registry = {}
    by_role = defaultdict(list)
    with TemporaryDirectory(prefix='.build-coverage-first-', dir=output.parent) as temporary:
        package = Path(temporary) / output.name
        review = package / 'review'
        review.mkdir(parents=True)
        for name in ('candidates.json', 'review-decisions.json'):
            copyfile(staging / name, review / name)
        copytree(staging / 'reviewed-sheets', review / 'sheets')
        for name in ('span-survey.json', 'span-selection.json', 'span-topup-decisions.json',
                     'topup-110-decisions.json', 'topup-110-counts.csv', 'topup-110-extensions.json'):
            if (staging / name).is_file():
                copyfile(staging / name, review / name)
        if (staging / 'spans').is_dir():
            copytree(staging / 'spans', review / 'spans')
        write(review / 'independent-camera-decodes.json', camera_decode_checks)
        for rec, info in sorted(recordings.items()):
            existing = samples[rec]
            if len(existing) != info['pairs']:
                raise ValueError(f'Frozen pair count mismatch: {rec}')
            review_rows = inventory['recordings'].get(rec, {}).get('reviewed_candidates', [])
            added = {c['sample']: c for c in review_rows if isinstance(decisions[c['sample']], dict)}
            source_folder, = EXTRACTED.glob(f'*/{rec}')
            raw_table = PROCESSED / 'aris' / rec / f'{rec}_frames.csv'
            if not raw_table.is_file():
                raw_table = source_folder / 'aris_frame_meta.csv'
            raw_frames = sum(1 for _ in rows(raw_table))
            kept = [] if info['source_inferred'] else retain_spaced(existing, min(cap, len(existing)),
                                                                    prior_members[info['role']])
            if set(existing) & added.keys() or len(kept) + len(added) > cap:
                raise ValueError(f'Invalid selection: {rec}')
            registry[rec] = {**info, 'original_aris_frames': raw_frames, 'parent_pairs': len(existing),
                             'parent_retained': len(kept), 'parent_removed': len(existing) - len(kept),
                             'new_candidates_reviewed': len(review_rows), 'new_pairs': len(added),
                             'selected_pairs': len(kept) + len(added),
                             'reason': 'published_pair_mapping_missing' if info['source_inferred'] else ''}
            for sample in sorted([*kept, *added], key=frame_number):
                by_role[info['role']].append((sample, rec, added.get(sample)))
        with (package / 'pairs.jsonl').open('w', encoding='utf-8', newline='\n') as handle:
            for role in ROLES:
                output_coco = {mode: {'images': [], 'annotations': [], 'categories': categories} for mode in MODES}
                members = []
                for mode in MODES:
                    (package / 'images' / mode / role).mkdir(parents=True)
                for index, (sample, rec, candidate) in enumerate(by_role[role], start=1):
                    info = registry[rec]
                    cat = category_ids[info['scene'].split('|')[0]]
                    pair = {'sample': sample, 'image_id': index, 'recording': rec, 'role': role,
                            'aris_frame': frame_number(sample), 'scene': info['scene'], 'category_id': cat,
                            'source_group': info['source_group'], 'new_pair': candidate is not None}
                    if candidate:
                        annotations = new_views(staging, candidate, decisions[sample], info, cat)
                        pair['sd_frame'] = candidate['sd_frame']
                        pair['published_clip'] = inventory['recordings'][rec]['published_clip']
                        if 'review_round' in candidate:
                            pair['review_round'] = candidate['review_round']
                    else:
                        annotations = inherited_views(proof, lookups, role, sample)
                        pair['parent_lineage'] = proof['sample_lineage'][sample]
                    for mode, (im, ann, source, file_sha, pixel_sha) in annotations.items():
                        name = Path('images') / mode / role / (sample + source.suffix.lower())
                        if (im['sample'] != sample or im['recording'] != rec or im['scene'] != info['scene']
                                or im['source_group'] != info['source_group'] or ann['category_id'] != cat):
                            raise ValueError(f'Invalid pair source identity: {sample} {mode}')
                        copyfile(source, package / name)
                        output_coco[mode]['images'].append(dict(im, id=index, file_name=name.as_posix()))
                        output_coco[mode]['annotations'].append(dict(ann, id=index, image_id=index))
                        pair[mode] = {'file_name': name.as_posix(), 'file_sha256': file_sha, 'pixel_sha256': pixel_sha,
                                      'annotation_lineage': im['annotation_lineage']}
                        if not candidate:
                            pair[mode]['parent_file_name'] = im['file_name']
                    handle.write(json.dumps(pair, ensure_ascii=False) + '\n')
                    members.append(sample)
                (package / f'{role}.txt').write_bytes(('\n'.join(members) + '\n').encode())
                if not prior_members[role].issubset(members):
                    raise ValueError(f'Lost prior samples: {role}')
                for mode in MODES:
                    write(package / f'{mode}_{role}_coco.json', output_coco[mode])
                kept = {rec: row for rec, row in registry.items() if row['role'] == role and row['selected_pairs']}
                scenes = defaultdict(list)
                for rec, row in kept.items():
                    scenes[row['scene']].append(rec)
                stats[role] = {'pairs': len(members), 'recordings': len(kept), 'scenes': dict(scenes),
                               'new_pairs': sum(r['new_pairs'] for r in kept.values()),
                               'classes': {category: sum(r['selected_pairs'] for r in kept.values()
                                                         if r['scene'].split('|')[0] == category)
                                           for category in category_ids}}
        write(package / 'recordings.json', registry)
        fields = ['role', 'scene', 'original_aris_frames', 'parent_pairs', 'parent_retained', 'parent_removed',
                  'new_candidates_reviewed', 'new_pairs', 'selected_pairs', 'reason']
        with (package / 'recordings.csv').open('w', newline='', encoding='utf-8-sig') as handle:
            writer = csv.DictWriter(handle, ['recording', *fields])
            writer.writeheader()
            for rec, row in registry.items():
                writer.writerow({'recording': rec, **{key: row[key] for key in fields}})
        retained = {'retained_from_manifest_sha256': digest(retain_from / 'freeze.json'),
                    'prior_members_retained': {role: len(prior_members[role]) for role in ROLES}} if retain_from else {}
        write(package / 'freeze.json', {'parent': PARENT.relative_to(ROOT).as_posix(), 'parent_input_sha256': inputs, **retained,
              'maximum_pairs_per_recording': cap, 'roles': stats, 'builder_sha256': digest(Path(__file__)),
              'manifest_sha256': {p.relative_to(package).as_posix(): digest(p)
                                  for p in sorted([*package.glob('*.*'), *review.rglob('*.*')]) if p.is_file()}})
        verify(package)
        package.rename(output)
    return stats


def verify(output):
    output = output.resolve()
    state = read(output / 'freeze.json')
    for name, fingerprint in state['manifest_sha256'].items():
        if digest(output / name) != fingerprint:
            raise ValueError(f'Manifest fingerprint mismatch: {name}')
    registry = read(output / 'recordings.json')
    pairs = defaultdict(list)
    for line in (output / 'pairs.jsonl').read_bytes().splitlines():
        row = json.loads(line)
        pairs[row['role']].append(row)
    global_seen = defaultdict(set)
    image_checks = []
    for role in ROLES:
        members = (output / f'{role}.txt').read_text().splitlines()
        coco = {mode: views(read(output / f'{mode}_{role}_coco.json')) for mode in MODES}
        if not all(list(coco[mode]) == members for mode in MODES) or [p['sample'] for p in pairs[role]] != members:
            raise ValueError(f'Dual-modality membership mismatch: {role}')
        current = defaultdict(set, sample=set(members))
        counts = Counter(p['recording'] for p in pairs[role])
        added = Counter(p['recording'] for p in pairs[role] if p['new_pair'])
        role_rows = {r: d for r, d in registry.items() if d['role'] == role}
        expected = {r: d['selected_pairs'] for r, d in role_rows.items() if d['selected_pairs']}
        if counts != expected or len(members) != state['roles'][role]['pairs'] or len(set(members)) != len(members):
            raise ValueError(f'Unexpected pair counts: {role}')
        for rec, row in role_rows.items():
            if (counts[rec] != row['parent_retained'] + added[rec] or added[rec] != row['new_pairs']
                    or counts[rec] > state['maximum_pairs_per_recording']
                    or bool(counts[rec]) == row['source_inferred']):
                raise ValueError(f'Invalid recording counts: {rec}')
        if {d['scene'] for d in role_rows.values()} != {role_rows[r]['scene'] for r in counts}:
            raise ValueError(f'Lost scene coverage: {role}')
        current['recording'].update(counts)
        for index, pair in enumerate(pairs[role], start=1):
            for mode in MODES:
                sample = pair['sample']
                im, ann = coco[mode][sample]
                view = pair[mode]
                if (im['id'] != index or pair['image_id'] != index or ann['image_id'] != index
                        or im['recording'] != pair['recording'] or im['scene'] != pair['scene']
                        or im['source_group'] != pair['source_group'] or im['file_name'] != view['file_name']
                        or not valid_box(im, ann) or ann['category_id'] != pair['category_id']):
                    raise ValueError(f'Invalid output pair: {sample} {mode}')
                path = (output / view['file_name']).resolve()
                if not path.is_relative_to(output):
                    raise ValueError(f'Image outside package: {path}')
                image_checks.append((path, im, view))
                for field in ('file_sha256', 'pixel_sha256'):
                    current[mode, field].add(view[field])
        for kind, values in current.items():
            if global_seen[kind] & values:
                raise ValueError(f'Cross-role duplicate: {role} {kind}')
            global_seen[kind].update(values)

    def verify_image(task):
        path, im, view = task
        if digest(path) != view['file_sha256'] or pixels(path) != ((im['width'], im['height']), view['pixel_sha256']):
            raise ValueError(f'Image bytes, dimensions, or decoded pixels mismatch: {path}')

    with ThreadPoolExecutor(max_workers=6) as pool:
        for _ in pool.map(verify_image, image_checks):
            pass
    return state['roles']


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--staging', type=Path)
    group.add_argument('--verify', type=Path)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--cap', type=int, default=CAP)
    parser.add_argument('--retain-from', type=Path, metavar='DATASET')
    args = parser.parse_args()
    report = verify(args.verify) if args.verify else build(args.staging, args.output, cap=args.cap, retain_from=args.retain_from)
    print(json.dumps(report, indent=2))
