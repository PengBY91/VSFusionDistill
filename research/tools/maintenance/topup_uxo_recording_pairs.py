"""Stage, review, and assemble published-source pairs toward 110 per UXO recording."""

from argparse import ArgumentParser
from bisect import bisect_left
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfile
import csv
import json
import subprocess

from PIL import Image, ImageDraw, ImageOps

from build_equal_recording_pairs import PARENT, ROLES, digest, read, spaced, views, write
from review_sparse_uxo_pairs import BOX_KEYS, CAMERA_SIZE, EXTRACTED, FRAME_MAP, PROCESSED, SONAR_DISPLAY, decode, rows


BASE = PARENT / 'span-reviewed-pairs'
OUTPUT = PARENT / 'recording-pairs-110-topup'
TARGET = 110
PAGE_SIZE = 30

# Time windows for the recordings first expanded in this pass. For established
# sweeps and ellipses, stay within the span already covered by accepted anchors.
EXTENDED = {'2023-09-21_124735': (59, 226), '2023-09-21_124915': (62, 185)}


def load_base():
    registry = read(BASE / 'recordings.json')
    indices = {role: {mode: views(read(BASE / f'{mode}_{role}_coco.json'))
                      for mode in ('camera', 'sonar')} for role in ROLES}
    pairs = defaultdict(dict)
    for line in (BASE / 'pairs.jsonl').read_bytes().splitlines():
        pair = json.loads(line)
        pairs[pair['recording']][pair['aris_frame']] = pair
    return registry, indices, pairs


def scaled_box(image, annotation, width, height):
    x, y, w, h = annotation['bbox']
    return [x * width / image['width'], y * height / image['height'],
            (x + w) * width / image['width'], (y + h) * height / image['height']]


def frame_inventory(rec, record, known, indices, mapping, frame_map, reviewed):
    export, = EXTRACTED.glob(f'*/{rec}')
    raw = PROCESSED / mapping['aris_file']
    clip = PROCESSED / mapping['gopro_file']
    table = raw / f'{rec}_frames.csv'
    times = {int(row['FrameIndex']): int(row['FrameTime']) for row in rows(table)}
    onset = int(mapping['aris_onset'])
    base = times[onset]
    offset = int(mapping['gopro_offset'])
    probe = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                                               '-show_entries', 'stream=nb_frames', '-of', 'json', str(clip)]))
    count = int(probe['streams'][0]['nb_frames'])
    old_frames = sorted(known)
    find = indices[record['role']]
    anchors = {}
    for number, pair in sorted(known.items()):
        source = raw / f'{number:04}.pgm'
        with Image.open(source) as a, Image.open(BASE / pair['sonar']['file_name']) as b:
            if a.size != b.size or a.convert('L').tobytes() != b.convert('L').tobytes():
                raise ValueError(f'Sonar anchor is not from the mapped raw frame: {pair["sample"]}')
        name = pair['sample']
        anchors[number] = {'camera': scaled_box(*find['camera'][name], *CAMERA_SIZE),
                           'sonar': scaled_box(*find['sonar'][name], *SONAR_DISPLAY)}
    scene = record['scene']
    ranges = reviewed.get('ranges', [EXTENDED.get(rec, (old_frames[0], old_frames[-1]))])
    default_gap = reviewed.get('min_aris_gap', 4) if scene.endswith('flyby') else 5
    gap = reviewed.get('minimum_gap_override', default_gap)
    rejected = reviewed['rejected']
    labels = {int(file.stem): file for file in (export / 'labels').glob('*.json')}
    candidates = {}
    category = scene.split('|')[0]
    for f, timestamp in sorted(times.items()):
        sample = f'{rec}_{f:04}'
        if sample in rejected or not any(a <= f <= b for a, b in ranges):
            continue
        index = bisect_left(old_frames, f)
        if any(abs(f - prior) < gap for prior in old_frames[max(0, index - 1):index + 1]):
            continue
        sd = (timestamp - base) * 30000 // 1001000000 + offset
        if timestamp < base or not 0 <= sd < count or (frame_map and frame_map.get(f) != sd):
            continue
        source = raw / f'{f:04}.pgm'
        pure = export / 'aris_raw' / source.name
        if (not source.is_file() or not pure.is_file() or source.read_bytes() != pure.read_bytes()
                or not (export / 'gopro' / f'{f:04}.jpg').is_file()):
            continue
        left = old_frames[max(0, index - 1)]
        right = old_frames[min(index, len(old_frames) - 1)]
        weight = (f - left) / (right - left) if right > left else 0
        boxes = {mode: [round(a + (b - a) * weight) for a, b in zip(anchors[left][mode], anchors[right][mode], strict=True)]
                 for mode in ('camera', 'sonar')}
        proposal = {'sonar_display_xyxy': boxes['sonar']}
        label = labels.get(f)
        official = None
        lineage = {}
        if label:
            value = read(label)
            if not value or value.get('class') != category:
                continue
            x, y, r, b = (value[key] for key in BOX_KEYS)
            if 0 <= x < r <= CAMERA_SIZE[0] and 0 <= y < b <= CAMERA_SIZE[1]:
                official = [x, y, r, b]
            elif not rec.endswith('173615'):
                continue
            lineage = {'published_label': str(label), 'published_label_sha256': digest(label)}
        elif rec.endswith('180126') and left < f < right and right - left <= 16:
            lineage = {'camera_anchor_samples': [known[left]['sample'], known[right]['sample']]}
        else:
            continue
        if official is None:
            proposal['camera_xyxy'] = boxes['camera']
        candidates[sample] = {'sample': sample, 'recording': rec, 'role': record['role'], 'aris_frame': f,
                              'sd_frame': sd, 'aris_time_us': timestamp, 'camera_xyxy': official,
                              'aris_raw': str(source), 'aris_raw_sha256': digest(source), **lineage,
                              'sonar_anchor_samples': [known[left]['sample'], known[right]['sample']],
                              'proposal': proposal, 'review_round': 'toward_110'}
    return {'recording': rec, 'published_clip': str(clip), 'published_clip_sha256': digest(clip),
            'frame_table': str(table), 'frame_table_sha256': digest(table), 'aris_onset': onset,
            'go_pro_offset': offset, 'ranges': ranges, 'min_aris_gap': gap, 'source_slots': len(candidates),
            'candidates': candidates}


def select(candidates, gap, remaining, accepted_frames):
    allowed = []
    for sample, item in candidates.items():
        frame = item['aris_frame']
        if any(abs(frame - old) < gap for old in accepted_frames):
            continue
        if not allowed or frame - candidates[allowed[-1]]['aris_frame'] >= gap:
            allowed.append(sample)
    return spaced(allowed, min(remaining, len(allowed))) if allowed else []


def store_frames(staging, selected, clip):
    if not selected:
        return
    frames = staging / 'frames'
    cameras = decode(clip, sorted({row['sd_frame'] for row in selected}))
    for row in selected:
        camera = frames / f'{row["sample"]}-camera.png'
        sonar = frames / f'{row["sample"]}-sonar.png'
        cameras[row['sd_frame']].save(camera)
        with Image.open(row['aris_raw']) as image:
            image.convert('L').save(sonar)
            row['sonar_size'] = list(image.size)
        row['camera_png_sha256'] = digest(camera)
        row['sonar_png_sha256'] = digest(sonar)


def annotate(draw, box, offset):
    draw.rectangle(tuple(v + offset[i % 2] for i, v in enumerate(box)), outline='#a6ffa3', width=1)


def render_pages(staging, manifest, report, output, round_number):
    output.mkdir(exist_ok=True)
    page_index = {}
    for rec, item in manifest.items():
        members = item['reviewed_candidates']
        for j in range(0, len(members), PAGE_SIZE):
            page_members = members[j:j + PAGE_SIZE]
            w, h = 182, 131
            canvas = Image.new('RGB', (w * 6, h * ((len(page_members) + 5) // 6) + 22), '#243343')
            draw = ImageDraw.Draw(canvas)
            page_name = f'{round_number}-{rec[-6:]}-{j // PAGE_SIZE + 1}'
            draw.text((4, 3), page_name, fill='white')
            for i, candidate in enumerate(page_members):
                sample = candidate['sample']
                x, y = i % 6 * w, i // 6 * h + 22
                decision = report.get(sample, candidate['proposal'])
                boxes = decision if isinstance(decision, dict) else candidate['proposal']
                camera_box = boxes.get('camera_xyxy', candidate['camera_xyxy'])
                with Image.open(staging / 'frames' / f'{sample}-camera.png') as im:
                    canvas.paste(im.resize((84, 47)), (x+1, y+16))
                annotate(draw, [v * (84 / 640 if k % 2 == 0 else 47 / 360) for k, v in enumerate(camera_box)], (x+1, y+16))
                sonar_box = boxes['sonar_display_xyxy']
                a, b, c, d = sonar_box
                top, bottom = max(0, b - 17), min(192, d + 17)
                with Image.open(staging / 'frames' / f'{sample}-sonar.png') as im:
                    raw = im.resize(SONAR_DISPLAY).crop((0, top, 128, bottom))
                    canvas.paste(ImageOps.autocontrast(raw, cutoff=0.5).resize((94, 109)), (x+86, y+16))
                annotate(draw, [a*94/128,(b-top)*109/(bottom-top),c*94/128,(d-top)*109/(bottom-top)], (x+86,y+16))
                draw.text((x+2, y+1), f'{candidate["aris_frame"]:04}  {candidate["sd_frame"]}', fill='white')
                if isinstance(decision, str):
                    draw.text((x+1, y+68), decision, fill='#ffc083')
            canvas.save(output / (page_name + '.jpg'), quality=94)
            page_index[page_name] = [row['sample'] for row in page_members]
    return page_index


def prepare(staging, extensions=None):
    (staging / 'frames').mkdir(parents=True, exist_ok=bool(extensions))
    registry, indices, pairs = load_base()
    old = read(BASE / 'review/span-selection.json')
    reviewed = read(BASE / 'review/review-decisions.json')
    rejected = {s for s, d in reviewed.items() if isinstance(d, str)}
    matches = {Path(r['aris_file']).name: r for r in rows(PROCESSED / 'matches.csv')}
    archived = {rec: {a: sd for a, sd, _ in r['pairs']} for rec, r in read(FRAME_MAP)['recordings'].items()}
    targets = extensions or [rec for rec, item in registry.items() if 0 < item['selected_pairs'] < TARGET]

    def collect(rec):
        override = extensions[rec] if extensions else {}
        return frame_inventory(rec, registry[rec], pairs[rec], indices, matches[rec], archived.get(rec),
                               {**old.get(rec, {}), **override, 'rejected': rejected})

    with ThreadPoolExecutor(max_workers=6) as pool:
        data = dict(zip(targets, pool.map(collect, targets), strict=True))
    if extensions:
        earlier = read(staging / 'pool.json')
        for rec, new in data.items():
            existing = earlier[rec]
            new['candidates'] = dict(sorted({**existing['candidates'], **new['candidates']}.items()))
            new['source_slots'] = len(new['candidates'])
            new['ranges'] = [*existing['ranges'], *new['ranges']]
        data = {**earlier, **data}
        write(staging / 'topup-110-extensions.json', extensions)
    write(staging / 'pool.json', data)


def stage_round(staging, number, previous):
    data = read(staging / 'pool.json')
    registry = read(BASE / 'recordings.json')
    prior = defaultdict(list)
    for sample, decision in previous.items():
        rec, _, frame = sample.rpartition('_')
        if isinstance(decision, dict):
            prior[rec].append(int(frame))

    def extract(rec):
        source = data[rec]
        candidates = {sample: item for sample, item in source['candidates'].items() if sample not in previous}
        kept = prior[rec]
        remaining = TARGET - registry[rec]['selected_pairs'] - len(kept)
        selected = select(candidates, source['min_aris_gap'], remaining, kept) if remaining > 0 else []
        picked = [candidates[sample] for sample in selected]
        store_frames(staging, picked, Path(source['published_clip']))
        return {**{k: v for k, v in source.items() if k != 'candidates'}, 'reviewed_candidates': picked}

    with ThreadPoolExecutor(max_workers=6) as pool:
        result = dict(zip(data, pool.map(extract, data), strict=True))
    write(staging / f'round-{number}.json', result)
    index = render_pages(staging, result, {}, staging / f'previews-{number}', number)
    write(staging / f'pages-{number}.json', index)
    for rec, item in result.items():
        print(rec, registry[rec]['selected_pairs'], len(prior[rec]), len(item['reviewed_candidates']), item['source_slots'])


def assemble(staging, decisions, rounds):
    previous = read(BASE / 'review/candidates.json')
    old_decisions = read(BASE / 'review/review-decisions.json')
    output = staging / 'reviewed-sheets'
    output.mkdir(exist_ok=True)
    full = {rec: {**item, 'reviewed_candidates': list(item['reviewed_candidates'])}
            for rec, item in previous['recordings'].items()}
    reviewed = set()
    for number in range(1, rounds + 1):
        batch = read(staging / f'round-{number}.json')
        index = render_pages(staging, batch, decisions, output, number)
        reviewed.update(sample for members in index.values() for sample in members)
        for rec, item in batch.items():
            if rec in full:
                full[rec]['reviewed_candidates'].extend(item['reviewed_candidates'])
            elif item['reviewed_candidates']:
                full[rec] = item
    if reviewed != decisions.keys() or reviewed & old_decisions.keys():
        raise ValueError('Decision membership differs from reviewed images')
    registry, _, pairs = load_base()
    for known in pairs.values():
        for pair in known.values():
            sample = pair['sample']
            if sample in old_decisions:
                for mode in ('camera', 'sonar'):
                    copyfile(BASE / pair[mode]['file_name'], staging / 'frames' / f'{sample}-{mode}.png')
    counts = defaultdict(int)
    pool = read(staging / 'pool.json')
    added = defaultdict(list)
    for sample, decision in decisions.items():
        if isinstance(decision, dict):
            rec, _, suffix = sample.rpartition('_')
            counts[rec] += 1
            added[rec].append(int(suffix))
    for rec, frames in added.items():
        gap = pool[rec]['min_aris_gap']
        ordered = sorted(frames)
        if (registry[rec]['selected_pairs'] + len(frames) > TARGET
                or any(b - a < gap for a, b in zip(ordered, ordered[1:]))
                or any(abs(f - old) < gap for f in frames for old in pairs[rec])):
            raise ValueError(f'Top-up frames violate spacing or the recording target: {rec}')
    maximum = sum(item['selected_pairs'] + counts[rec] for rec, item in registry.items())
    if not 4787 < maximum < 5890:
        raise ValueError(f'Total outside the reduced dataset range: {maximum}')
    write(staging / 'candidates.json', {**previous, 'recordings': full})
    write(staging / 'review-decisions.json', {**old_decisions, **decisions})
    write(staging / 'topup-110-decisions.json', decisions)
    with (staging / 'topup-110-counts.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('recording', 'role', 'scene', 'original_aris_frames', 'parent_pairs',
                         'prior_pairs', 'added_pairs', 'final_pairs', 'short_of_110', 'status'))
        for rec, item in registry.items():
            total = item['selected_pairs'] + counts[rec]
            writer.writerow((rec, item['role'], item['scene'], item['original_aris_frames'], item['parent_pairs'],
                             item['selected_pairs'], counts[rec], total, TARGET-total,
                             item['reason'] or ('target_reached' if total == TARGET else 'time_window_or_visible_pair_limit')))
    print(maximum, dict(counts))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('staging', type=Path)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--extend', type=Path, metavar='WINDOWS')
    parser.add_argument('--round', type=int)
    parser.add_argument('--decisions', type=Path)
    parser.add_argument('--assemble', type=int, metavar='ROUNDS')
    args = parser.parse_args()
    if args.prepare:
        prepare(args.staging)
    if args.extend:
        prepare(args.staging, read(args.extend))
    if args.round:
        stage_round(args.staging, args.round, read(args.decisions) if args.decisions else {})
    if args.assemble:
        assemble(args.staging, read(args.decisions), args.assemble)
