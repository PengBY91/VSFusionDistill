"""Stage source-mapped UXO pairs for visual review and render review overlays."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import subprocess

from PIL import Image, ImageDraw

from build_equal_recording_pairs import PARENT, ROLES, digest, frame_number, read, spaced, write


PROCESSED = Path('D:/pby/data_processed')
EXTRACTED = Path('D:/pby/uxo-full/extracted/recordings')
FRAME_MAP = PARENT.parent / 'bomb-val-test-swap-4787/pairs/unused-videos/published-frame-map.json'
CAMERA_SIZE = (640, 360)
SONAR_DISPLAY = (128, 192)
BOX_KEYS = ('x_min', 'y_min', 'x_max', 'y_max')


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def decode(clip, indices):
    selection = '+'.join(f'eq(n\\,{i})' for i in indices)
    cmd = ['ffmpeg', '-v', 'error', '-threads', '2', '-i', str(clip), '-an',
           '-vf', f'select={selection}', '-fps_mode', 'passthrough', '-frames:v', str(len(indices)),
           '-pix_fmt', 'rgb24', '-threads', '1', '-f', 'rawvideo', '-']
    raw = subprocess.check_output(cmd)
    size = CAMERA_SIZE[0] * CAMERA_SIZE[1] * 3
    if len(raw) != size * len(indices):
        raise ValueError(f'Unexpected SD output size for {clip}: {len(raw)} bytes')
    return {i: Image.frombytes('RGB', CAMERA_SIZE, raw[j * size:(j + 1) * size])
            for j, i in enumerate(indices)}


def stage_recording(rec, info, existing, mapping, published_map, folder, *, limit=12, frame_ranges=(), min_gap=0):
    original, = EXTRACTED.glob(f'*/{rec}')
    source = PROCESSED / mapping['aris_file']
    clip = PROCESSED / mapping['gopro_file']
    frame_table = source / f'{rec}_frames.csv'
    times = {int(row['FrameIndex']): int(row['FrameTime']) for row in rows(frame_table)}
    onset_time = times[int(mapping['aris_onset'])]
    offset = int(mapping['gopro_offset'])
    label_paths = sorted((original / 'labels').glob('*.json'))
    prior_frames = [int(sample.rsplit('_', 1)[1]) for sample in existing if sample.startswith(rec + '_')]
    candidates = {}
    for path in label_paths:
        frame = int(path.stem)
        sample = f'{rec}_{frame:04}'
        if frame_ranges and not any(first <= frame <= last for first, last in frame_ranges):
            continue
        if min_gap and any(abs(frame - prior) < min_gap for prior in prior_frames):
            continue
        if sample in existing or frame not in times or not (original / 'gopro' / f'{frame:04}.jpg').is_file():
            continue
        label = read(path)
        if not label or label.get('class') != info['scene'].split('|')[0]:
            continue
        x, y, right, bottom = (label[k] for k in BOX_KEYS)
        box_valid = 0 <= x < right <= CAMERA_SIZE[0] and 0 <= y < bottom <= CAMERA_SIZE[1]
        if not box_valid and rec != '2023-09-20_173615':
            continue
        sd = (times[frame] - onset_time) * 30000 // 1001000000 + offset
        if times[frame] < onset_time or sd < 0 or (published_map and published_map.get(frame) != sd):
            continue
        raw = source / f'{frame:04}.pgm'
        reference = original / 'aris_raw' / raw.name
        if not raw.is_file() or not reference.is_file() or raw.read_bytes() != reference.read_bytes():
            continue
        candidates[sample] = {'sample': sample, 'recording': rec, 'role': info['role'],
                              'aris_frame': frame, 'sd_frame': sd, 'aris_time_us': times[frame],
                              'camera_xyxy': [x, y, right, bottom] if box_valid else None,
                              **({'published_camera_xyxy': [x, y, right, bottom]} if not box_valid else {}),
                              'published_label': str(path),
                              'published_label_sha256': digest(path), 'aris_raw': str(raw),
                              'aris_raw_sha256': digest(raw)}
    if min_gap:
        pending = {s: min((abs(frame_number(s) - p) for p in prior_frames), default=len(times)) for s in candidates}
        sample_ids = []
        while pending and len(sample_ids) < limit:
            best = max(pending, key=lambda sample: (pending[sample], -frame_number(sample)))
            if pending.pop(best) < min_gap:
                break
            sample_ids.append(best)
            pending = {s: min(d, abs(frame_number(s) - frame_number(best))) for s, d in pending.items()}
        sample_ids.sort(key=frame_number)
    else:
        sample_ids = spaced(list(candidates), min(limit, len(candidates))) if candidates else []
    picked = [candidates[sample] for sample in sample_ids]
    cameras = decode(clip, sorted({row['sd_frame'] for row in picked})) if picked else {}
    for row in picked:
        sample = row['sample']
        camera = folder / f'{sample}-camera.png'
        sonar = folder / f'{sample}-sonar.png'
        cameras[row['sd_frame']].save(camera)
        with Image.open(row['aris_raw']) as image:
            image.convert('L').save(sonar)
            row['sonar_size'] = list(image.size)
        row['camera_png_sha256'] = digest(camera)
        row['sonar_png_sha256'] = digest(sonar)
    return {'recording': rec, 'pair_candidates': len(candidates), 'published_clip': str(clip),
            'published_clip_sha256': digest(clip), 'frame_table': str(frame_table),
            'frame_table_sha256': digest(frame_table), 'aris_onset': int(mapping['aris_onset']),
            'go_pro_offset': offset, 'checked_against_archived_frame_map': bool(published_map),
            'reviewed_candidates': picked}


def render(staging, inventory, decisions=None, destination=None):
    destination = destination or staging / 'sheets'
    destination.mkdir(exist_ok=True, parents=True)
    for rec, item in inventory['recordings'].items():
        candidates = item['reviewed_candidates']
        if not candidates:
            continue
        width, height = 311, 217
        sheet = Image.new('RGB', (width * 4, height * ((len(candidates) + 3) // 4)), '#202934')
        draw = ImageDraw.Draw(sheet)
        for i, row in enumerate(candidates):
            sample = row['sample']
            x, y = i % 4 * width, i // 4 * height
            camera_x, sonar_x, top = x + 4, x + 168, y + 20
            with Image.open(staging / 'frames' / f'{sample}-camera.png') as im:
                sheet.paste(im.resize((160, 90)), (camera_x, top))
            with Image.open(staging / 'frames' / f'{sample}-sonar.png') as im:
                sheet.paste(im.resize(SONAR_DISPLAY), (sonar_x, top))
            coords = row['camera_xyxy']
            if decisions and isinstance(decisions[sample], dict):
                coords = decisions[sample].get('camera_xyxy', coords)
            if coords is not None:
                cx, cy, right, bottom = coords
                draw.rectangle((camera_x + cx / 4, top + cy / 4, camera_x + right / 4, top + bottom / 4),
                               outline='#7dffa8', width=1)
            for tick in range(0, 128, 16):
                draw.line((sonar_x + tick, top - 4, sonar_x + tick, top - 1), fill='#b7c8d8')
            for tick in range(0, 192, 16):
                draw.text((sonar_x - 26, top + tick - 5), str(tick), fill='#b7c8d8')
            label = f'{rec[-6:]}   {row["aris_frame"]:04}   SD {row["sd_frame"]}'
            draw.text((x + 5, y + 2), label, fill='white')
            if decisions:
                decision = decisions[sample]
                if isinstance(decision, str):
                    draw.text((camera_x, top + 101), decision, fill='#ffba87')
                else:
                    left, upper, right, lower = decision['sonar_display_xyxy']
                    draw.rectangle((sonar_x + left, top + upper, sonar_x + right - 1, top + lower - 1),
                                   outline='#ffc169', width=1)
        sheet.save(destination / f'{rec}.jpg', quality=94)


def stage(staging):
    (staging / 'frames').mkdir(parents=True, exist_ok=False)
    parent = read(PARENT / 'recordings.json')
    existing = {sample for role in ROLES for sample in (PARENT / f'{role}.txt').read_text().splitlines()}
    mapping_path = PROCESSED / 'matches.csv'
    mapping = {Path(row['aris_file']).name: row for row in rows(mapping_path)}
    published_map = {rec: {aris: sd for aris, sd, _ in item['pairs']}
                     for rec, item in read(FRAME_MAP)['recordings'].items()}
    targets = [rec for rec, row in parent.items() if row['pairs'] < 40 and not row['source_inferred']]

    def extract(rec):
        return stage_recording(rec, parent[rec], existing, mapping[rec], published_map.get(rec), staging / 'frames')

    with ThreadPoolExecutor(max_workers=5) as pool:
        results = dict(zip(targets, pool.map(extract, targets), strict=True))
    inventory = {'matches_csv_sha256': digest(mapping_path), 'archived_frame_map_sha256': digest(FRAME_MAP),
                 'sonar_display_size': list(SONAR_DISPLAY), 'recordings': results}
    write(staging / 'candidates.json', inventory)
    render(staging, inventory)
    for rec, result in results.items():
        print(rec, parent[rec]['pairs'], result['pair_candidates'], len(result['reviewed_candidates']))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('staging', type=Path)
    parser.add_argument('--decisions', type=Path)
    args = parser.parse_args()
    stage(args.staging)
    if args.decisions:
        decisions = read(args.decisions)
        inventory = read(args.staging / 'candidates.json')
        write(args.staging / 'review-decisions.json', decisions)
        render(args.staging, inventory, decisions, args.staging / 'reviewed-sheets')
