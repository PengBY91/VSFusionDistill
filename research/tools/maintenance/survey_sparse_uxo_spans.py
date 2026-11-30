"""Render the mapped recording spans and stage a second pass within reviewed spans."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfile
import json
import subprocess

from PIL import Image, ImageDraw

from build_equal_recording_pairs import PARENT, ROLES, read, spaced, write
from review_sparse_uxo_pairs import FRAME_MAP, PROCESSED, decode, render, rows, stage_recording


BASE = PARENT / 'coverage-first-pairs'


def audit_recording(rec, path, record):
    clip = Path(record['published_clip'])
    probe = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                                     '-show_entries', 'stream=nb_frames', '-of', 'json', str(clip)])
    count = int(json.loads(probe)['streams'][0]['nb_frames'])
    frame_table = Path(record['frame_table'])
    raw_folder = frame_table.parent
    times = {int(row['FrameIndex']): int(row['FrameTime']) for row in rows(frame_table)}
    onset = times[record['aris_onset']]
    offset = record['go_pro_offset']
    mapped = {}
    for frame, timestamp in times.items():
        sd = (timestamp - onset) * 30000 // 1001000000 + offset
        if timestamp >= onset and 0 <= sd < count and (raw_folder / f'{frame:04}.pgm').is_file():
            mapped[f'{rec}_{frame:04}'] = (frame, sd, timestamp)
    sample = [mapped[s] for s in spaced(list(mapped), min(36, len(mapped)))]
    images = decode(clip, sorted({sd for _, sd, _ in sample}))
    width, height = 173, 130
    page = Image.new('RGB', (width * 6, height * 6 + 23), '#223040')
    draw = ImageDraw.Draw(page)
    draw.text((5, 4), f'{rec}  ARIS / GoPro overlap   {len(mapped)} frames   {sample[0][0]} to {sample[-1][0]}', fill='white')
    for i, (frame, sd, timestamp) in enumerate(sample):
        x, y = i % 6 * width, i // 6 * height + 23
        draw.text((x + 3, y + 2), f'{frame:04} / {(timestamp - onset) / 1e6:04.1f}s', fill='white')
        page.paste(images[sd].resize((104, 59)), (x + 3, y + 23))
        with Image.open(raw_folder / f'{frame:04}.pgm') as sonar:
            page.paste(sonar.resize((60, 98)), (x + 110, y + 23))
    page.save(path / f'{rec}.jpg', quality=92)
    return {'mapped_frames': len(mapped), 'first_aris_frame': sample[0][0], 'last_aris_frame': sample[-1][0],
            'surveyed': [{'aris': f, 'sd': s, 'seconds_from_onset': round((t - onset) / 1e6, 3)} for f, s, t in sample]}


def survey(staging):
    destination = staging / 'spans'
    destination.mkdir(parents=True, exist_ok=False)
    prior = read(BASE / 'review/candidates.json')['recordings']
    with ThreadPoolExecutor(max_workers=5) as pool:
        result = dict(zip(prior, pool.map(lambda rec: audit_recording(rec, destination, prior[rec]), prior), strict=True))
    write(staging / 'span-survey.json', result)


def topup(staging, selection):
    folder = staging / 'frames'
    folder.mkdir(exist_ok=False)
    prior = read(BASE / 'review/candidates.json')
    records = read(PARENT / 'recordings.json')
    prior_reviewed = {c['sample'] for r in prior['recordings'].values() for c in r['reviewed_candidates']}
    existing = prior_reviewed | {sample for role in ROLES for sample in (PARENT / f'{role}.txt').read_text().splitlines()}
    mapping = {Path(row['aris_file']).name: row for row in rows(PROCESSED / 'matches.csv')}
    published_map = {rec: {a: s for a, s, _ in item['pairs']} for rec, item in read(FRAME_MAP)['recordings'].items()}

    def extract(rec):
        spec = selection[rec]
        return stage_recording(rec, records[rec], existing, mapping[rec], published_map.get(rec), folder,
                               frame_ranges=spec['ranges'], limit=spec['limit'], min_gap=spec['min_aris_gap'])

    with ThreadPoolExecutor(max_workers=5) as pool:
        by_record = dict(zip(selection, pool.map(extract, selection), strict=True))
    inventory = {**prior, 'recordings': by_record}
    write(staging / 'candidates.json', inventory)
    render(staging, inventory)
    for rec, data in by_record.items():
        print(rec, data['pair_candidates'], len(data['reviewed_candidates']))


def assemble(staging, decisions_path):
    inventory = read(staging / 'candidates.json')
    prior = read(BASE / 'review/candidates.json')
    decisions = read(decisions_path)
    initial_decisions = read(BASE / 'review/review-decisions.json')
    if decisions.keys() & initial_decisions.keys():
        raise ValueError('A second pass decision repeats an initial review sample')
    proof = {p['sample']: p for line in (BASE / 'pairs.jsonl').read_bytes().splitlines()
             if (p := json.loads(line))['new_pair']}
    sheets = staging / 'reviewed-sheets'
    for rec, data in inventory['recordings'].items():
        reviewed = data['reviewed_candidates']
        for first in range(0, len(reviewed), 12):
            render(staging, {'recordings': {f'{rec}-{first // 12 + 1}': {
                **data, 'reviewed_candidates': reviewed[first:first + 12]}}}, decisions, sheets)
        old = prior['recordings'][rec]
        for candidate in old['reviewed_candidates']:
            sample = candidate['sample']
            if isinstance(initial_decisions[sample], dict):
                for mode in ('camera', 'sonar'):
                    copyfile(BASE / proof[sample][mode]['file_name'], staging / 'frames' / f'{sample}-{mode}.png')
        if reviewed:
            copyfile(BASE / 'review/sheets' / f'{rec}.jpg', sheets / f'{rec}-initial.jpg')
        data['reviewed_candidates'] = sorted([*old['reviewed_candidates'],
            *[dict(row, review_round='span_topup') for row in reviewed]], key=lambda row: row['aris_frame'])
    write(staging / 'span-topup-decisions.json', decisions)
    write(staging / 'candidates.json', inventory)
    write(staging / 'review-decisions.json', {**initial_decisions, **decisions})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('staging', type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--selection', type=Path)
    action.add_argument('--assemble', type=Path, metavar='DECISIONS')
    args = parser.parse_args()
    if args.selection:
        topup(args.staging, read(args.selection))
    elif args.assemble:
        assemble(args.staging, args.assemble)
    else:
        survey(args.staging)
