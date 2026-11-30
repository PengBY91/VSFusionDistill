"""Freeze E1 sample membership, blind images and the two original prediction files."""

from collections import defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
import random
from zipfile import ZipFile

from PIL import Image
from pycocotools.coco import COCO

from inputs import DATA, FROZEN, OUTPUT, REVIEW, ROOT, RUN, digest, dump, read, load_frames

import sys
sys.path.insert(0, str(ROOT / 'experiment/archive/recording-camera-diagnostics'))
from diagnose import score


def select(rows):
    rows = sorted(rows, key=lambda r: int(r['sample'].rsplit('_', 1)[-1]))
    selected = []
    for third in range(3):
        chunk = rows[len(rows) * third // 3:len(rows) * (third + 1) // 3]
        chunk.sort(key=lambda r: (min(r['annotation']['bbox'][2:]), r['sample']))
        selected.extend(chunk[(2 * quartile + 1) * len(chunk) // 8] for quartile in range(4))
    assert len({r['sample'] for r in selected}) == 12
    return selected


def main():
    paths = {
        'epoch50': RUN / 'evaluation/val-teacher/predictions.json',
        'light-affine-step968': RUN / 'camera-localization-followup/affine/monitor_val_actual_raw_epoch002/predictions.json',
    }
    weight_paths = {
        'epoch50': RUN / 'camera-diagnostics/source/raw_epoch_50.pth',
        'light-affine-step968': RUN / 'camera-localization-followup/affine/raw.pth',
    }
    gt_path = DATA / 'camera-val-coco.json'
    gt = COCO(str(gt_path))
    base_meta = read(paths['epoch50'].with_name('metrics.json'))
    affine_meta = read(weight_paths['light-affine-step968'].with_name('status.json'))
    assert digest(gt_path) == affine_meta['val_gt_sha256']
    assert base_meta['dataset_sha256'] == affine_meta['dataset_sha256']
    assert digest(weight_paths['epoch50']) == base_meta['source_raw_sha256'] == affine_meta['initial_raw_sha256']
    assert digest(weight_paths['light-affine-step968']) == affine_meta['raw_sha256']
    assert affine_meta['status'] == 'completed' and affine_meta['steps'] == 968
    baseline = score(gt, read(paths['epoch50']))
    assert abs(baseline['pooled']['mAP'] - base_meta['pooled']['mAP']) < 1e-12
    affine = score(gt, read(paths['light-affine-step968']))
    assert abs(affine['pooled']['mAP'] - read(paths['light-affine-step968'].with_name('metrics.json'))['pooled']['mAP']) < 1e-12
    manifest = read(FROZEN / 'recordings.json')
    verification = read(FROZEN / 'verification.json')
    repeats = {frozenset(pair) for pair in verification['repeated_or_duplicate_recording_links']}
    items, strata = [], []
    for role in ('train', 'val'):
        groups = defaultdict(lambda: defaultdict(list))
        for row in load_frames(role):
            provenance = manifest[row['recording']]
            if (role == 'val' or row['scene'].endswith('|standard|L_to_R')) and (
                    not provenance['source_inferred'] and not provenance['original_research_held_out']):
                groups[row['annotation']['category_id']][row['recording']].append(row)
        for cat, by_recording in sorted(groups.items()):
            eligible = [r for r, rows in by_recording.items() if len(rows) >= 12]
            if role == 'val':
                metrics = baseline['per_recording']
                eligible.sort(key=lambda r: (metrics[r]['AP95'], metrics[r]['AP90'], r))
                chosen = [eligible[0], eligible[-1]]
                if cat == 3:
                    priority, = [r for r in eligible if r.endswith('_120912')]
                    choice = eligible[-1] if priority in eligible[:2] else eligible[0]
                    chosen = [priority, choice]
            else:
                eligible.sort(key=lambda r: (-len(by_recording[r]), r))
                first = eligible[0]
                second = next(r for r in eligible[1:] if frozenset((first, r)) not in repeats)
                chosen = [first, second]
            strata.append(dict(role=role, category_id=cat, chosen=chosen, candidates=[
                dict(recording=r, frames=len(by_recording[r]),
                     **({k: metrics[r][k] for k in ('AP95', 'AP90')} if role == 'val' else {}))
                for r in eligible]))
            for rec in chosen:
                items.extend(dict(role=role, **r) for r in select(by_recording[rec]))
    assert len(items) == len({r['sample'] for r in items}) == 144
    assert len({r['camera_pixel_sha256'] for r in items}) == len(items)
    random.Random(20261126).shuffle(items)
    blind_ids = [f'{i:03}' for i in range(1, len(items) + 1)]
    members = {}
    with ZipFile(REVIEW / 'E1-blind-review.zip', 'w') as packet:
        html = (Path(__file__).with_name('review.html')).read_text(encoding='utf-8')
        packet.writestr('review.html', html)
        for code, row in zip(blind_ids, items):
            source = DATA / row['file_name']
            assert digest(source) == row['camera_file_sha256']
            content = BytesIO()
            with Image.open(source) as image:
                assert image.size == (640, 360)
                assert sha256(image.tobytes()).hexdigest() == row['camera_pixel_sha256']
                Image.frombytes('RGB', image.size, image.convert('RGB').tobytes()).save(content, 'PNG')
            packet.writestr(f'images/{code}.png', content.getvalue())
            members[code] = dict(row, blind_png_sha256=sha256(content.getvalue()).hexdigest())

    inputs = {}
    val_ids = {r['id'] for r in items if r['role'] == 'val'}
    for name, path in paths.items():
        dest = OUTPUT / f'E1-{name}-predictions.json'
        dump(dest, [p for p in read(path) if p['image_id'] in val_ids])
        inputs[name] = dict(source=path.relative_to(ROOT).as_posix(), source_sha256=digest(path),
                            raw_sha256=digest(weight_paths[name]), subset_sha256=digest(dest))
    dump(OUTPUT / 'E1-freeze.json', dict(
        packet_sha256=digest(REVIEW / 'E1-blind-review.zip'), original_val_gt_sha256=digest(gt_path),
        original_train_gt_sha256=digest(DATA / 'camera-train-coco.json'),
        strata=strata, predictions=inputs, members=members))


if __name__ == '__main__':
    main()
