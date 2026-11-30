"""Replace 300 frames while preserving paired recording quotas and fixed Val."""

from argparse import ArgumentParser
from bisect import bisect_right
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from shutil import copyfile

from PIL import Image, ImageChops, ImageStat

from audit_new_source_pairs import FPS, SIZE, csv_rows, decode
from inputs import DATA, ROOT, digest, dump, load_frames, read
from prepare_camera_first_distribution import allocate


def evenly(values, count):
    return [values[(2*i+1)*len(values)//(2*count)] for i in range(count)]


def eligible_frames(items, sonar, times, onset, offset):
    anchors = sorted(sonar)
    eligible = []
    for item in items:
        frame = item['aris_frame']
        j = bisect_right(anchors, frame)
        if j == 0 or j == len(anchors) or anchors[j-1] == frame:
            continue
        left, right = anchors[j-1], anchors[j]
        span = times[right]-times[left]
        if right-left > 12 or span > 800_000:
            continue
        time = times[frame]
        assert time == item['aris_time_us'] and onset == item['aris_onset_time_us']
        assert int((time-onset)*FPS/1_000_000)+offset == item['sd_index']
        weight = (time-times[left])/span
        box = [a+(b-a)*weight for a, b in zip(sonar[left], sonar[right])]
        eligible.append((item, left, right, box))
    return sorted(eligible, key=lambda row: row[0]['aris_frame'])


def extract(rows, count, clip, source, native_root, image_hashes):
    accepted = []
    for item, left, right, interpolated in rows:
        label = native_root/item['label_copy']
        box = read(label)
        assert digest(label) == item['original_label_sha256_before']
        assert box['class'] == item['category']
        x, y, right_x, bottom_y = [box[k] for k in ('x_min', 'y_min', 'x_max', 'y_max')]
        if 0 <= x < right_x <= SIZE[0] and 0 <= y < bottom_y <= SIZE[1]:
            accepted.append((item, left, right, interpolated, [x, y, right_x-x, bottom_y-y]))
    trial = evenly(accepted, min(2*count, len(accepted)))
    decoded = decode(clip, sorted({item['sd_index'] for item, *_ in trial}))
    accepted = []
    for item, left, right, sonar_box, camera_box in trial:
        camera = decoded[item['sd_index']]
        with Image.open(native_root/item['reference_sd']) as ref:
            mae = sum(ImageStat.Stat(ImageChops.difference(camera, ref.convert('RGB'))).mean)/3
        raw_name = f"{item['aris_frame']:04}.pgm"
        raw = source/raw_name
        raw_sha = digest(raw)
        release = Path(item['original_image']).parents[1]/'aris_raw'/raw_name
        if mae > 2 or raw_sha != digest(release):
            continue
        with Image.open(raw) as frame:
            sonar = frame.convert('L')
        pixel_hash = {side: sha256(im.tobytes()).hexdigest()
                      for side, im in (('camera', camera), ('sonar', sonar))}
        if any(h in image_hashes[side] for side, h in pixel_hash.items()):
            continue
        for side, h in pixel_hash.items():
            image_hashes[side].add(h)
        accepted.append(dict(sample=item['sample'], camera=camera, sonar=sonar,
            camera_box=camera_box, sonar_box=sonar_box, aris_frame=item['aris_frame'],
            aris_time_us=item['aris_time_us'], sd_index=item['sd_index'],
            camera_reference_mae=mae, aris_raw_sha256=raw_sha, camera_label_sha256=item['original_label_sha256_before'],
            sonar_interpolation_anchors=[left, right], pixel_sha256=pixel_hash))
    if len(accepted) < count:
        raise ValueError(f'{clip.name}: {len(accepted)} of {count} required pairs passed extraction')
    return evenly(accepted, count)


def emit(output, baseline, manifest, replacements):
    output.mkdir(parents=True, exist_ok=False)
    extra_camera = {}
    for side in ('camera', 'sonar'):
        (output/side).mkdir()
        coco = read(baseline/f'{side}-train-coco.json')
        ims = {i['sample']: i for i in coco['images']}
        anns = {a['image_id']: a for a in coco['annotations']}
        dataset = read(baseline/f'{side}-train-dataset.json')
        for row in dataset:
            old_sample = row['sample_id']
            if old_sample not in replacements:
                continue
            new = replacements[old_sample]
            name = f"{side}/{new['sample']}.png"
            pic = new[side]
            pic.save(output/name)
            box = new[f'{side}_box']
            im = ims[old_sample]
            im.update(sample=new['sample'], file_name=name, width=pic.width, height=pic.height,
                      annotation_lineage='published_sd_box' if side == 'camera' else 'training_only_temporal_interpolation')
            anns[im['id']].update(bbox=box, area=box[2]*box[3])
            h = digest(output/name)
            row.update(sample_id=new['sample'], width=pic.width, height=pic.height,
                       source_image_sha256=h, **{f'fp_{side}': name, f'boxes_{side}': [box]})
            if side == 'camera':
                extra_camera[name] = h
        dump(output/f'{side}-train-coco.json', coco)
        dump(output/f'{side}-train-dataset.json', dataset)
        for kind in ('coco', 'dataset'):
            name = f'{side}-val-{kind}.json'
            copyfile(baseline/name, output/name)
    manifest['membership']['train'] = [replacements[s]['sample'] if s in replacements else s
                                       for s in manifest['membership']['train']]
    for old, new in replacements.items():
        del manifest['original_label_sha256'][old]
        manifest['original_label_sha256'][new['sample']] = new['camera_label_sha256']
    manifest.update(protocol='reextracted_frames_recording_holdout',
        files={p.name: digest(p) for p in sorted(output.glob('*.json'))},
        extra_camera_files=extra_camera, prior_manifest_sha256=digest(baseline/'manifest.json'),
        substitutions={old: {k: v for k, v in new.items() if k not in ('camera', 'sonar')}
                       for old, new in replacements.items()})
    dump(output/'manifest.json', manifest)


def run(output, processed):
    review = ROOT/'DataSet/reviews'
    native_root = ROOT/'DataSet/sources/camera_temporal_all'
    baseline = review/'camera-first-paired-matched'
    manifest = read(baseline/'manifest.json')
    short = read(review/'camera-first-new-source-pairs/sonar-brackets.json')['scores']['12']
    pool = defaultdict(list)
    originals = [x for role in ('train', 'val') for x in load_frames(role)]
    frozen = {x['sample'] for x in originals}
    hashes = {side: {x[f'{side}_pixel_sha256'] for x in originals} for side in ('camera', 'sonar')}
    for item in read(native_root/'manifest-resolved.json')['items']:
        if item['sample'] not in frozen and item.get('label_copy') and item.get('reference_sd'):
            pool[item['recording']].append(item)
    mapping = {Path(row['aris_file']).name: row
               for row in csv_rows(ROOT/'related_work/uxo/sd-fhd-trace/matches.csv')}
    old_samples = defaultdict(list)
    for row in read(baseline/'camera-train-dataset.json'):
        old_samples[row['recording']].append(row['sample_id'])
    boxes = defaultdict(dict)
    coco = read(DATA/'sonar-train-coco.json')
    ann = {a['image_id']: a['bbox'] for a in coco['annotations']}
    for img in coco['images']:
        boxes[img['recording']][int(img['sample'].rsplit('_', 1)[-1])] = ann[img['id']]

    replacements = {}
    for cat, result in short.items():
        capacity, inputs = {}, {}
        assert result['training_proposal_eligible']
        for rec, stats in result['by_recording'].items():
            if rec not in old_samples or stats['n'] < 25 or stats['IoU_ge_75'] < .95:
                continue
            mapping_row = mapping[rec]
            source = processed/mapping_row['aris_file']
            times = {int(row['FrameIndex']): int(row['FrameTime'])
                     for row in csv_rows(source/f'{rec}_frames.csv')}
            pairs = eligible_frames(pool[rec], boxes[rec], times, times[int(mapping_row['aris_onset'])],
                                    int(mapping_row['gopro_offset']))
            capacity[rec] = min(len(old_samples[rec]), len(pairs))
            inputs[rec] = (pairs, processed/mapping_row['gopro_file'], source)
        for rec, count in allocate(capacity, 100).items():
            if count == 0:
                continue
            rows, clip, source = inputs[rec]
            new = extract(rows, count, clip, source, native_root, hashes)
            old = evenly(sorted(old_samples[rec]), count)
            replacements.update({k: dict(v, recording=rec, category=int(cat),
                                 published_clip=mapping[rec]['gopro_file']) for k, v in zip(old, new)})
    assert Counter(row['category'] for row in replacements.values()) == {1: 100, 2: 100, 3: 100}
    assert len({r['sample'] for r in replacements.values()}) == 300
    emit(output, baseline, manifest, replacements)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--processed', type=Path, default=Path('D:/pby/data_processed'))
    args = parser.parse_args()
    run(args.output, args.processed)
