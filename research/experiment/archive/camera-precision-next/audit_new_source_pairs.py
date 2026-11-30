"""Inventory published camera-labeled frames and re-extract paired controls."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
import csv
import subprocess

from PIL import Image, ImageChops, ImageDraw, ImageStat

from inputs import DATA, ROOT, digest, dump, load_frames, read


SIZE = (640, 360)
FPS = Fraction(30000, 1001)


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def decode(clip, indices):
    frames = {}
    for start in range(0, len(indices), 40):
        frames.update(decode_batch(clip, indices[start:start+40]))
    return frames


def decode_batch(clip, indices):
    selection = '+'.join(f'eq(n\\,{i})' for i in indices)
    cmd = ['ffmpeg', '-v', 'error', '-threads', '2', '-i', str(clip), '-an',
           '-vf', f'select={selection}', '-fps_mode', 'passthrough', '-frames:v', str(len(indices)),
           '-pix_fmt', 'rgb24', '-threads', '1', '-f', 'rawvideo', '-']
    raw = subprocess.check_output(cmd)
    size = SIZE[0]*SIZE[1]*3
    if len(raw) != size*len(indices):
        raise ValueError(f'Expected {len(indices)} native SD frames, found {len(raw)//size}')
    return {i: Image.frombytes('RGB', SIZE, raw[j*size:(j+1)*size])
            for j, i in enumerate(indices)}


def run(output, processed):
    review = ROOT/'DataSet/reviews'
    native_root = ROOT/'DataSet/sources/camera_temporal_all'
    reference = read(review/'camera-first-paired-1800/manifest.json')
    recordings = {row['recording'] for row in load_frames('train')}
    recordings -= reference['exclusion_by_recording'].keys()
    trainval = read(DATA/'trainval-members.json')
    frozen = {item['sample'] for role in ('train', 'val') for item in trainval[role]}
    existing = read(review/'recording-repartition-camera-teacher/sonar-added-coco.json')
    boxes = {ann['image_id']: ann for ann in existing['annotations']}
    recovered = {image['sample']: (image, boxes[image['id']]) for image in existing['images']}
    mapping_file = ROOT/'related_work/uxo/sd-fhd-trace/matches.csv'
    mapping = {Path(row['aris_file']).name: row for row in csv_rows(mapping_file)}
    source = read(native_root/'manifest-resolved.json')
    pool = defaultdict(list)
    for item in source['items']:
        rec, sample = item['recording'], item['sample']
        if rec in recordings and sample not in frozen and item.get('label_copy') and item.get('reference_sd'):
            pool[rec].append(item)

    output.mkdir(parents=True, exist_ok=False)
    (output/'camera').mkdir()
    (output/'sonar').mkdir()
    detail, members, examples = {}, [], []
    counts = Counter()
    for rec, items in sorted(pool.items()):
        row = mapping[rec]
        source_dir = processed/row['aris_file']
        times = {int(x['FrameIndex']): int(x['FrameTime'])
                 for x in csv_rows(source_dir/f'{rec}_frames.csv')}
        start = times[int(row['aris_onset'])]
        eligible = []
        for item in items:
            frame = item['aris_frame']
            time = times.get(frame)
            if time != item.get('aris_time_us') or start != item.get('aris_onset_time_us'):
                counts['time_mismatch'] += 1
                continue
            index = int((time-start)*FPS/1_000_000)+int(row['gopro_offset'])
            if index != item.get('sd_index') or index < 0:
                counts['index_mismatch'] += 1
                continue
            if not (source_dir/f'{frame:04}.pgm').is_file() or not (native_root/item['reference_sd']).is_file():
                counts['missing_source'] += 1
                continue
            eligible.append(item)

        ordered = sorted(eligible, key=lambda i: i['aris_time_us'])
        n = min(3, len(ordered))
        picked = {i['sample']: i for i in [ordered[(2*j+1)*len(ordered)//(2*n)] for j in range(n)]}
        picked.update({item['sample']: item for item in ordered if item['sample'] in recovered})
        detail[rec] = dict(category=items[0]['category'], archived_unselected=len(items),
                           mapped_and_files_present=len(eligible), redecoded=len(picked), accepted=0)
        if not picked:
            continue
        clip = processed/row['gopro_file']
        decoded = decode(clip, sorted({i['sd_index'] for i in picked.values()}))
        for sample, item in picked.items():
            frame = item['aris_frame']
            camera = decoded[item['sd_index']]
            reference_image = Image.open(native_root/item['reference_sd']).convert('RGB')
            error = sum(ImageStat.Stat(ImageChops.difference(camera, reference_image)).mean)/3
            raw = source_dir/f'{frame:04}.pgm'
            export_raw = Path(item['original_image']).parents[1]/'aris_raw'/f'{frame:04}.pgm'
            raw_sha = digest(raw)
            raw_matches = export_raw.is_file() and digest(export_raw) == raw_sha
            label_file = native_root/item['label_copy']
            label = read(label_file)
            label_sha = digest(label_file)
            assert label_sha == item['original_label_sha256_before'] and label['class'] == item['category']
            x, y, right, bottom = (label[k] for k in ('x_min', 'y_min', 'x_max', 'y_max'))
            valid_box = 0 <= x < right <= SIZE[0] and 0 <= y < bottom <= SIZE[1]
            accepted = error <= 2 and raw_matches and valid_box
            result = dict(sample=sample, recording=rec, aris_frame=frame, aris_time_us=item['aris_time_us'],
                          sd_index=item['sd_index'], published_clip=row['gopro_file'],
                          camera_reference_mae=round(error, 5), aris_export_exact=raw_matches,
                          aris_source_sha256=raw_sha, camera_native_label_sha256=label_sha,
                          camera_published_box=label, passed=accepted)
            examples.append(result)
            if not accepted:
                counts['sample_rejected'] += 1
                continue
            detail[rec]['accepted'] += 1
            camera_path = output/'camera'/f'{sample}.png'
            camera.save(camera_path)
            sonar_path = output/'sonar'/f'{sample}.png'
            with Image.open(raw) as sonar:
                sonar.convert('L').save(sonar_path)
            result.update(camera_sha256=digest(camera_path), sonar_sha256=digest(sonar_path))
            # Only an already reviewed box can be reused, and only on identical raw pixels.
            if sample in recovered:
                old_image, old_ann = recovered[sample]
                old = ROOT/old_image['file_name']
                with Image.open(sonar_path) as current, Image.open(old) as prior:
                    if current.size == prior.size and current.tobytes() == prior.convert('L').tobytes():
                        result['sonar_existing_review_box_xywh'] = old_ann['bbox']
            members.append(result)
    for first in range(0, len(members), 12):
        page = Image.new('RGB', (960, 4*220), '#111827')
        draw = ImageDraw.Draw(page)
        for pos, item in enumerate(members[first:first+12]):
            x, y = pos%3*320, pos//3*220
            sample = item['sample']
            draw.text((x+8, y+5), sample, fill='white')
            with Image.open(output/'camera'/f'{sample}.png') as camera, Image.open(output/'sonar'/f'{sample}.png') as sonar:
                page.paste(camera.resize((228, 128)), (x+8, y+26))
                page.paste(sonar.convert('RGB').resize((66, 170)), (x+246, y+26))
        page.save(output/f'pairs-{1+first//12:02}.jpg', quality=90)
    dump(output/'inventory.json', dict(source_mapping_sha256=digest(mapping_file),
         records=detail, exclusion_counts=counts, examples=examples, test_content_read=False))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--processed', type=Path, default=Path('D:/pby/data_processed'))
    args = parser.parse_args()
    run(args.output, args.processed)
