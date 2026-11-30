"""Locate frozen camera Train/Val inputs and recover their source fingerprints."""

from hashlib import sha256
from pathlib import Path
import json


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / 'runs/recording-repartition-5890'
DATA = RUN / 'data'
OUTPUT = RUN / 'camera-precision-next'
FROZEN = ROOT / 'DataSet/paired_scene_coverage_compact/recording-repartition'
REVIEW = ROOT / 'DataSet/reviews/camera-precision-e1'


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    hash = sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            hash.update(block)
    return hash.hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
                    encoding='utf-8')


def load_frames(role):
    assert role in ('train', 'val')
    frozen_path = FROZEN / f'camera_{role}_coco.json'
    verification = read(FROZEN / 'verification.json')
    assert digest(frozen_path) == verification['file_sha256'][frozen_path.name]
    original = read(frozen_path)
    coco = read(DATA / f'camera-{role}-coco.json')
    sonar = read(FROZEN / f'sonar_{role}_coco.json')
    original_images = {r['sample']: r for r in original['images']}
    sonar_images = {r['sample']: r for r in sonar['images']}
    source_anns = {ann['image_id']: ann for ann in original['annotations']}
    anns = {a['image_id']: a for a in coco['annotations']}
    fingerprints = verification['source_frame_file_and_pixel_sha256']
    ledger = read(DATA / 'files-sha256.json')
    rows = []
    for row in coco['images']:
        sample = row['sample']
        source, acoustic = original_images[sample], sonar_images[sample]
        audio_path, image_path = acoustic['file_name'], source['file_name']
        camera_sha, pixels = fingerprints[image_path]
        sonar_sha, sonar_pixels = fingerprints[audio_path]
        annotation = anns[row['id']]
        assert camera_sha == ledger[row['file_name']]
        assert all(row[k] == source[k] for k in ('recording', 'width', 'height', 'scene'))
        assert all(annotation[k] == source_anns[source['id']][k] for k in ('bbox', 'category_id'))
        rows.append(dict(row, annotation=annotation, source_image=image_path, source_sonar=audio_path,
                         camera_file_sha256=camera_sha, camera_pixel_sha256=pixels,
                         sonar_file_sha256=sonar_sha, sonar_pixel_sha256=sonar_pixels,
                         lineage=verification['sample_lineage'][sample]))
    assert len(rows) == len(anns) == (3872 if role == 'train' else 1045)
    return rows
