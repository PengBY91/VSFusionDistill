"""Recompute Test885 recording sensitivity and inspect the two queried recordings."""

from collections import Counter, defaultdict
from contextlib import redirect_stdout
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from statistics import median

from PIL import Image, ImageDraw
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
DATA = ROOT / 'DataSet'
SPLIT = DATA / 'paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2'
TEST = ROOT / 'runs/camera-teacher-train2655-val885/test885'
PAPER_SCALE = ROOT / 'runs/recording-paper-scale'
INVENTORY = DATA / 'archive/all94_recording_coverage_audit/inventory-reviewed.csv'
FOCUS = ('2023-09-21_125048', '2023-09-21_125924')
TRAIN_FLYBYS = ('2023-09-21_124735', '2023-09-21_124915')
GRENADE = 'incindiary_grenade'
SHORT_CLASSES = {1: 'bomb', 2: 'mortar', 3: 'grenade'}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def read_rows(path):
    with path.open(newline='', encoding='utf-8-sig') as file:
        return list(csv.DictReader(file))


def score(gt, dt, ids=None):
    evaluator = COCOeval(gt, dt, 'bbox')
    if ids is not None:
        evaluator.params.imgIds = sorted(ids)
    with redirect_stdout(StringIO()):
        evaluator.evaluate()
        evaluator.accumulate()
    precision = evaluator.eval['precision'][:, :, :, 0, -1]

    def ap(values):
        included = values[values > -1]
        return float(included.mean()) if included.size else None

    return dict(images=len(evaluator.params.imgIds),
                mAP=ap(precision), AP50=ap(precision[0]), AP75=ap(precision[5]),
                AP90=ap(precision[8]), AP95=ap(precision[9]),
                per_class={gt.cats[cat]['name']: ap(precision[:, :, index])
                           for index, cat in enumerate(evaluator.params.catIds)})


def edges(box):
    x, y, w, h = box
    return x, y, x + w, y + h


def iou(a, b):
    ax1, ay1, ax2, ay2 = edges(a)
    bx1, by1, bx2, by2 = edges(b)
    intersection = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
    return intersection / (a[2] * a[3] + b[2] * b[3] - intersection)


def matched_rows(images, annotations, detections, pairs):
    rows = []
    for image in images:
        gt = annotations[image['id']]
        boxes = detections[image['id']]
        same = [box for box in boxes if box['category_id'] == gt['category_id']]
        best_same_iou = max((iou(gt['bbox'], box['bbox']) for box in same), default=0)
        top_same = max(same, key=lambda box: box['score'], default=None)
        other = max((box for box in boxes if box['category_id'] != gt['category_id']),
                    key=lambda box: iou(gt['bbox'], box['bbox']), default=None)
        other_iou = iou(gt['bbox'], other['bbox']) if other else 0
        rows.append(dict(sample=image['sample'], frame=pairs[image['sample']]['aris_frame'],
                         gt=gt['bbox'], top_same=top_same, best_same_iou=best_same_iou,
                         other=other, other_iou=other_iou))
    return sorted(rows, key=lambda row: row['frame'])


def geometry(rows):
    differences = defaultdict(list)
    for row in rows:
        gx, gy, gw, gh = row['gt']
        px, py, pw, ph = row['top_same']['bbox']
        for key, value in zip(('left_px', 'top_px', 'right_px', 'bottom_px'),
                              (a - b for a, b in zip(edges((px, py, pw, ph)), edges(row['gt'])))):
            differences[key].append(value)
        for key, value in dict(center_x_px=px + pw / 2 - gx - gw / 2,
                               center_y_px=py + ph / 2 - gy - gh / 2,
                               gt_width_px=gw, gt_height_px=gh, pred_width_px=pw, pred_height_px=ph,
                               width_ratio=pw / gw, height_ratio=ph / gh,
                               iou=iou(row['gt'], row['top_same']['bbox'])).items():
            differences[key].append(value)
    return {name: dict(median=median(values), min=min(values), max=max(values),
                       positive=sum(value > 0 for value in values), negative=sum(value < 0 for value in values))
            for name, values in differences.items()}


def sample_sheet(rows_by_recording, pairs):
    width, height = 320, 180
    stride = height + 28
    sheet = Image.new('RGB', (5 * width, len(rows_by_recording) * stride + 24), '#111827')
    caption = ImageDraw.Draw(sheet)
    caption.text((8, 6), 'Green: reference | Orange: teacher | Five equally spaced samples per recording', fill='white')
    audited = {}
    for row_index, (recording, rows) in enumerate(rows_by_recording.items()):
        items = [rows[round(i * (len(rows) - 1) / 4)] for i in range(5)]
        audited[recording] = [item['sample'] for item in items]
        for column, item in enumerate(items):
            identity = pairs[item['sample']]['camera']
            source = SPLIT / identity['file_name']
            assert fingerprint(source) == identity['file_sha256']
            with Image.open(source) as image:
                tile = image.convert('RGB')
            overlay = ImageDraw.Draw(tile)
            overlay.rectangle(edges(item['gt']), outline='#39ff77', width=3)
            label = 'train reference'
            candidates = [p for p in (item['top_same'], item['other']) if p is not None]
            if candidates:
                shown = max(candidates, key=lambda box: box['score'])
                overlay.rectangle(edges(shown['bbox']), outline='#ffae38', width=3)
                label = f"{SHORT_CLASSES[shown['category_id']]} | IoU {iou(item['gt'], shown['bbox']):.2f}"
            left, top = column * width, 24 + row_index * stride
            sheet.paste(tile.resize((width, height)), (left, top))
            caption.text((left + 6, top + height + 5), f'{recording[-6:]} / {item["frame"]:04}  {label}', fill='white')
    sheet.save(OUT / 'frame-review.jpg', quality=94)
    return audited


def inventory(pairs):
    records = read_rows(INVENTORY)
    used = {pair['recording'] for pair in pairs.values()}
    parent = SPLIT.parent
    versions = {}
    for path in (parent / 'recordings.json', *sorted(parent.glob('*/recordings.json'))):
        rows = read_json(path)
        versions[path.parent.name] = {name: row for name, row in rows.items()
                                      if isinstance(row, dict) and row.get('selected_pairs', row.get('pairs', 0))}
    columns = ('recording', 'category', 'trajectory', 'camera_clip', 'camera_clip_exists',
               'original_role', 'audit_result', 'prior_state', 'nominal_vs_metadata_warning')
    outside = [row for row in records if row['recording'] not in used and 'cylinder' not in row['category']]
    cap_path = parent / 'recording-pairs-cap85/test.txt'
    assert fingerprint(cap_path) == read_json(SPLIT / 'freeze.json')['parent_input_sha256']['test.txt']
    cap_members = cap_path.read_text().splitlines()
    omitted = [sample for sample in cap_members if sample not in pairs]
    assert len(used) == 56 and len(outside) == 16 and len(omitted) == 118
    return dict(all_recordings=len(records), outside_current_three_class=[
                    {**{column: row[column] for column in columns},
                     'in_paired_versions': [version for version, names in versions.items() if row['recording'] in names]}
                    for row in outside],
                unused_current_test_frames_by_recording=dict(Counter(s.rsplit('_', 1)[0] for s in omitted)))


def historical_scores(rows, pairs):
    parent = SPLIT.parent
    path = parent / 'camera_test_coco.json'
    frozen = read_json(parent / 'freeze.json')
    assert fingerprint(path) == frozen['release_sha256']['camera_test_coco.json']
    with redirect_stdout(StringIO()):
        gt = COCO(str(path))
    by_sample = {image['sample']: image for image in gt.imgs.values()}
    ids = defaultdict(list)
    for recording, items in rows.items():
        for row in items:
            sample = row['sample']
            image = by_sample[sample]
            assert image['recording'] == recording
            assert fingerprint(ROOT / image['file_name']) == pairs[sample]['camera']['file_sha256']
            anns = gt.imgToAnns[image['id']]
            assert len(anns) == 1 and anns[0]['bbox'] == row['gt'] and anns[0]['category_id'] == 3
            ids[recording].append(image['id'])

    sampling = PAPER_SCALE / 'camera-coverage-controlled/test973-sampling'
    references = {'reference-sparse-seed0': PAPER_SCALE / 'camera-first-paired-matched/test973'}
    references.update({p.parent.name: p.parent for p in sorted(sampling.glob('*/predictions.json'))})
    assert len(references) == 5
    results = {}
    for name, folder in references.items():
        completion = read_json(folder / 'completion.json')
        predictions = folder / 'predictions.json'
        assert completion['processed_once'] == 973 and fingerprint(predictions) == completion['predictions_sha256']
        with redirect_stdout(StringIO()):
            dt = gt.loadRes(read_json(predictions))
        results[name] = dict(source=str(predictions.relative_to(ROOT)), sha256=completion['predictions_sha256'],
                             by_recording={recording: score(gt, dt, subset) for recording, subset in ids.items()})
    return results


def main():
    frozen = read_json(SPLIT / 'freeze.json')
    saved = read_json(TEST / 'result/completion.json')
    assert fingerprint(SPLIT / 'freeze.json') == read_json(TEST / 'freeze.json')['source_freeze_sha256']
    for name in ('camera_train_coco.json', 'camera_test_coco.json', 'recordings.csv', 'pairs.jsonl'):
        assert fingerprint(SPLIT / name) == frozen['manifest_sha256'][name], name
    pred_path = TEST / 'result/predictions.json'
    assert fingerprint(pred_path) == saved['predictions_sha256']
    metrics_path = TEST / 'result/metrics.json'
    assert fingerprint(metrics_path) == saved['metrics_sha256']
    with (SPLIT / 'pairs.jsonl').open(encoding='utf-8') as file:
        pairs = {row['sample']: row for row in map(json.loads, file)}

    detections = defaultdict(list)
    predictions = read_json(pred_path)
    for prediction in predictions:
        detections[prediction['image_id']].append(prediction)
    with redirect_stdout(StringIO()):
        gt = COCO(str(SPLIT / 'camera_test_coco.json'))
        dt = gt.loadRes(predictions)
    grouped = defaultdict(list)
    for image in gt.imgs.values():
        grouped[image['recording']].append(image)
    original = score(gt, dt)
    saved_metrics = read_json(metrics_path)
    for key in ('mAP', 'AP50', 'AP75', 'AP90', 'AP95'):
        assert abs(original[key] - saved_metrics['pooled'][key]) < 1e-12, key
    assert len(grouped) == 13 and original['images'] == saved['processed_once'] == 885
    results = {'full_test': original}
    results['leave_one_out'] = {
        recording: score(gt, dt, [image['id'] for name, images in grouped.items() if name != recording for image in images])
        for recording in sorted(grouped)
    }
    results['exclude_two_queried_recordings'] = score(
        gt, dt, [image['id'] for name, images in grouped.items() if name not in FOCUS for image in images])

    annotations = {a['image_id']: a for a in gt.anns.values()}
    train = read_json(SPLIT / 'camera_train_coco.json')
    train_ann = {ann['image_id']: ann for ann in train['annotations']}
    training = {name: [image for image in train['images'] if image['recording'] == name] for name in TRAIN_FLYBYS}
    source_metadata = {row['recording']: row for row in read_rows(INVENTORY)}
    training_coverage = [row for row in read_rows(SPLIT / 'recordings.csv') if row['scene'].startswith(GRENADE)]
    for row in training_coverage:
        source = source_metadata[row['recording']]
        row.update({key: source[key] for key in ('tilt', 'z', 'roll', 'camera_clip')})
    results['grenade_recordings'] = training_coverage

    focus_rows = {name: matched_rows(grouped[name], annotations, detections, pairs) for name in FOCUS}
    early, late = focus_rows[FOCUS[0]][:37], focus_rows[FOCUS[0]][37:]
    results['125048'] = dict(
        halves=[dict(frames=[part[0]['frame'], part[-1]['frame']],
                     other_only_iou50=sum(r['best_same_iou'] < .5 <= r['other_iou'] for r in part))
                for part in (early, late)],
        other_only_iou50=dict(Counter(SHORT_CLASSES[r['other']['category_id']] for r in early + late
                                      if r['best_same_iou'] < .5 <= r['other_iou'])),
        rows=early + late)
    selected = focus_rows[FOCUS[1]]
    assert len(selected) == 74 and all(row['top_same'] for row in selected)
    results['125924'] = dict(geometry=geometry(selected), rows=selected)
    results['historical_same_images_same_boxes'] = historical_scores(focus_rows, pairs)
    sheet_rows = {name: matched_rows(images, train_ann, defaultdict(list), pairs) for name, images in training.items()}
    sheet_rows.update(focus_rows)
    results['visual_samples'] = sample_sheet(sheet_rows, pairs)
    results['inventory'] = inventory(pairs)
    results['input_sha256'] = {str(path.relative_to(ROOT)): fingerprint(path)
                               for path in (SPLIT / 'freeze.json', pred_path, metrics_path, INVENTORY)}
    (OUT / 'diagnostics.json').write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
