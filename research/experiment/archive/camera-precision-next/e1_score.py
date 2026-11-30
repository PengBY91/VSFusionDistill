"""Generate the E1 adjudication list or score two references on identical frames."""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from statistics import median
import sys

from pycocotools.coco import COCO

from inputs import DATA, OUTPUT, ROOT, digest, dump, read

sys.path.insert(0, str(ROOT / 'experiment/archive/recording-camera-diagnostics'))
from diagnose import iou, score


def box(entry, row):
    if entry['status'] == 'unresolved' and entry['note'].strip():
        return None
    if entry['status'] == 'box':
        coordinates = entry['xyxy']
        if len(coordinates) == 4 and all(type(v) is int for v in coordinates):
            x, y, right, bottom = coordinates
            if 0 <= x < right <= row['width'] and 0 <= y < bottom <= row['height']:
                return [x, y, right-x, bottom-y]
    raise ValueError(f"Invalid review entry for {row['sample']}")


def read_review(path, members):
    review = read(path)
    if (review['batch'] != 'uxo-e1-20261126' or not review['reviewer'].strip()
            or set(review['responses']) != set(members)):
        raise ValueError(f'Expected one response for every E1 ID in {path.name}')
    return review, {k: box(review['responses'][k], row) for k, row in members.items()}


def deviation(a, b):
    if a is None or b is None:
        return None
    x, y, w, h = a
    u, v, s, t = b
    return dict(edge_px=[x-u, y-v, x+w-u-s, y+h-v-t], relative_size=[w/s-1, h/t-1], iou=iou(a, b))


def coco_rows(role, frames, field):
    source = read(DATA / f'camera-{role}-coco.json')
    ids = {f['image_id'] for f in frames}
    images = [im for im in source['images'] if im['id'] in ids]
    originals = {a['image_id']: a for a in source['annotations']}
    annotations = []
    for frame in frames:
        current = frame[field]
        assert current is not None
        annotations.append(dict(originals[frame['image_id']], bbox=current, area=current[2] * current[3]))
    assert len(images) == len(annotations) == len(frames)
    return dict(source, images=images, annotations=annotations)


def compare_val(out, frames, prediction_meta):
    ids = {f['image_id'] for f in frames}
    frames_by_id = {f['image_id']: f for f in frames}
    metrics = {}
    for name, identity in prediction_meta.items():
        pred_path = OUTPUT / f'E1-{name}-predictions.json'
        assert digest(pred_path) == identity['subset_sha256']
        predictions = [p for p in read(pred_path) if p['image_id'] in ids]
        if not predictions:
            raise ValueError(f'No predictions in resolved Val frames for {name}')
        metrics[name] = {}
        same_class = defaultdict(list)
        for pred in predictions:
            im = frames_by_id[pred['image_id']]
            if pred['category_id'] == im['category_id']:
                same_class[pred['image_id']].append(pred)
        for field in ('published', 'consensus'):
            gt = COCO()
            gt.dataset = coco_rows('val', frames, field)
            with redirect_stdout(StringIO()):
                gt.createIndex()
                metrics[name][field] = score(gt, predictions)
            for frame in frames:
                same = same_class[frame['image_id']]
                selected = max(same, key=lambda p: p['score'])['bbox'] if same else None
                frame['deviations'][name + '_vs_' + field] = deviation(selected, frame[field])
            dump(out / f'val-{field}-coco.json', gt.dataset)
    return metrics


def summary(frames):
    fields = sorted({field for f in frames for field in f['deviations']})
    result = {}
    for field in fields:
        values = [r['deviations'][field] for r in frames if r['deviations'].get(field)]
        if values:
            result[field] = dict(count=len(values),
                median_iou=median(r['iou'] for r in values),
                median_signed_edge_px=[median(r['edge_px'][i] for r in values) for i in range(4)],
                median_absolute_edge_px=[median(abs(r['edge_px'][i]) for r in values) for i in range(4)],
                median_relative_size=[median(r['relative_size'][i] for r in values) for i in range(2)])
    return dict(frames=len(frames), unresolved=sum(f['consensus'] is None for f in frames), deviations=result)


def main(path_a, path_b, out, review_decisions):
    frozen = read(OUTPUT / 'E1-freeze.json')
    for role in ('train', 'val'):
        assert digest(DATA / f'camera-{role}-coco.json') == frozen[f'original_{role}_gt_sha256']
    members = frozen['members']
    review_a, boxes_a = read_review(path_a, members)
    review_b, boxes_b = read_review(path_b, members)
    if review_a['reviewer'] == review_b['reviewer']:
        raise ValueError('Use files from two different independent reviewers')
    disputed = {code for code in members if boxes_a[code] != boxes_b[code]}
    out.mkdir(parents=True, exist_ok=True)
    if review_decisions is None:
        dump(out / 'adjudication-template.json', dict(
            adjudicator='', responses={k: dict(status='pending', note='') for k in sorted(disputed)}))
        dump(out / 'adjudication-review.json', {k: dict(
            reviewer_a=review_a['responses'][k], reviewer_b=review_b['responses'][k],
            blinded_image=f'images/{k}.png') for k in sorted(disputed)})
        return
    decisions = read(review_decisions)
    if not decisions['adjudicator'].strip() or set(decisions['responses']) != disputed:
        raise ValueError('Adjudication must cover exactly the disputed IDs and name the adjudicator')
    frames = []
    for code, row in members.items():
        a, b = boxes_a[code], boxes_b[code]
        decision = decisions['responses'].get(code)
        consensus = box(decision, row) if code in disputed else a
        published = row['annotation']['bbox']
        frames.append(dict(code=code, role=row['role'], sample=row['sample'], recording=row['recording'],
            category_id=row['annotation']['category_id'], image_id=row['id'], reviewer_a=review_a['responses'][code],
            reviewer_b=review_b['responses'][code], adjudication=decision, published=published, consensus=consensus,
            deviations=dict(reviewer_a_vs_b=deviation(a, b), reviewer_a_vs_published=deviation(a, published),
                reviewer_b_vs_published=deviation(b, published), consensus_vs_published=deviation(consensus, published))))
    val = [f for f in frames if f['role'] == 'val' and f['consensus'] is not None]
    train = [f for f in frames if f['role'] == 'train' and f['consensus'] is not None]
    if not val:
        raise ValueError('No resolved Val frames available for cross-scoring')
    metrics = compare_val(out, val, frozen['predictions'])
    dump(out / 'train-consensus-coco.json', coco_rows('train', train, 'consensus'))
    groups = defaultdict(list)
    for f in frames:
        groups[f['role']].append(f)
        groups[f"{f['role']}/category/{f['category_id']}"].append(f)
        groups[f"{f['role']}/recording/{f['recording']}"].append(f)
    dump(out / 'cross-reference-results.json', dict(reviewers=[review_a['reviewer'], review_b['reviewer']],
        adjudicator=decisions['adjudicator'], input_sha256=[digest(p) for p in (path_a, path_b, review_decisions)],
        resolved_val=len(val), resolved_train=len(train), disputed=len(disputed), metrics=metrics,
        geometry={name: summary(group) for name, group in groups.items()}, frames=frames))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('review_a', type=Path)
    parser.add_argument('review_b', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--adjudication', type=Path)
    args = parser.parse_args()
    main(args.review_a, args.review_b, args.output, args.adjudication)
