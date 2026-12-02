"""Check what short-interval sonar interpolation can recover on frozen Train."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import median

from audit_new_source_pairs import csv_rows
from inputs import DATA, ROOT, dump, read


WINDOWS = ((12, 800_000), (24, 1_600_000), (48, 3_200_000))


def iou(a, b):
    w = max(0, min(a[0]+a[2], b[0]+b[2]) - max(a[0], b[0]))
    h = max(0, min(a[1]+a[3], b[1]+b[3]) - max(a[1], b[1]))
    area = w*h
    return area/(a[2]*a[3]+b[2]*b[3]-area)


def summarize(values):
    if not values:
        return {'n': 0}
    return dict(n=len(values), median_iou=median(values),
                **{f'IoU_ge_{int(100*t)}': sum(i >= t for i in values)/len(values)
                   for t in (.50, .75, .90)})


def run(output, processed):
    review = ROOT/'DataSet/reviews/camera-first-new-source-pairs'
    inventory = read(review/'inventory.json')
    inventory_recordings = set(inventory['records'])
    pairs = read(DATA/'sonar-train-coco.json')
    annotations = {ann['image_id']: ann for ann in pairs['annotations']}
    rows = defaultdict(list)
    for img in pairs['images']:
        rec = img['recording']
        if rec in inventory_recordings:
            ann = annotations[img['id']]
            rows[rec].append((int(img['sample'].rsplit('_', 1)[-1]), img, ann))
    observations = []
    for rec, images in sorted(rows.items()):
        path = processed/'aris'/rec/f'{rec}_frames.csv'
        time = {int(r['FrameIndex']): int(r['FrameTime']) for r in csv_rows(path)}
        ordered = sorted(images, key=lambda it: it[0])
        for left, center, right in zip(ordered, ordered[1:], ordered[2:]):
            a, b, c = (x[0] for x in (left, center, right))
            elapsed = time[c]-time[a]
            assert time[a] < time[b] < time[c]
            assert len({x[2]['category_id'] for x in (left, center, right)}) == 1
            if c-a > WINDOWS[-1][0] or elapsed > WINDOWS[-1][1]:
                continue
            l, y, r = (x[2]['bbox'] for x in (left, center, right))
            frac = (time[b]-time[a])/elapsed
            interp = [start+(end-start)*frac for start, end in zip(l, r)]
            observations.append(dict(sample=center[1]['sample'], recording=rec,
                category_id=center[2]['category_id'], source_frame_span=c-a, elapsed_us=elapsed,
                truth=y, interpolated=interp, interpolate_iou=iou(interp, y),
                nearest_iou=iou(l if frac <= .5 else r, y)))
    scores = {}
    for max_frame, max_time in WINDOWS:
        span = [o for o in observations if o['source_frame_span'] <= max_frame and o['elapsed_us'] <= max_time]
        classes = {}
        for cat in (1, 2, 3):
            selection = [o for o in span if o['category_id'] == cat]
            by_rec = defaultdict(list)
            for row in selection:
                by_rec[row['recording']].append(row['interpolate_iou'])
            interp = summarize([o['interpolate_iou'] for o in selection])
            classes[cat] = dict(interpolate=interp, nearest=summarize([o['nearest_iou'] for o in selection]),
                by_recording={rec: summarize(ious) for rec, ious in sorted(by_rec.items())},
                training_proposal_eligible=interp['n'] >= 40 and interp.get('IoU_ge_75', 0) >= .95)
        scores[max_frame] = classes
    dump(output, dict(scores=scores, held_out_train_box_predictions=observations, test_content_read=False))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--processed', type=Path, default=Path('D:/pby/data_processed'))
    args = parser.parse_args()
    run(args.output, args.processed)
