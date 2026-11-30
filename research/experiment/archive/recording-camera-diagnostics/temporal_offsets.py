"""Compare fixed predictions against adjacent published boxes in Val only."""

from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import sys

from diagnose import RUN, iou, read


def main(output):
    coco = read(RUN / 'data/camera-val-coco.json')
    preds = read(RUN / 'evaluation/val-teacher/predictions.json')
    ann = {a['image_id']: a for a in coco['annotations']}
    records = defaultdict(dict)
    for image in coco['images']:
        raw_frame = int(image['sample'].rsplit('_', 1)[1])
        rows = records[image['recording']]
        assert raw_frame not in rows
        rows[raw_frame] = ann[image['id']]
    top = {}
    for pred in preds:
        image_id = pred['image_id']
        if image_id not in top or pred['score'] > top[image_id]['score']:
            top[image_id] = pred

    def summarize(rows):
        result = {'n': len(rows)}
        if rows:
            result.update({name: dict(median=median(row[name] for row in rows),
                                      hits90=sum(row[name] >= .9 for row in rows),
                                      hits95=sum(row[name] >= .95 for row in rows))
                           for name in ('earlier', 'same', 'later')})
        return result

    result = {}
    for rec, records_by_frame in sorted(records.items()):
        frames = sorted(records_by_frame)
        rows = []
        for earlier, current, later in zip(frames, frames[1:], frames[2:]):
            if not 0 < current - earlier == later - current <= 4:
                continue
            target = records_by_frame[current]
            pred = top.get(target['image_id'])
            if pred is None or pred['category_id'] != target['category_id']:
                continue
            boxes = [records_by_frame[k] for k in (earlier, current, later)]
            assert all(a['category_id'] == target['category_id'] for a in boxes)
            rows.append(dict(image_id=target['image_id'], stride_aris_frames=current - earlier,
                             **{name: iou(pred['bbox'], a['bbox'])
                                for name, a in zip(('earlier', 'same', 'later'), boxes)}))
        result[rec] = dict(summary=summarize(rows), observations=rows)
    pooled = summarize([r for rec in result.values() for r in rec['observations']])
    with output.open('x', encoding='utf8') as stream:
        json.dump(dict(pooled=pooled, by_recording=result), stream, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
