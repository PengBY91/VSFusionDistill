"""Summarize ranks and render a small set of matched Train overlays."""
from collections import Counter
from pathlib import Path
from statistics import mean

from PIL import Image, ImageDraw

from train_diagnose import read, sha, write
from val_diagnose import iou

HERE = Path(__file__).resolve().parent


def correctly_hits(side, index=0):
    c = side['candidates'][index]
    return c['iou'] >= .5 and c['predicted_class'] == side['gt_class']


def xywh(box):
    x1, y1, x2, y2 = box
    return x1, y1, x2 - x1, y2 - y1


def summarize(rows, epoch):
    sides = [(r['camera'], r['sonar'][epoch]) for r in rows]
    correct = [[correctly_hits(c, j) and correctly_hits(s, j) for j in range(5)] for c, s in sides]
    rescued = [not values[0] and any(values[1:]) for values in correct]
    additional = [values[0] and any(values[1:]) for values in correct]
    joint_ranks = sum(sum(v[1:]) for v in correct)
    duplicate_eligible = duplicate = additional_recs = 0
    additional_recs = len({r['recording'] for r, values in zip(rows, correct) if any(values[1:])})
    for (c, s), values in zip(sides, correct):
        if not values[0]:
            continue
        for j in range(1, 5):
            if values[j]:
                duplicate_eligible += 1
                duplicate += all(iou(xywh(side['candidates'][0]['xyxy']),
                                     xywh(side['candidates'][j]['xyxy'])) >= .5 for side in (c, s))
    per_rank = []
    for j in range(5):
        row = Counter()
        for (c, s), values in zip(sides, correct):
            cam, sonar = c['candidates'][j]['iou'] >= .5, s['candidates'][j]['iou'] >= .5
            row[('both' if cam and sonar else 'camera_only' if cam else 'sonar_only' if sonar else 'neither')] += 1
            row['both_correct'] += values[j]
            row['camera_correct'] += correctly_hits(c, j)
            row['sonar_correct'] += correctly_hits(s, j)
        per_rank.append(dict(row))
    return dict(pairs=len(rows), ranks=per_rank, top1_rescued=sum(rescued),
                top1_ok_with_additional_joint_rank=sum(additional), additional_joint_ranks=joint_ranks,
                additional_joint_ranks_possible=4 * len(rows), recordings_with_additional=additional_recs,
                redundant_with_top1=duplicate, redundancy_denominator=duplicate_eligible,
                unmatched_rank_despite_both_sides_have_a_hit=sum(
                    not any(values) and all(any(correctly_hits(side, j) for j in range(5)) for side in (c, s))
                    for (c, s), values in zip(sides, correct)),
                first_class_counts=dict(Counter(
                    f'camera_{int(correctly_hits(c))}_sonar_{int(correctly_hits(s))}' for c, s in sides)))


def examples(rows, epoch):
    def kind(row):
        return (correctly_hits(row['camera']), correctly_hits(row['sonar'][epoch]))
    failures = []
    for group in ((False, True), (True, False), (False, False)):
        group_rows = sorted((r for r in rows if kind(r) == group),
                            key=lambda r: (r['recording'], r['sample']))
        unique = {}
        for row in group_rows:
            unique.setdefault(row['recording'], row)
        remainder = [row for row in group_rows if row not in unique.values()]
        for failure in (list(unique.values()) + remainder)[:4]:
            options = [r for r in rows if r['recording'] == failure['recording'] and kind(r) == (True, True)]
            frame = int(failure['sample'].rsplit('_', 1)[-1])
            closest = min(options, key=lambda r: abs(int(r['sample'].rsplit('_', 1)[-1]) - frame), default=None)
            failures.append((group, failure, closest))
    return failures


def render(data, examples_to_render, epoch):
    filenames = {}
    for modality in ('camera', 'sonar'):
        for image in read(data / f'{modality}-train-coco.json')['images']:
            filenames[modality, image['sample']] = data / image['file_name']
    width, height = 300, 215
    canvas = Image.new('RGB', (4 * width, height * len(examples_to_render)), (18, 23, 30))
    for i, (group, failure, control) in enumerate(examples_to_render):
        for j, (modality, pair) in enumerate((('camera', failure), ('sonar', failure),
                                             ('camera', control), ('sonar', control))):
            if pair is None:
                continue
            side = pair['camera'] if modality == 'camera' else pair['sonar'][epoch]
            with Image.open(filenames[modality, pair['sample']]) as original:
                panel = original.convert('RGB')
            panel.thumbnail((width - 12, height - 40))
            ph, pw = side['img_shape'][:2]
            draw = ImageDraw.Draw(panel)
            for bbox, color in ((side['gt_xyxy'], 'lime'), (side['candidates'][0]['xyxy'], 'orange')):
                x1, y1, x2, y2 = bbox
                draw.rectangle((x1 * panel.width / pw, y1 * panel.height / ph,
                                x2 * panel.width / pw, y2 * panel.height / ph), outline=color, width=2)
            x, y = j * width, i * height
            canvas.paste(panel, (x + (width - panel.width) // 2, y + 32))
            label = 'failure' if j < 2 else 'control'
            caption = ImageDraw.Draw(canvas)
            caption.text((x + 5, y + 3), f'{label} {modality}  {pair["sample"]}', fill='white')
            c = side['candidates'][0]
            caption.text((x + 5, y + 17),
                         f'GT {side["gt_class"]}  pred {c["predicted_class"]}  IoU {c["iou"]:.2f}', fill='white')
    canvas.save(HERE / f'train-review-epoch{epoch}.png')


def main():
    manifest = HERE / 'train-sample.json'
    ranks = read(HERE / 'train-ranks.json')
    assert ranks['manifest_sha256'] == sha(manifest)
    rows = ranks['rows']
    keys = ('sample', 'recording', 'category')
    assert [{k: r[k] for k in keys} for r in rows] == read(manifest)['rows']
    root = HERE.parents[2]
    data = root / 'runs/recording-repartition-5890/data'
    result = {}
    for epoch in ranks['student_sha256']:
        breakdown = {k: {v: summarize([r for r in rows if r[k] == v], epoch)
                         for v in sorted({r[k] for r in rows})} for k in ('recording', 'category')}
        overall = summarize(rows, epoch)
        overall['recording_equal_top1_rescued_rate'] = mean(
            r['top1_rescued'] / r['pairs'] for r in breakdown['recording'].values())
        overall['recording_equal_additional_joint_rank_rate'] = mean(
            r['additional_joint_ranks'] / r['additional_joint_ranks_possible']
            for r in breakdown['recording'].values())
        selected = examples(rows, epoch)
        if selected:
            render(data, selected, epoch)
        result[epoch] = dict(overall=overall, **breakdown, review=[
            dict(failure_type=group, failure=fail['sample'], control=control['sample'] if control else None)
            for group, fail, control in selected])
    write(HERE / 'train-summary.json', result)


if __name__ == '__main__':
    main()
