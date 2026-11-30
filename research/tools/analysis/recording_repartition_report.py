"""Build A/B(/teacher) tables from fixed-protocol predictions; no model inference.

Reads the per-run COCO GT and predictions written by
``evaluate_recording_repartition.py`` and reports pooled, per-class, per-recording,
and per-recording-per-class AP.  A record's pooled AP is not comparable to the
pooled test AP; this report keeps those scopes separate.
"""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = Path(__file__).resolve().parents[2]
CLASS_NAMES = ['100lbs_aircraft_bomb', 'mortar_shell', 'incindiary_grenade']
KEYS = ['mAP', 'AP50', 'AP75', 'AR1', 'AR100']


def read(path):
    return json.loads(Path(path).read_text())


def metrics(gt, dt, ids=None, cats=None):
    if ids is not None:
        ids = sorted(ids)
    if cats is not None:
        cats = sorted(cats)
    evaluator = COCOeval(gt, dt, 'bbox')
    if ids is not None:
        evaluator.params.imgIds = ids
    if cats is not None:
        evaluator.params.catIds = cats
    with redirect_stdout(io.StringIO()):
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    stats = [float(evaluator.stats[i]) for i in (0, 1, 2, 6, 8)]
    return dict(zip(KEYS, stats))


def pct(value):
    return '—' if value is None or value < 0 else f'{100 * value:.2f}'


def delta(left, right):
    if left is None or right is None or left < 0 or right < 0:
        return '—'
    return f'{100 * (right - left):+.2f}'


def load_scope(data, split, modality, run):
    gt_path = data / f'{modality}-{split}-coco.json'
    pred_path = run / 'predictions.json'
    gt = COCO(str(gt_path))
    preds = read(pred_path)
    if preds:
        dt = gt.loadRes(preds)
        dt_all = dt
    else:
        dt_all = COCO()
        dt_all.dataset = dict(images=gt.dataset['images'], categories=gt.dataset['categories'], annotations=[])
        dt_all.createIndex()
    return gt, dt_all, preds


def per_recording_class(gt, dt, preds):
    result = {}
    for rec in sorted({i['recording'] for i in gt.dataset['images']}):
        ids = [i['id'] for i in gt.dataset['images'] if i['recording'] == rec]
        row = {}
        for category in gt.dataset['categories']:
            annotated = [a for a in gt.dataset['annotations']
                         if a['image_id'] in ids and a['category_id'] == category['id']]
            if not annotated:
                row[category['name']] = dict(AP75=None, mAP=None, gt=0)
                continue
            values = metrics(gt, dt, ids=ids, cats=[category['id']])
            row[category['name']] = dict(mAP=values['mAP'], AP75=values['AP75'],
                                         gt=len(annotated))
        result[rec] = row
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--split', choices=('val', 'test'), required=True)
    parser.add_argument('--teacher', type=Path)
    parser.add_argument('--a', type=Path, required=True)
    parser.add_argument('--b', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = args.data.resolve()
    runs = {name: path.resolve() for name, path in
            (('A', args.a), ('B', args.b), ('Teacher', args.teacher)) if path is not None}
    loaded = {name: load_scope(data, args.split, 'camera' if name == 'Teacher' else 'sonar',
                               run) for name, run in runs.items()}
    scope = {}
    for name, (gt, dt, preds) in loaded.items():
        scope[name] = dict(
            pooled=metrics(gt, dt),
            per_class={c['name']: metrics(gt, dt, cats=[c['id']]) for c in gt.dataset['categories']},
            per_recording={rec['recording']: metrics(gt, dt, ids=[
                i['id'] for i in gt.dataset['images'] if i['recording'] == rec['recording']])
                for rec in gt.dataset['images']},
            per_recording_class=per_recording_class(gt, dt, preds),
        )
    # All three runs must cover the same frozen image ids for a fair juxtaposition.
    idsets = {name: sorted(i['id'] for i in loaded[name][0].dataset['images']) for name in loaded}
    assert len({tuple(ids) for ids in idsets.values()}) == 1

    lines = [f'# 新划分 {args.split} 结果', '',
             '固定第 50 轮 actual raw；B 推理仅声呐。A/B 使用不同 GPU，差值不能解释为纯 KD 效应。',
             '逐录音 COCOeval 与 pooled COCOeval 是不同统计量，不能拼成总体读数；'
             '每录音每类只在该录音存在该类 GT 时计算。', '']
    names = [n for n in ('A', 'B', 'Teacher') if n in scope]
    lines += ['## 总体（pooled）', '',
              '| 组 | mAP | AP50 | AP75 | AR1 | AR100 |',
              '|---|---:|---:|---:|---:|---:|']
    for name in names:
        p = scope[name]['pooled']
        lines.append(f'| {name} | {pct(p["mAP"])} | {pct(p["AP50"])} | {pct(p["AP75"])} | '
                     f'{pct(p["AR1"])} | {pct(p["AR100"])} |')
    lines += ['', '## 逐类（pooled COCOeval）', '',
              '| 类别 | ' + ' | '.join(f'{n} mAP' for n in names) + ' | ' +
              ' | '.join(f'{n} AP75' for n in names) + ' |',
              '|---|' + '---:|' * (2 * len(names))]
    for category in CLASS_NAMES:
        numeric = [scope[name]['per_class'].get(category) for name in names]
        lines.append('| ' + category + ' | ' + ' | '.join(
            pct(v['mAP']) if v else '—' for v in numeric) + ' | ' +
            ' | '.join(pct(v['AP75']) if v else '—' for v in numeric) + ' |')
    has_ab = 'A' in scope and 'B' in scope
    lines += ['', '## 逐录音总体 AP', '',
              '| 录音 | GT | ' + ' | '.join(f'{n} mAP' for n in names) + ' | ' +
              ' | '.join(f'{n} AP75' for n in names) + ' |' +
              (' A→B mAP | A→B AP75 |' if has_ab else ''),
              '|---|---:|' + '---:|' * (2 * len(names)) + ('---:|' * 2 if has_ab else '')]
    recordings = sorted({rec for name in names for rec in scope[name]['per_recording']})
    first_gt = loaded[names[0]][0]
    for rec in recordings:
        vals = [scope[name]['per_recording'].get(rec) for name in names]
        rec_ids = {image['id'] for image in first_gt.dataset['images'] if image['recording'] == rec}
        gt_count = sum(a['image_id'] in rec_ids for a in first_gt.dataset['annotations'])
        row = [rec, str(gt_count)]
        row += [pct(v['mAP']) if v else '—' for v in vals]
        row += [pct(v['AP75']) if v else '—' for v in vals]
        if has_ab:
            row += [delta(vals[0]['mAP'] if vals[0] else None, vals[1]['mAP'] if vals[1] else None),
                    delta(vals[0]['AP75'] if vals[0] else None, vals[1]['AP75'] if vals[1] else None)]
        lines.append('| ' + ' | '.join(row) + ' |')
    if 'mortar_shell' in CLASS_NAMES:
        lines += ['', '## 逐录音 · 迫击炮 AP75', '',
                  '| 录音 | GT 框 | ' + ' | '.join(f'{n} AP75' for n in names) + ' | ' +
                  ('A→B |' if 'A' in scope and 'B' in scope else ''),
                  '|---|---:|' + '---:|' * len(names) + ('---:|' if 'A' in scope and 'B' in scope else '')]
        for rec in recordings:
            cells = [scope[name]['per_recording_class'].get(rec, {}).get('mortar_shell') for name in names]
            if not any(c and c['gt'] for c in cells):
                continue
            n_gt = next(c['gt'] for c in cells if c and c['gt'])
            row = [rec, str(n_gt)] + [pct(c['AP75']) if c and c['AP75'] is not None else '—' for c in cells]
            if 'A' in scope and 'B' in scope:
                a75 = scope['A']['per_recording_class'].get(rec, {}).get('mortar_shell', {}).get('AP75')
                b75 = scope['B']['per_recording_class'].get(rec, {}).get('mortar_shell', {}).get('AP75')
                row.append(delta(a75, b75))
            lines.append('| ' + ' | '.join(row) + ' |')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text('\n'.join(lines) + '\n')
    args.output.with_suffix('.json').write_text(json.dumps(scope, indent=2) + '\n')
    print(args.output)


if __name__ == '__main__':
    main()
