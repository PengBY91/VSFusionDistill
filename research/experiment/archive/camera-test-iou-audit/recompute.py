"""Recompute archived camera Test predictions at fixed IoU thresholds. Reads JSON only."""

from collections import Counter
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys

from pycocotools.coco import COCO


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'experiment/archive/recording-camera-diagnostics'))
from diagnose import calculate


GT = {
    'Test973': 'runs/recording-repartition-5890/data/camera-test-coco.json',
    'Test608': 'DataSet/paired_scene_coverage_compact/bomb-val-test-swap-4787/camera_test_coco.json',
    'Test518': 'DataSet/compact_test518/camera-test-coco.json',
    'Test1609': 'DataSet/paired_scene_coverage_compact/scene-stratified-main/full/camera/coco_test.json',
}
MODELS = [
    ('Test973', 'Train3872 YOLOX-M', 'runs/recording-repartition-5890/evaluation/test-teacher', 'predictions.json', 'metrics.json'),
    ('Test608', 'Train4787 YOLOX-M', 'runs/cmhd50_camera_grenade_paired_4787/bomb-val-test-swap', 'test-predictions.json', 'test-metrics.json'),
    ('Test608', 'Train4787 YOLOX-S', 'runs/camera_scale_4787/test608/s', 'predictions.json', 'metrics.json'),
    ('Test608', 'Train4787 YOLOX-L', 'runs/camera_scale_4787/test608/l', 'predictions.json', 'metrics.json'),
    ('Test1609', 'Train3282 YOLOX-M', 'runs/cmhd50_camera_flyby_expanded/val-test/test', 'predictions.json', 'metrics.json'),
]
for label, run in (
    ('Train4201 YOLOX-M', 'cmhd50_camera_test518'),
    ('Train4201 YOLOX-M affine', 'cmhd50_camera_light_affine/test518'),
    ('Train4490 YOLOX-M', 'cmhd50_camera_grenade_sweep_fill/test518'),
    ('Train4661 YOLOX-M', 'cmhd50_camera_grenade_recordings_4661/test518'),
    ('Train4787 YOLOX-M', 'cmhd50_camera_grenade_paired_4787/test518'),
):
    MODELS.append(('Test518', label, f'runs/{run}/camera_actual_raw_epoch50', 'predictions.json', 'metrics.json'))


def read(path):
    return json.loads((ROOT / path).read_bytes())


def digest(path):
    return sha256((ROOT / path).read_bytes()).hexdigest()


def compute(gt, predictions, recorded):
    assert len(gt.imgs) == len(gt.anns) == len({ann['image_id'] for ann in gt.anns.values()})
    categories = {ann['image_id']: ann['category_id'] for ann in gt.anns.values()}
    assert predictions and all(p['image_id'] in gt.imgs and p['category_id'] in gt.cats for p in predictions)
    with redirect_stdout(StringIO()):
        dt = gt.loadRes(predictions)
        pooled = calculate(gt, dt)
        for k in ('mAP','AP50','AP75'):
            assert abs(pooled[k]-recorded['pooled'][k]) < 1e-12, (k, pooled[k], recorded['pooled'][k])
        by_class = {}
        for k, cat in gt.cats.items():
            by_class[cat['name']] = dict(n=sum(v==k for v in categories.values()), **calculate(gt, dt, categories=[k]))
        by_recording = {}
        for rec in sorted({im['recording'] for im in gt.imgs.values()}):
            ids = [im['id'] for im in gt.imgs.values() if im['recording'] == rec]
            cats = {categories[i] for i in ids}
            assert len(cats) == 1
            by_recording[rec] = dict(n=len(ids), category=gt.cats[next(iter(cats))]['name'],
                                     **calculate(gt, dt, images=ids, categories=sorted(cats)))
    return dict(pooled=pooled, by_class=by_class, by_recording=by_recording)


def counts(rows):
    a = list(rows)
    eligible = [r for r in a if r['AP75'] >= .9 - 1e-12]
    gap = [r for r in eligible if r['AP95'] <= .7 + 1e-12]
    return dict(total=len(a), high_AP75=len(eligible), high_AP75_low_AP95=len(gap),
                frames_total=sum(r['n'] for r in a), frames_in_pattern_recordings=sum(r['n'] for r in gap))


def main():
    with redirect_stdout(StringIO()):
        gts = {key: COCO(str(ROOT / path)) for key, path in GT.items()}
    assert digest(GT['Test973']) == '72e5774a341cfbfecd0085c9bedb4732b29df3388e3f0f59231986c5b4aeee17'
    history = read('runs/cmhd50_camera_flyby_expanded/val-test/test-input-freeze.json')
    assert digest(GT['Test1609']) == history['files_sha256']['camera-test-coco.json']
    assert digest(GT['Test518']) == read('runs/cmhd50_camera_test518/freeze.json')['inputs']['camera-test-coco.json']
    assert digest(GT['Test608']) == read('runs/camera_scale_4787/test608/freeze.json')['split_inputs']['camera_test_coco.json']
    s_l_gt = read('runs/camera_scale_4787/test608/data/coco.json')
    base608 = gts['Test608'].dataset
    assert s_l_gt['annotations'] == base608['annotations'] and s_l_gt['categories'] == base608['categories']
    assert [(i['id'],i['sample']) for i in s_l_gt['images']] == [(i['id'],i['sample']) for i in base608['images']]

    cohorts = {}
    for key, gt in gts.items():
        cohorts[key] = dict(gt_path=GT[key], sha256=digest(GT[key]), n=len(gt.imgs),
                            recordings=Counter(im['recording'] for im in gt.imgs.values()))
    samples = {key: {im['sample'] for im in gt.imgs.values()} for key, gt in gts.items()}
    intersections = {key: {other: dict(frames=len(ids & ids2), recordings=len(set(cohorts[key]['recordings']) &
                                                                            set(cohorts[other]['recordings'])))
                           for other,ids2 in samples.items() if other != key} for key, ids in samples.items()}
    out = dict(cohorts=cohorts, intersections=intersections, evaluations=[])
    for split, name, folder, pred_file, metrics_file in MODELS:
        pred_path = f'{folder}/{pred_file}'
        data = compute(gts[split], read(pred_path), read(f'{folder}/{metrics_file}'))
        data.update(split=split, model=name, source_predictions=pred_path, predictions_sha256=digest(pred_path))
        data['counts'] = counts(data['by_recording'].values())
        data['counts_n_ge20'] = counts(r for r in data['by_recording'].values() if r['n'] >= 20)
        out['evaluations'].append(data)
    with Path(sys.argv[1]).open('x', encoding='utf-8') as stream:
        json.dump(out, stream, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    main()
