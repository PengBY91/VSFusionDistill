"""Leave-one-recording-out transfer of class-shared box calibration on Val1045."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/baselines'))
from per_recording_size_calibration import apply_params, evaluate, fit_recording
from prepare_camera_coverage_contrast import dump, evenly, read, sha


def main():
    root = ROOT / 'runs/recording-repartition-5890'
    gt_path = root / 'data/camera-val-coco.json'
    rows_path = root / 'data/camera-val-dataset.json'
    pred_path = root / 'evaluation/val-teacher/predictions.json'
    metrics_path = pred_path.with_name('metrics.json')
    output = ROOT / 'runs/recording-paper-scale/camera-coverage-controlled/box-calibration/cross-recording-transfer.json'
    assert not output.exists()
    ledger = read(root / 'data/files-sha256.json')
    for path in (gt_path, rows_path):
        assert sha(path) == ledger[path.name]
    gt, rows, raw = map(read, (gt_path, rows_path, pred_path))
    names = {c['id']: c['name'] for c in gt['categories']}
    by_rec = defaultdict(list)
    for row in sorted(rows, key=lambda r: r['sample_id']):
        by_rec[row['recording']].append(row)
    ids = {row['coco_camera_image_id'] for row in rows}
    assert len(rows) == len(ids) == len({row['source_image_sha256'] for row in rows}) == 1045
    assert ids == {image['id'] for image in gt['images']}
    base = evaluate(raw, str(gt_path), ids, names)
    reference = read(metrics_path)['pooled']
    assert all(abs(base[k] - reference[k]) < 1e-12 for k in ('mAP', 'AP50', 'AP75'))

    arms = ('scale4', 'mat22')
    predictions = [dict(p, _rec=p['category_id']) for p in raw]
    cap = {rec: {r['coco_camera_image_id'] for r in evenly(source, min(20, len(source)))}
           for rec, source in by_rec.items()}
    pooled = {model: [] for model in arms}
    folds = {}
    for rec, items in sorted(by_rec.items()):
        target = {r['coco_camera_image_id'] for r in items}
        source = set.union(*(other for donor, other in cap.items() if donor != rec))
        assert not source & target
        anns = [a for a in gt['annotations'] if a['image_id'] in source]
        category_of = {a['image_id']: a['category_id'] for a in anns}
        fit_preds = [p for p in predictions if p['image_id'] in source]
        score_preds = [p for p in predictions if p['image_id'] in target]
        raw_score = [p for p in raw if p['image_id'] in target]
        record = {'fit_frames': len(source), 'score_frames': len(target), 'fit_pairs': {},
                  'models': {'identity': evaluate(raw_score, str(gt_path), target, names)}, 'params': {}}
        for model in arms:
            fitted = {cid: fit_recording(fit_preds, anns, category_of, cid, model, [], source) for cid in names}
            params = {cid: fit[0] for cid, fit in fitted.items()}
            corrected = apply_params(score_preds, params, model)
            pooled[model].extend(corrected)
            record['fit_pairs'][model] = {names[cid]: fit[1] for cid, fit in fitted.items()}
            record['params'][model] = {names[cid]: param for cid, param in params.items()}
            record['models'][model] = evaluate(corrected, str(gt_path), target, names)
        folds[rec] = record

    scores = {'identity': base}
    for model, adjusted in pooled.items():
        assert Counter((p['image_id'], p['category_id'], p['score']) for p in adjusted) == Counter(
            (p['image_id'], p['category_id'], p['score']) for p in raw)
        scores[model] = evaluate(adjusted, str(gt_path), ids, names)
    dump(output, {'inputs_sha256': {path.name: sha(path) for path in (gt_path, rows_path, pred_path, metrics_path)},
                  'models': scores, 'recordings': folds})
    print(json.dumps(scores, indent=2))


if __name__ == '__main__':
    main()
