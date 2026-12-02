"""Locate loss of high-IoU candidates and measure axis-specific error on Val1045."""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from statistics import median
import sys

from inputs import DATA, OUTPUT, ROOT, RUN, digest, dump, read

sys.path.insert(0, str(ROOT / 'experiment/archive/recording-camera-diagnostics'))
from diagnose import center_and_size, from_center, iou


THRESHOLDS = (.80, .85, .90, .95)
GRENADE = 3
VAL_GT = DATA / 'camera-val-coco.json'


def grenade_scores(gt, predictions, by_rec):
    from pycocotools.cocoeval import COCOeval

    scores = {}
    with redirect_stdout(StringIO()):
        dt = gt.loadRes([p.copy() for p in predictions])
        for rec, ids in {'all': list(gt.imgs), **by_rec}.items():
            ev = COCOeval(gt, dt, 'bbox')
            ev.params.catIds = [GRENADE]
            ev.params.imgIds = ids
            ev.evaluate()
            ev.accumulate()
            p = ev.eval['precision'][:, :, 0, 0, -1]
            scores[rec] = dict(mAP=float(p.mean()),
                **{f'AP{t}': float(p[i].mean()) for i, t in enumerate(range(50, 100, 5))})
    return scores


def vertical_calibration(gt, predictions, gt_by_image, by_rec):
    candidates = defaultdict(list)
    for prediction in predictions:
        candidates[prediction['image_id']].append(prediction)
    fit_per_rec = {}
    for rec, ids in by_rec.items():
        residuals = []
        for image_id in ids:
            pred = max(candidates[image_id], key=lambda row: row['score'], default=None)
            target = gt_by_image[image_id]
            if pred is not None and iou(pred['bbox'], target) >= .5:
                (_, y), (_, h) = center_and_size(pred['bbox'])
                (_, gy), (_, gh) = center_and_size(target)
                residuals.append((gy-y, gh-h))
        fit_per_rec[rec] = [median(values) for values in zip(*residuals)]
    applied = {}
    for rec in {im['recording'] for im in gt.imgs.values()}:
        offsets = [row for source, row in fit_per_rec.items() if source != rec]
        applied[rec] = [median(values) for values in zip(*offsets)]
    output = []
    for row in predictions:
        im = gt.imgs[row['image_id']]
        dy, dh = applied[im['recording']]
        x, y, w, h = row['bbox']
        center = y + h/2 + dy
        adjusted_height = max(1., h+dh)
        y1 = max(0., center - adjusted_height/2)
        y2 = min(im['height'], center + adjusted_height/2)
        output.append(dict(row, bbox=[x, y1, w, y2-y1]) if y2 > y1 else row)
    return dict(fit_medians_px=fit_per_rec, applied_offsets_px=applied,
                scores=grenade_scores(gt, output, by_rec))


def axis_oracle():
    from pycocotools.coco import COCO

    gt = COCO(str(VAL_GT))
    gt_by_image = {a['image_id']: a['bbox'] for a in gt.anns.values() if a['category_id'] == GRENADE}
    by_rec = defaultdict(list)
    for image_id in gt_by_image:
        by_rec[gt.imgs[image_id]['recording']].append(image_id)
    probes = {
        'original': (), 'center_y': (1,), 'height': (3,),
        'vertical': (1, 3), 'horizontal': (0, 2), 'all_coordinates': (0, 1, 2, 3),
    }
    identity = read(OUTPUT / 'box-complementarity.json')['inputs']
    results = {}
    for model in ('seed0-affine', 'seed1-affine', 'coverage1800'):
        path = ROOT / identity[model]['predictions']
        assert digest(path) == identity[model]['predictions_sha256']
        predictions = [p for p in read(path) if p['category_id'] == GRENADE]
        results[model] = {'vertical_calibration': vertical_calibration(gt, predictions, gt_by_image, by_rec)}
        for mode, axes in probes.items():
            fixed = []
            for row in predictions:
                original = row['bbox']
                reference = gt_by_image.get(row['image_id'])
                if axes and reference and iou(original, reference) >= .5:
                    center, size = center_and_size(original)
                    target_center, target_size = center_and_size(reference)
                    current, target = [*center, *size], [*target_center, *target_size]
                    for i in axes:
                        current[i] = target[i]
                    fixed.append(dict(row, bbox=from_center(current[:2], current[2:])))
                else:
                    fixed.append(row)
            results[model][mode] = grenade_scores(gt, fixed, by_rec)
            if mode == 'original':
                archived = read(path.with_name('metrics.json'))['per_class']['incindiary_grenade']['mAP']
                assert abs(results[model][mode]['all']['mAP']-archived) < 1e-12
    dump(OUTPUT / 'localization-axis-oracle.json', dict(val_gt_sha256=digest(VAL_GT), models=results))


def stage_probe(repo):
    import torch
    from mmengine.config import Config
    from mmengine.dataset import Compose, pseudo_collate
    from mmengine.utils import import_modules_from_strings
    from mmdet.registry import MODELS
    from mmdet.utils import register_all_modules
    from mmdet.structures.bbox import bbox_overlaps

    torch.set_num_threads(4)
    sys.path[:0] = [str(repo), str(ROOT / 'tools/baselines')]
    register_all_modules()
    model_dir = RUN / 'camera-localization-followup/affine'
    status = read(model_dir / 'status.json')
    assert status['steps'] == 968 and status['val_gt_sha256'] == digest(VAL_GT)
    path = model_dir / 'raw.pth'
    assert digest(path) == status['raw_sha256']
    config_path = model_dir / 'resolved_config.py'
    cfg = Config.fromfile(str(config_path), import_custom_modules=False)
    import_modules_from_strings(**cfg.custom_imports)
    assert cfg.test_dataloader is None
    model = MODELS.build(cfg.model)
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    identity = ckpt['workflow_weight_identity']
    assert identity['kind'] == 'raw' and identity['epoch'] == 2 and identity['parent_sha256'] == status['checkpoint_sha256']
    model.load_state_dict(ckpt['state_dict'], strict=True)
    model.eval()
    transform = Compose(cfg.test_pipeline)
    head = model.camera_head
    default_cfg = head.test_cfg
    assert default_cfg.score_thr == .01 and default_cfg.nms.iou_threshold == .65 and default_cfg.max_per_img == 100
    unfiltered_cfg = default_cfg.copy()
    unfiltered_cfg.score_thr = 0.
    val = [r for r in read(DATA / 'camera-val-dataset.json') if r['labels_camera'] == [GRENADE-1]]
    assert len(val) == 469
    archived_path = model_dir / 'monitor_val_actual_raw_epoch002/predictions.json'
    archived = defaultdict(list)
    for row in read(archived_path):
        if row['category_id'] == GRENADE:
            archived[row['image_id']].append(row)
    records = []
    for start in range(0, len(val), 8):
        rows = val[start:start+8]
        packed = []
        for row in rows:
            fp = DATA / row['fp_camera']
            assert digest(fp) == row['source_image_sha256']
            packed.append(transform(dict(row, fp_camera=str(fp))))
        with torch.inference_mode():
            data = model.data_preprocessor(pseudo_collate(packed), training=False)
            samples = data['data_samples']['camera']
            metas = [sample.metainfo for sample in samples]
            outputs = head(model.extract_camera_feat(data['inputs']['camera']))
            before = head.predict_by_feat(*outputs, batch_img_metas=metas, cfg=unfiltered_cfg, rescale=True, with_nms=False)
            after = head.predict_by_feat(*outputs, batch_img_metas=metas, cfg=default_cfg, rescale=True, with_nms=True)
        for row, sample, pre, post in zip(rows, samples, before, after):
            assert sample.scale_factor == (1., 1.) and len(pre.bboxes) == 8400
            original = sample.gt_instances.bboxes
            overlaps = bbox_overlaps(pre.bboxes, original).flatten()
            assert torch.isfinite(overlaps).all()
            same_class = pre.labels == GRENADE-1
            stages = dict(
                decoded_any_label=float(overlaps.max()),
                decoded_correct_label=float(overlaps[same_class].max()) if same_class.any() else 0.,
                correct_label_score_001=float(overlaps[same_class & (pre.scores >= .01)].max())
                if (same_class & (pre.scores >= .01)).any() else 0.,
            )
            candidates = post.bboxes[post.labels == GRENADE-1]
            stages['after_nms'] = float(bbox_overlaps(candidates, original).max()) if len(candidates) else 0.
            archived_best = max((iou(p['bbox'], row['boxes_camera'][0])
                                 for p in archived[row['coco_camera_image_id']]), default=0.)
            assert abs(stages['after_nms']-archived_best) < .002
            assert all(right <= left+1e-6 for left, right in zip(list(stages.values()), list(stages.values())[1:]))
            records.append(dict(sample=row['sample_id'], recording=row['recording'], stages=stages, archived=archived_best))
        if start % 96 == 0:
            print(f'Checked {len(records)}/{len(val)} frames', flush=True)

    def counts(group):
        stages = next(iter(group))['stages'].keys()
        return {str(t): {
            **{stage: sum(r['stages'][stage] >= t for r in group) for stage in stages},
            'archived': sum(r['archived'] >= t for r in group),
        } for t in THRESHOLDS}

    per_rec = {rec: counts([r for r in records if r['recording'] == rec]) for rec in
               sorted({r['recording'] for r in records})}
    dump(OUTPUT / 'localization-nms-stages.json', dict(
        val_gt_sha256=digest(VAL_GT), config_sha256=digest(config_path), raw_sha256=status['raw_sha256'],
        archived_predictions_sha256=digest(archived_path), frames=records, counts=counts(records),
        max_after_nms_iou_difference=max(abs(r['archived']-r['stages']['after_nms']) for r in records),
        per_recording=per_rec, device='CPU'))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path)
    args = parser.parse_args()
    if args.repo:
        stage_probe(args.repo.resolve())
    else:
        axis_oracle()
