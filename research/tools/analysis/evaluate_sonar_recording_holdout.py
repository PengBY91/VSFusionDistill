"""Score a locked sonar student on the 110049 development recording."""

from collections import defaultdict
from copy import deepcopy
import sys

from evaluate_sonar_test885 import checked_split
from prepare_scene_baselines import dump, sha
from recording_holdout_110049 import HOLDOUT_COUNT, RECORDING
from recording_repartition_runtime import read


def box_iou(a, b):
    width = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    height = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    overlap = width * height
    return overlap / (a[2] * a[3] + b[2] * b[3] - overlap)


def coverage(coco, predictions):
    by_image = defaultdict(list)
    ground_truth = {a['image_id']: a for a in coco['annotations']}
    for p in predictions:
        assert p['image_id'] in ground_truth and min(p['bbox'][2:]) >= 0
        by_image[p['image_id']].append(p)
    rows = []
    for im in coco['images']:
        candidates = sorted(by_image[im['id']], key=lambda p: -p['score'])
        truth = ground_truth[im['id']]
        same_class = [p for p in candidates if p['category_id'] == truth['category_id']]
        best = max((box_iou(p['bbox'], truth['bbox']) for p in same_class), default=0.)
        first = candidates[0] if candidates else None
        top_iou = box_iou(first['bbox'], truth['bbox']) if first else 0.
        top_same_class = bool(first and first['category_id'] == truth['category_id'])
        rows.append(dict(sample=im['sample'], image_id=im['id'], n_candidates=len(candidates),
                         best_same_class_iou=best, top1_iou=top_iou, top1_same_class=top_same_class))
    return dict(images=len(rows), best75=sum(r['best_same_class_iou'] >= .75 for r in rows),
                top75=sum(r['top1_iou'] >= .75 and r['top1_same_class'] for r in rows),
                best90=sum(r['best_same_class_iou'] >= .90 for r in rows),
                below_top75=sum(r['best_same_class_iou'] >= .75 and (r['top1_iou'] < .75 or not r['top1_same_class'])
                                for r in rows), rows=rows)


def evaluate(train, data, repo, output, weight_lock, key, holdout_freeze):
    sys.path.insert(0, str(repo))
    import torch
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmengine.runner import Runner
    from mmengine.utils import import_modules_from_strings
    from mmdet.registry import MODELS
    from mmdet.utils import register_all_modules

    from aodet.cuda_compat import install_nms_cpu_fallback
    from camera_baseline_runtime import evaluate_val
    from run_camera_coverage_contrast import high_iou

    status = read(train / 'status.json')
    hashes = read(weight_lock)['models'][key]
    for name, expected in hashes.items():
        assert sha(train / name) == expected, (train, name)
    assert status['raw_sha256'] == hashes['raw_epoch_50.pth']
    index, gt, ledger = checked_split(data, 'holdout', HOLDOUT_COUNT, sha(holdout_freeze))
    frozen = read(holdout_freeze)
    coco = read(gt)
    assert [im['sample'] for im in coco['images']] == frozen['membership']['holdout']
    assert [im['id'] for im in coco['images']] == frozen['heldout_sonar_coco_ids']
    assert {im['recording'] for im in coco['images']} == {RECORDING}
    assert {a['category_id'] for a in coco['annotations']} == {2}

    cfg = Config.fromfile(str(train / 'resolved_config.py'), import_custom_modules=False)
    assert cfg.model.camera_head is cfg.model.fused_sonar_head is None
    settings = cfg.model.test_cfg
    assert (settings.score_thr, settings.nms.iou_threshold, settings.max_per_img) == (.01, .65, 100)
    spec = deepcopy(next((h.val_spec for h in cfg.custom_hooks if h.type == 'RankKDSonarValHook'),
                         cfg.train_dataloader))
    assert spec.dataset.type == 'SceneSingleModalDataset'
    assert tuple(spec.dataset.pipeline[1].sonar_size) == (640, 640) and spec.dataset.pipeline[1].keep_ratio
    spec.dataset.ann_file = str(index)
    spec.sampler.shuffle = False
    spec.num_workers = 0
    spec.persistent_workers = False

    torch.set_num_threads(4)
    register_all_modules()
    import_modules_from_strings(**cfg.custom_imports)
    init_default_scope(cfg.default_scope)
    install_nms_cpu_fallback()
    model = MODELS.build(cfg.model)
    raw = torch.load(train / 'raw_epoch_50.pth', map_location='cpu', weights_only=True)
    meta = raw['workflow_weight_identity']
    assert (meta['kind'], meta['epoch'], meta['parent_sha256']) == ('raw', 50, status['checkpoint_sha256'])
    assert meta['verified_against_live_models']
    model.load_state_dict(raw['state_dict'], strict=True)
    model.cuda()
    ids = set(frozen['heldout_sonar_coco_ids'])
    seen = set()

    class SonarAdapter:
        def eval(self):
            model.eval()

        def test_step(self, batch):
            camera = batch.get('img_camera')
            assert camera is None or all(item is None for item in camera)
            samples = model.test_step(batch)['sonar_uncoupled']
            for sample in samples:
                image_id = sample.coco_image_id
                assert image_id in ids and image_id not in seen
                seen.add(image_id)
                pred = sample.pred_instances
                assert len(pred) <= 100 and torch.isfinite(pred.bboxes).all() and torch.isfinite(pred.scores).all()
                assert ((0 <= pred.labels) & (pred.labels < 3)).all()
            return {'camera': samples}

    output.mkdir(parents=True)
    loader = Runner.build_dataloader(spec, seed=0)
    assert len(loader.dataset) == HOLDOUT_COUNT
    result = evaluate_val(SonarAdapter(), loader, gt, output)
    assert seen == ids and result['counts']['images'] == result['counts']['gt'] == HOLDOUT_COUNT
    assert result['pooled']['AP75'] == result['per_class']['mortar_shell']['AP75']
    pred_path = output / 'predictions.json'
    predictions = read(pred_path)
    high = high_iou(gt, pred_path) if predictions else {'AP90': 0., 'AP95': 0.}
    dump(output / 'summary.json', dict(recording=RECORDING, key=key, weights_sha256=hashes,
         dataset_sha256=ledger, gt_sha256=sha(gt), predictions_sha256=sha(pred_path),
         pooled={**result['pooled'], **high}, candidates=coverage(coco, predictions)))
