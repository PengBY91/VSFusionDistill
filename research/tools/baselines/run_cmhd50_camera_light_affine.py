"""Train and evaluate the light scale/translate arm of cmhd50."""
from copy import deepcopy
import json
from pathlib import Path

import cv2
import numpy as np
from mmcv.transforms import BaseTransform
from mmengine.registry import TRANSFORMS
from torch.utils.data import get_worker_info

import run_cmhd50_camera_m_teacher_lrfix as cmhd50
from prepare_scene_baselines import CLASSES, dump, sha


filename = Path(__file__).name
NAME = 'cmhd50_camera_light_affine'
SETTINGS = dict(probability=.5, scale_range=[.9, 1.1], translate_fraction=.05, seed=0)


def warp(image, boxes, scale, dx, dy):
    height, width = image.shape[:2]
    tx = (1 - scale) * width / 2 + dx
    ty = (1 - scale) * height / 2 + dy
    transformed = [[scale * x + tx, scale * y + ty, scale * w, scale * h]
                   for x, y, w, h in boxes]
    if any(x < 0 or y < 0 or x + w > width or y + h > height for x, y, w, h in transformed):
        return image, boxes, 'boundary_fallback'
    matrix = np.array([[scale, 0., tx], [0., scale, ty]], dtype=np.float64)
    warped = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114))
    return warped, transformed, 'applied'


@TRANSFORMS.register_module()
class CMHD50CameraLightAffine(BaseTransform):
    def __init__(self, probability, scale_range, translate_fraction, seed):
        self.probability = probability
        self.scale_range = scale_range
        self.translate_fraction = translate_fraction
        self.seed = seed
        self.generators = {}
        self.last_outcome = None

    def transform(self, results):
        worker = get_worker_info()
        stream = 0 if worker is None else worker.id + 1
        if stream not in self.generators:
            self.generators[stream] = np.random.default_rng([self.seed, stream])
        rng = self.generators[stream]
        self.last_outcome = 'skipped'
        if rng.random() < self.probability:
            image = results['img_camera']
            height, width = image.shape[:2]
            dx, dy = rng.uniform(-self.translate_fraction, self.translate_fraction, size=2)
            image, boxes, self.last_outcome = warp(
                image, results['boxes_camera'], rng.uniform(*self.scale_range), dx * width, dy * height)
            results.update(img_camera=image, boxes_camera=boxes)
        return results


def read(path):
    return json.loads(path.read_bytes())


def configure(cfg, args):
    from mmengine.config import Config

    reference = args.work_dir.parent / 'inputs' / 'baseline'
    a = Config.fromfile(str(reference / 'resolved_config.py'), import_custom_modules=False)
    for key in ('model', 'optim_wrapper', 'param_scheduler', 'train_cfg', 'randomness', 'test_pipeline',
                'train_dataloader', 'default_hooks', 'custom_hooks'):
        assert cfg[key] == a[key], f'A/B configuration mismatch before augmentation: {key}'
    status = read(reference / 'status.json')
    assert all(sha(args.repo / name) == digest for name, digest in status['source_sha256'].items())

    transform = dict(type='CMHD50CameraLightAffine', **SETTINGS)
    cfg.train_dataloader.dataset.pipeline.insert(1, transform)
    cfg.train_pipeline = deepcopy(cfg.train_dataloader.dataset.pipeline)
    cfg.optim_wrapper.clip_grad.error_if_nonfinite = True
    for hook in cfg.custom_hooks:
        if hook['type'] == 'WeakCoverageTeacherValHook':
            hook['use_test_pipeline'] = True
    cfg.experiment_name = NAME
    cfg.custom_imports.imports.append('run_cmhd50_camera_light_affine')
    cfg.known_deviations.augmentation = SETTINGS
    cfg.known_deviations.paper_unspecified = cfg.known_deviations.paper_unspecified.replace(
        'no augmentation', 'light scale/translate')


def verified_diagnostic(out):
    data = out.parent / 'inputs' / '120912'
    proof = read(data / 'freeze.json')
    assert proof['count'] == 683
    assert sha(data / 'camera-coco.json') == proof['gt_sha256']
    assert sha(data / 'camera-dataset.json') == proof['dataset_sha256']
    assert sha(data / 'source-ledger.json') == proof['ledger_sha256']
    ledger = read(data / 'source-ledger.json')
    assert len(ledger) == len({row['path'] for row in ledger}) == 683
    assert all(sha(data / row['path']) == row['image_sha256'] for row in ledger)
    assert sha(cmhd50.DATA / 'trainval-members.json') == proof['trainval_members_sha256']
    baseline = out.parent / 'inputs' / 'baseline'
    verification = read(baseline / '120912-verification.json')
    assert verification['freeze_sha256'] == sha(data / 'freeze.json')
    assert verification['export_sha256'] == proof['models']['50']['export_sha256']
    assert sha(baseline / 'resolved_config.py') == verification['config_sha256']
    assert read(baseline / 'completion-verification.json')['identities']['raw']['export_sha256'] == verification['export_sha256']
    return data, proof, verification


def preflight(runner, args, out):
    from mmengine.runner import Runner

    image = np.zeros((360, 640, 3), dtype=np.uint8)
    image[100:120, 100:120] = 255
    boxes = [[100, 100, 20, 20]]
    unchanged, same_boxes, _ = warp(image, boxes, 1., 0., 0.)
    assert np.array_equal(unchanged, image) and same_boxes == boxes
    shifted, new_boxes, outcome = warp(image, boxes, 1., 12., -6.)
    assert outcome == 'applied' and new_boxes == [[112., 94., 20., 20.]]
    assert np.array_equal(shifted[94:114, 112:132], image[100:120, 100:120])
    assert np.all(shifted[:, 0] == 114)
    edge_boxes = [[0, 0, 20, 20]]
    original, retained, outcome = warp(image, edge_boxes, 1., -1., 0.)
    assert original is image and retained is edge_boxes and outcome == 'boundary_fallback'
    verified_diagnostic(out)

    spec = deepcopy(runner.cfg.train_dataloader)
    spec.update(num_workers=0, persistent_workers=False)
    dataset = Runner.build_dataloader(spec, seed=0).dataset
    load, transform = dataset.pipeline.transforms[:2]
    replay = CMHD50CameraLightAffine(**SETTINGS)
    counts = {'skipped': 0, 'applied': 0, 'boundary_fallback': 0}
    previews = {}
    for index in range(len(dataset)):
        row = load(dataset.get_data_info(index))
        before = row['boxes_camera']
        actual = transform(dict(row))
        expected = replay(dict(row))
        outcome = transform.last_outcome
        assert outcome == replay.last_outcome and actual['boxes_camera'] == expected['boxes_camera']
        assert np.array_equal(actual['img_camera'], expected['img_camera'])
        counts[outcome] += 1
        label = row['labels_camera'][0]
        if outcome == 'applied' and label not in previews:
            panels = []
            for frame, box in [(row['img_camera'], before[0]), (actual['img_camera'], actual['boxes_camera'][0])]:
                panel = frame.copy()
                x, y, width, height = box
                cv2.rectangle(panel, (round(x), round(y)), (round(x + width), round(y + height)), (0, 255, 0), 2)
                panels.append(panel)
            previews[label] = row['sample_id']
            # imencode + tofile also supports workspaces with non-ASCII paths on Windows.
            written, encoded = cv2.imencode('.jpg', np.hstack(panels))
            assert written
            encoded.tofile(out / f'augmentation-class-{label}.jpg')
    assert set(previews) == {0, 1, 2} and counts['applied'] > 0
    return dict(preflight_draws=counts, examples=previews, replay_matches=True, xywh_and_fallback_verified=True)


def boxes_diagnostic(annotations, predictions):
    best = {}
    for pred in predictions:
        key = pred['image_id']
        if pred['category_id'] == 3 and (key not in best or pred['score'] > best[key]['score']):
            best[key] = pred
    rows = []
    for ann in annotations:
        key = ann['image_id']
        if key not in best:
            rows.append(dict(image_id=key, iou=None))
            continue
        x, y, w, h = ann['bbox']
        px, py, pw, ph = best[key]['bbox']
        area = max(0, min(x + w, px + pw) - max(x, px)) * max(0, min(y + h, py + ph) - max(y, py))
        rows.append(dict(image_id=key, iou=area / (w*h + pw*ph - area), width_ratio=pw/w, height_ratio=ph/h,
                         signed_edges=[px-x, py-y, px+pw-x-w, py+ph-y-h]))
    matched = [row for row in rows if row['iou'] is not None]
    summary = dict(images_with_grenade_prediction=len(matched))
    if matched:
        summary['iou_p10_median_p90'] = np.quantile([row['iou'] for row in matched], [.1, .5, .9]).tolist()
        summary['median_signed_edges'] = np.median([row['signed_edges'] for row in matched], axis=0).tolist()
        for key in ('width_ratio', 'height_ratio'):
            summary[f'median_{key}'] = float(np.median([row[key] for row in matched]))
    return rows, summary


def evaluate(runner, loader, val_metrics, out):
    import torch
    from mmengine.runner import Runner
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from camera_baseline_runtime import evaluate_val

    data, proof, a = verified_diagnostic(out)
    gt_path = data / 'camera-coco.json'
    settings = runner.cfg.model.test_cfg
    assert (settings.score_thr, settings.nms.iou_threshold, settings.max_per_img) == (
        proof['score_thr'], proof['nms_iou'], proof['max_dets'])
    spec = loader('val', False)
    spec['dataset']['ann_file'] = str(data / 'camera-dataset.json')
    expected_ids = {row['id'] for row in read(gt_path)['images']}
    seen = set()

    class CameraEvaluator:
        def eval(self):
            runner.model.eval()

        def test_step(self, batch):
            output = runner.model.test_step(batch)
            for sample in output['camera']:
                key = sample.metainfo['coco_image_id']
                assert key in expected_ids and key not in seen
                seen.add(key)
                predictions = sample.pred_instances
                assert torch.isfinite(predictions.bboxes).all() and torch.isfinite(predictions.scores).all()
                assert ((predictions.labels >= 0) & (predictions.labels < 3)).all()
            return output

    target = out / 'diagnostic_120912_actual_raw_epoch50'
    b_results = evaluate_val(CameraEvaluator(), Runner.build_dataloader(spec, seed=0), gt_path, target)
    assert seen == expected_ids and len(seen) == proof['count']
    predictions = read(target / 'predictions.json')
    truth = COCO(str(gt_path))
    if predictions:
        detected = truth.loadRes(predictions)
    else:
        detected = COCO()
        detected.dataset = dict(images=truth.dataset['images'], categories=truth.dataset['categories'], annotations=[])
        detected.createIndex()
    calc = COCOeval(truth, detected, 'bbox')
    calc.params.catIds = [3]
    calc.evaluate()
    calc.accumulate()
    b = {f'AP{round(t * 100)}': float(p[p >= 0].mean())
         for t, p in zip(calc.params.iouThrs, calc.eval['precision'][:, :, 0, 0, 2])}
    b['AP'] = b_results['per_class'][CLASSES[2]]['mAP']

    rows, b_boxes = boxes_diagnostic(truth.dataset['annotations'], predictions)
    b.update(b_boxes)
    dump(target / 'per-image.json', rows)

    baseline = out.parent / 'inputs' / 'baseline'
    a_predictions = read(baseline / '120912-predictions.json')
    assert len(a_predictions) == a['finite_prediction_count']
    _, a_boxes = boxes_diagnostic(truth.dataset['annotations'], a_predictions)
    assert abs(a_boxes['iou_p10_median_p90'][1] - a['iou_median']) < 1e-12
    a.update(a_boxes)
    previous_val = read(baseline / 'completion-verification.json')['metrics']
    assert previous_val['counts']['images'] == val_metrics['counts']['images'] == 535
    changes = {key: b[key] - a[key] for key in ('AP', 'AP75', 'AP85', 'AP90', 'AP95')}
    changes['val_mAP'] = val_metrics['pooled']['mAP'] - previous_val['pooled']['mAP']
    summary = dict(a_120912={key: a[key] for key in b if key in a}, b_120912=b, changes=changes,
                   a_val_mAP=previous_val['pooled']['mAP'], b_val_mAP=val_metrics['pooled']['mAP'],
                   gate_passed=changes['AP'] >= .01 and changes['AP90'] >= .02 and changes['val_mAP'] >= -.005,
                   test_read=False)
    dump(out / 'ab-comparison.json', summary)
    return summary


if __name__ == '__main__':
    import sys

    # Config custom_imports must resolve the already registered transform in this process.
    sys.modules['run_cmhd50_camera_light_affine'] = sys.modules[__name__]
    cmhd50.main(variant=sys.modules[__name__])
