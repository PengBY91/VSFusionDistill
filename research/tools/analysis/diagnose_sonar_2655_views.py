"""Run fixed Train/Val diagnostics for optical variants, sonar flip, and late fusion."""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
import random
from statistics import mean
import sys


def run(args):
    sys.path.insert(0, str(args.repo))
    import numpy as np
    import torch
    from mmengine.config import Config
    from mmengine.dataset import pseudo_collate
    from mmengine.registry import init_default_scope
    from mmengine.runner import Runner
    from mmengine.utils import import_modules_from_strings
    from mmdet.registry import MODELS
    from mmdet.utils import register_all_modules
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    from aodet.cuda_compat import install_nms_cpu_fallback
    from evaluate_sonar_test885 import checked_split
    from prepare_scene_baselines import CLASSES, dump, sha
    from rank_kd_runtime import select_confident, select_first
    from recording_repartition_runtime import read
    from run_camera_teacher_6_2_2 import GPU

    torch.set_num_threads(4)
    assert torch.cuda.get_device_name(0) == GPU
    register_all_modules()
    install_nms_cpu_fallback()
    output = args.output
    output.mkdir()
    train_dirs = {g: path / f'{g}/train' for g, path in (('a', args.ab), ('c', args.tc))}
    train_dirs['camera'] = args.camera / 'train'
    status = {g: read(path / 'status.json') for g, path in train_dirs.items()}
    val_root = args.tc / 'data'
    source_freeze = status['a']['source_freeze_sha256']
    assert status['c']['source_freeze_sha256'] == status['camera']['identity']['source_freeze_sha256'] == source_freeze
    val_index, val_gt, _ = checked_split(val_root, 'val', 885, source_freeze)

    def load(group):
        train = train_dirs[group]
        assert status[group]['status'] == 'completed' and status[group]['updates'] == 16600
        cfg = Config.fromfile(str(train / 'resolved_config.py'), import_custom_modules=False)
        import_modules_from_strings(**cfg.custom_imports)
        init_default_scope(cfg.default_scope)
        path = train / 'raw_epoch_50.pth'
        assert sha(path) == status[group]['raw_sha256']
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        identity = checkpoint['workflow_weight_identity']
        assert identity['kind'] == 'raw' and identity['epoch'] == 50
        assert identity['parent_sha256'] == status[group]['checkpoint_sha256']
        model = MODELS.build(cfg.model)
        model.load_state_dict(checkpoint['state_dict'], strict=True)
        return model.cuda().requires_grad_(False).eval(), cfg

    camera, cfg = load('camera')
    camera_data = args.camera / 'data'
    ledger_path = camera_data / 'files-sha256.json'
    assert sha(ledger_path) == status['camera']['identity']['camera_data_sha256']
    camera_ledger = read(ledger_path)
    camera_index = camera_data / 'camera-train-dataset.json'
    assert sha(camera_index) == camera_ledger[camera_index.name]
    camera_spec = deepcopy(cfg.train_dataloader.dataset)
    camera_spec.ann_file = str(camera_index)
    from mmdet.registry import DATASETS
    dataset = DATASETS.build(camera_spec)
    by_class = defaultdict(list)
    for i, row in enumerate(dataset.data_list):
        by_class[row['labels_camera'][0]].append(i)
    rng = random.Random(0)
    indices = [i for label in sorted(by_class) for i in rng.sample(by_class[label], 48)]
    cases = (('original', 1.0), ('darker', .85), ('brighter', 1.15))
    optical_rows = []
    for offset in range(0, len(indices), 8):
        subset = indices[offset:offset + 8]
        for index in subset:
            path = Path(dataset.data_list[index]['fp_camera'])
            assert sha(path) == camera_ledger[path.relative_to(camera_data).as_posix()]
        batch = pseudo_collate([dataset[i] for i in subset])
        labels = [sample.gt_instances.labels.item() for sample in batch['data_samples_camera']]
        rows = [dict(sample_id=sid, label=label) for sid, label in zip(batch['sample_id'], labels, strict=True)]
        for name, factor in cases:
            views = []
            for image, sample in zip(batch['img_camera'], batch['data_samples_camera'], strict=True):
                height, width = sample.img_shape
                view = image.copy()
                crop = image[:, :height, :width].astype(np.float32)
                view[:, :height, :width] = np.clip(crop * factor, 0, 255).astype(image.dtype)
                views.append(view)
            with torch.no_grad():
                pack = camera.data_preprocessor({**batch, 'img_camera': views}, training=False)
                samples = pack['data_samples']['camera']
                head = camera.camera_head
                responses = head(camera.extract_camera_feat(pack['inputs']['camera']))
                (_, logits), ranked = select_first(head, responses, samples, diagnostic=True)
                _, _, candidates = select_confident(head, responses, samples, minimum_objectness=.10)
                probabilities = (logits / 2).softmax(dim=1).cpu()
            assert torch.isfinite(probabilities).all()
            for row, response, probability, count in zip(rows, ranked, probabilities, candidates.tolist(), strict=True):
                assert row['sample_id'] == response['sample_id']
                row[name] = dict(iou=response['iou'], objectness=response['objectness'], candidates=count,
                                 predicted_class=probability.argmax().item(), class_probability=probability[row['label']].item())
        optical_rows.extend(rows)
    del camera

    def optical_summary(rows, name):
        return dict(count=len(rows), hits=sum(row[name]['iou'] >= .5 for row in rows),
                    classification_changes=sum(row[name]['predicted_class'] != row['original']['predicted_class'] for row in rows),
                    mean_objectness=mean(row[name]['objectness'] for row in rows),
                    mean_true_class_probability=mean(row[name]['class_probability'] for row in rows),
                    mean_candidates=mean(row[name]['candidates'] for row in rows))

    optical = {name: dict(pooled=optical_summary(optical_rows, name), per_class={
        cls: optical_summary([row for row in optical_rows if row['label'] == label], name)
        for label, cls in enumerate(CLASSES)}) for name, _ in cases}
    dump(output / 'optical-train-probe.json', dict(summary=optical, rows=optical_rows))

    gt = COCO(str(val_gt))
    ids = list(gt.imgs)
    fields = ('mAP', 'AP50', 'AP75', 'APsmall', 'APmedium', 'APlarge', 'AR1', 'AR10', 'AR100',
              'ARsmall', 'ARmedium', 'ARlarge')

    def score(predictions):
        assert all(p['image_id'] in gt.imgs for p in predictions)
        with redirect_stdout(StringIO()):
            detections = gt.loadRes(deepcopy(predictions))

            def stats(cats):
                evaluator = COCOeval(gt, detections, 'bbox')
                evaluator.params.catIds = cats
                evaluator.evaluate()
                evaluator.accumulate()
                evaluator.summarize()
                return dict(zip(fields, evaluator.stats.tolist(), strict=True))

            return dict(pooled=stats(sorted(gt.cats)), per_class={c['name']: stats([i]) for i, c in gt.cats.items()})

    def archived(group, name):
        return read(train_dirs[group] / 'monitor_val_actual_raw_epoch050' / name)

    mirror = {}
    for group in ('a', 'c'):
        model, cfg = load(group)
        spec = deepcopy(next((h.val_spec for h in cfg.custom_hooks if h.type == 'RankKDSonarValHook'), cfg.train_dataloader))
        spec.dataset.ann_file = str(val_index)
        spec.sampler.shuffle = False
        loader = Runner.build_dataloader(spec, seed=0)
        predictions, seen = [], set()
        with torch.no_grad():
            for batch in loader:
                for image, sample in zip(batch['img_sonar'], batch['data_samples_sonar'], strict=True):
                    h, w = sample.img_shape
                    image[:, :h, :w] = image[:, :h, :w][:, :, ::-1].copy()
                for sample in model.test_step(batch)['sonar_uncoupled']:
                    image_id = sample.coco_image_id
                    assert image_id not in seen and sample.ori_shape[1] == gt.imgs[image_id]['width']
                    seen.add(image_id)
                    pred = sample.pred_instances.cpu()
                    assert torch.isfinite(pred.bboxes).all() and torch.isfinite(pred.scores).all()
                    width = sample.ori_shape[1]
                    for (x1, y1, x2, y2), value, label in zip(pred.bboxes.tolist(), pred.scores.tolist(), pred.labels.tolist(), strict=True):
                        predictions.append(dict(image_id=image_id, category_id=label + 1,
                                                bbox=[width - x2, y1, x2 - x1, y2 - y1], score=value))
        assert seen == set(ids)
        original = score(archived(group, 'predictions.json'))
        assert original['pooled'] == archived(group, 'metrics.json')['pooled']
        mirror[group] = dict(original=original, horizontal=score(predictions))
        dump(output / f'flip-{group}-predictions.json', predictions)
        del model

    camera_val = camera_data / 'camera-val-coco.json'
    assert sha(camera_val) == camera_ledger[camera_val.name]
    identity = lambda images: {im['id']: (im['sample'], im['recording']) for im in images}
    assert identity(read(camera_val)['images']) == identity(gt.imgs.values())
    best = {}
    for prediction in archived('camera', 'predictions.json'):
        image_id = prediction['image_id']
        assert image_id in gt.imgs and 0 <= prediction['score'] <= 1
        if prediction['score'] >= .5 and (image_id not in best or best[image_id]['score'] < prediction['score']):
            best[image_id] = prediction
    acoustic = archived('c', 'predictions.json')

    def rescore(associations):
        rows = []
        for row in acoustic:
            optical_det = best.get(associations.get(row['image_id']))
            if optical_det and optical_det['category_id'] != row['category_id']:
                row = {**row, 'score': row['score'] * (1 - .25 * optical_det['score'])}
            rows.append(row)
        return rows

    shuffled = random.Random(0).sample(ids, len(ids))
    assert rescore({}) == acoustic
    paired = rescore(dict(zip(ids, ids, strict=True)))
    permuted = rescore(dict(zip(ids, shuffled, strict=True)))
    fusion = dict(original=mirror['c']['original'], paired=score(paired), permuted=score(permuted),
                  missing_equals_sonar=True, confident_camera_views=len(best),
                  changed_paired_scores=sum(a['score'] != b['score'] for a, b in zip(acoustic, paired, strict=True)),
                  preserved_all_boxes=True)
    dump(output / 'fusion-paired-predictions.json', paired)
    dump(output / 'fusion-permuted-predictions.json', permuted)
    dump(output / 'summary.json', dict(gpu=GPU, plan_sha256=sha(args.plan), source_freeze_sha256=source_freeze,
         val_sha256=sha(val_gt), weight_sha256={g: s['raw_sha256'] for g, s in status.items()}, optical=optical,
         mirror=mirror, fusion=fusion))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('tc', 'ab', 'camera', 'repo', 'plan', 'output'):
        parser.add_argument(f'--{name}', type=lambda value: Path(value).resolve(), required=True)
    run(parser.parse_args())
