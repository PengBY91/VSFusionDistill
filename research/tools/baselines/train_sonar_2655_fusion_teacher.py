"""Fit a two-input score head on frozen camera-M and sonar-M responses."""

from argparse import ArgumentParser
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
import random
import sys


def run(args):
    sys.path.insert(0, str(args.repo))
    import torch
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmengine.runner import Runner
    from mmengine.utils import import_modules_from_strings
    from mmdet.registry import MODELS
    from mmdet.utils import register_all_modules
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from torch.nn import functional as F
    from torchvision.ops import batched_nms, box_iou

    from evaluate_sonar_test885 import checked_split
    from prepare_scene_baselines import dump, sha
    from rank_kd_runtime import RankKDHook
    from recording_repartition_runtime import read
    from run_camera_teacher_6_2_2 import COUNTS, GPU
    from sonar_2655_combinations_runtime import FusionHead, acoustic_candidates

    assert torch.cuda.get_device_name(0) == GPU
    torch.set_num_threads(4)
    torch.manual_seed(0)
    register_all_modules()
    args.output.mkdir()

    def frozen_model(root):
        status = read(root / 'status.json')
        weight = root / 'raw_epoch_50.pth'
        assert status['status'] == 'completed' and status['updates'] == 16600
        assert sha(weight) == status['raw_sha256']
        cfg = Config.fromfile(str(root / 'resolved_config.py'), import_custom_modules=False)
        import_modules_from_strings(**cfg.custom_imports)
        init_default_scope(cfg.default_scope)
        saved = torch.load(weight, map_location='cpu', weights_only=True)
        identity = saved['workflow_weight_identity']
        assert (identity['kind'], identity['epoch'], identity['parent_sha256']) == ('raw', 50, status['checkpoint_sha256'])
        model = MODELS.build(cfg.model)
        model.load_state_dict(saved['state_dict'], strict=True)
        return model.cuda().requires_grad_(False).eval(), status

    sonar, sonar_status = frozen_model(args.tc / 't/train')
    optical, optical_status = frozen_model(args.camera / 'train')
    source = sonar_status['source_freeze_sha256']
    assert optical_status['identity']['source_freeze_sha256'] == source
    config = Config.fromfile(str(args.tc / 'c/train/resolved_config.py'), import_custom_modules=False)
    import_modules_from_strings(**config.custom_imports)
    rank = RankKDHook(optical, [], minimum_objectness=.10)
    camera_data = args.camera / 'data'
    camera_index = camera_data / 'files-sha256.json'
    camera_ledger = read(camera_index)
    assert sha(camera_index) == optical_status['identity']['camera_data_sha256']

    @torch.no_grad()
    def collect(role):
        spec = deepcopy(config.train_dataloader)
        spec.sampler.shuffle = args.preflight
        sonar_path, gt_path, ledger = checked_split(args.tc / 'data', role, COUNTS[role], source)
        assert ledger == sonar_status['dataset_sha256']
        camera_path = camera_data / f'camera-{role}-dataset.json'
        assert sha(camera_path) == camera_ledger[camera_path.name]
        camera_rows = read(camera_path)
        assert [(r['sample_id'], r['recording'], r['labels_camera']) for r in camera_rows] == [
            (r['sample_id'], r['recording'], r['labels_sonar']) for r in read(sonar_path)]
        for row in camera_rows:
            name = row['fp_camera']
            assert sha(camera_data / name) == camera_ledger[name]
        spec.dataset.ann_file = str(sonar_path)
        spec.dataset.camera_dataset.ann_file = str(camera_path)
        dataloader = Runner.build_dataloader(spec, seed=0)
        rows = []
        for batch in dataloader:
            ids = batch['sample_id']
            obj, cls, optical_counts = rank.teacher_forward(batch.pop('teacher_batch'), ids)
            camera_logits = torch.cat((obj[:, :1], cls[:, 0]), dim=-1)
            candidates, counts, samples, boxes = acoustic_candidates(sonar, batch, decode=True)
            for s, acoustic, n, camera, m, geometry in zip(samples, candidates, counts.tolist(), camera_logits,
                                                           optical_counts.tolist(), boxes, strict=True):
                height, width = s.img_shape
                positions = geometry[:n].clone()
                positions[:, [0, 2]] = positions[:, [0, 2]].clamp(0, width)
                positions[:, [1, 3]] = positions[:, [1, 3]].clamp(0, height)
                row = dict(sample=s.sample_id, image=s.coco_image_id, sonar=acoustic[:n], box=positions,
                           camera=camera, has_camera=bool(m), scale=s.scale_factor)
                if role == 'train':
                    row['object'] = (box_iou(positions, s.gt_instances.bboxes).flatten() >= .50).float()
                    row['label'] = s.gt_instances.labels.item()
                rows.append(row)
            if args.preflight and len(rows) >= 256:
                break
        expected = [r['sample_id'] for r in camera_rows]
        actual = [r['sample'] for r in rows]
        if args.preflight:
            assert len(actual) == len(set(actual)) == 256 and set(actual).issubset(expected)
        else:
            assert actual == expected
        return rows, gt_path

    rows, _ = collect('train')
    qualifying = [r for r in rows if r['has_camera'] and len(r['sonar'])]
    base = torch.cat([r['sonar'] for r in qualifying])
    camera = torch.cat([r['camera'].expand_as(r['sonar']) for r in qualifying])
    objects = torch.cat([r['object'] for r in qualifying])
    labels = torch.cat([torch.full_like(r['object'], r['label'], dtype=torch.long) for r in qualifying])
    print(f'candidate supervision: {len(rows)} images, {int(objects.sum())} positive / {len(objects)} total candidates', flush=True)
    assert objects.sum() > 0 and len(objects) > objects.sum()
    assert torch.isfinite(base).all() and torch.isfinite(camera).all()
    fusion = FusionHead().cuda()
    optimizer = torch.optim.Adam(fusion.parameters(), lr=.003)
    curve = []
    for epoch in range(1 if args.preflight else 20):
        total = 0.
        for idx in torch.randperm(len(base), device=base.device).split(256):
            residual = fusion.residual(base[idx], None if args.acoustic_only else camera[idx])
            logits = base[idx] + residual
            positive = objects[idx] > 0
            loss = (F.binary_cross_entropy_with_logits(logits[:, 0], objects[idx])
                    + (F.cross_entropy(logits[:, 1:], labels[idx], reduction='none') * positive).sum()
                    / positive.sum().clamp_min(1) + .005 * residual.square().mean())
            assert torch.isfinite(loss)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            assert all(torch.isfinite(param.grad).all() for param in fusion.parameters())
            optimizer.step()
            total += float(loss.detach()) * len(idx)
        curve.append(total / len(base))
        print(f'fusion teacher epoch {epoch + 1}/20, loss={curve[-1]:.5f}', flush=True)
    assert any(torch.count_nonzero(p) for p in fusion.parameters())
    if args.acoustic_only:
        assert torch.count_nonzero(fusion.weight[:, 4:]) == 0
    if args.preflight:
        dump(args.output / 'summary.json', dict(status='preflight_passed', images=len(rows), train_candidates=len(objects),
                                                 positives=int(objects.sum()), loss=curve[-1]))
        return
    fusion.requires_grad_(False).eval()
    val, gt_path = collect('val')
    assert len(val) == 885

    @torch.no_grad()
    def predictions(camera_rows=None, *, acoustic_calibration=False):
        result = []
        sources = [None] * len(val) if camera_rows is None else camera_rows
        for row, view in zip(val, sources, strict=True):
            logits = row['sonar']
            if view is not None and view['has_camera']:
                logits = logits + fusion.residual(logits, view['camera'].expand_as(logits))
            if acoustic_calibration:
                logits = logits + fusion.residual(logits, None)
            boxes = row['box']
            probability, label = logits[:, 1:].sigmoid().max(dim=1)
            score = probability * logits[:, 0].sigmoid()
            keep = (score >= .01) & (logits[:, 0].sigmoid() >= .10) & ((boxes[:, 2:] - boxes[:, :2]) > 0).all(dim=1)
            boxes, score, label = boxes[keep], score[keep], label[keep]
            retained = batched_nms(boxes.cpu(), score.cpu(), label.cpu(), .65)[:100].to(boxes.device)
            sx, sy = row['scale']
            for (x1, y1, x2, y2), value, cat in zip(boxes[retained].tolist(), score[retained].tolist(), label[retained].tolist(), strict=True):
                result.append(dict(image_id=row['image'], category_id=cat + 1, score=value,
                                   bbox=[x1 / sx, y1 / sy, (x2 - x1) / sx, (y2 - y1) / sy]))
        return result

    def score_predictions(data):
        with redirect_stdout(StringIO()):
            gt = COCO(str(gt_path))
            evaluation = COCOeval(gt, gt.loadRes(deepcopy(data)), 'bbox')
            evaluation.evaluate()
            evaluation.accumulate()
            evaluation.summarize()
        return {k: float(evaluation.stats[i]) for k, i in (('mAP', 0), ('AP50', 1), ('AP75', 2), ('AR100', 8))}

    cases = dict(acoustic_candidates=predictions())
    if args.acoustic_only:
        cases['acoustic_calibration'] = predictions(acoustic_calibration=True)
    else:
        cases.update(paired=predictions(val), permuted=predictions(random.Random(0).sample(val, len(val))))
    assert cases['acoustic_candidates'] == predictions([dict(has_camera=False)] * len(val))
    for name, data in cases.items():
        dump(args.output / f'{name}-predictions.json', data)
    path = args.output / 'fusion_teacher.pth'
    torch.save(dict(head={k: t.cpu() for k, t in fusion.state_dict().items()}, acoustic_sha256=sonar_status['raw_sha256'],
                    optical_sha256=optical_status['raw_sha256'], source_freeze_sha256=source,
                    plan_sha256=sha(args.plan), acoustic_only=args.acoustic_only), path)
    dump(args.output / 'summary.json', dict(status='completed', train_images=len(rows), val_images=len(val),
         train_candidates=len(objects), positives=int(objects.sum()), epochs=20, loss_curve=curve, acoustic_only=args.acoustic_only,
         val885={name: score_predictions(data) for name, data in cases.items()}, missing_equals_acoustic=True,
         weight_sha256=sha(path)))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--acoustic-only', action='store_true')
    for name in ('tc', 'camera', 'repo', 'output', 'plan'):
        parser.add_argument(f'--{name}', required=True, type=lambda x: Path(x).resolve())
    run(parser.parse_args())
