"""Read-only diagnostics using the deployed Train2655 paths on the 5090."""

from collections import defaultdict
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
import json
import sys


ROOT = Path('/root/wzl')
TC = ROOT / 'sonar-teacher-cmold-2655'
AB = ROOT / 'sonar-students-2655'
COMBO = ROOT / 'sonar-2655-combinations'
CAMERA = ROOT / 'camera-teacher-train2655-val885'
for base in (ROOT / 'workflow_baselines/source', TC / 'tools/baselines',
             AB / 'tools/baselines', COMBO / 'scripts'):
    sys.path.insert(0, str(base))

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

from evaluate_sonar_test885 import checked_split
from prepare_scene_baselines import sha
from rank_kd_runtime import cmold_responses, flatten_rank_inputs, select_confident
from recording_repartition_runtime import read
from sonar_2655_combinations_runtime import (
    CombinationKD, FusionHead, SonarMirror, acoustic_candidates, fused_candidates, optical_view,
)
from sonar_response_kd_runtime import response_losses


def recompute_val():
    source = read(TC / 'data/dataset-freeze.json')['source_freeze_sha256']
    train_index, _, train_ledger = checked_split(TC / 'data', 'train', 2655, source)
    val_index, gt_path, val_ledger = checked_split(TC / 'data', 'val', 885, source)
    assert train_ledger == val_ledger
    train_rows, val_rows = read(train_index), read(val_index)
    for key in ('sample_id', 'recording', 'source_image_sha256'):
        assert {row[key] for row in train_rows}.isdisjoint(row[key] for row in val_rows)
    with redirect_stdout(StringIO()):
        gt = COCO(str(gt_path))
    branches = dict(t=TC / 't', c=TC / 'c', a=AB / 'a', b=AB / 'b')
    for seed in (0, 1):
        for path in sorted((COMBO / f'seed-{seed}').iterdir()):
            if path.is_dir():
                branches[f'seed-{seed}/{path.name}'] = path
    results = {}
    for name, directory in branches.items():
        directory /= 'train'
        if not (directory / 'status.json').exists():
            continue
        state = read(directory / 'status.json')
        metrics_dir = directory / 'monitor_val_actual_raw_epoch050'
        if state['status'] != 'completed' or not (metrics_dir / 'predictions.json').exists():
            continue
        predictions = read(metrics_dir / 'predictions.json')
        assert len(gt.imgs) == len(gt.anns) == 885
        assert set(p['image_id'] for p in predictions).issubset(gt.imgs)
        assert set(p['category_id'] for p in predictions).issubset(gt.cats)
        with redirect_stdout(StringIO()):
            evaluation = COCOeval(gt, gt.loadRes(deepcopy(predictions)), 'bbox')
            evaluation.evaluate()
            evaluation.accumulate()
            evaluation.summarize()
        stored = read(metrics_dir / 'metrics.json')['pooled']
        keys = ['mAP', 'AP50', 'AP75', 'APsmall', 'APmedium', 'APlarge',
                'AR1', 'AR10', 'AR100', 'ARsmall', 'ARmedium', 'ARlarge']
        reconstructed = dict(zip(keys, (float(x) for x in evaluation.stats), strict=True))
        maximum_error = max(abs(value - stored[key]) for key, value in reconstructed.items())
        assert maximum_error < 1e-12, name
        results[name] = dict(metrics=reconstructed, seen_ids=len({p['image_id'] for p in predictions}),
                             predictions=len(predictions), maximum_error=maximum_error,
                             predictions_sha256=sha(metrics_dir / 'predictions.json'))
    return dict(gt_sha256=sha(gt_path), dataset_ledger=val_ledger, source_freeze=source,
                train_val_ids_recordings_and_file_hashes_disjoint=True,
                train_recordings=len({r['recording'] for r in train_rows}),
                val_recordings=len({r['recording'] for r in val_rows}), branches=results)


def check_loss_math():
    # One sample has two ranks, the second has no valid pair at all.
    so = torch.tensor([[.2, -.2], [.5, .4]], dtype=torch.double, requires_grad=True)
    sc = torch.tensor([[[1., 0., 2.], [1., -1., 0.]], [[1., 3., 0.], [0., 2., 1.]]],
                      dtype=torch.double, requires_grad=True)
    to = torch.tensor([[.7, -.8], [1.2, .6]], dtype=torch.double, requires_grad=True)
    tc = torch.tensor([[[0., 3., 1.], [0., 1., 2.]], [[0., 1., 3.], [0., 1., 2.]]],
                      dtype=torch.double, requires_grad=True)
    student = (so, sc, torch.tensor([2, 0]))
    teacher = (to, tc, torch.tensor([2, 2]))
    loss = cmold_responses(student, teacher)
    q, p = (sc[0] / 2).softmax(-1), (tc[0] / 2).softmax(-1)
    expected = {
        'kd/loss_obj': .25 * (so[0].sigmoid() - to[0].sigmoid()).square().mean(),
        'kd/loss_cls': (p * (p.log() - q.log())).sum(-1).mean(),
    }
    for key, value in expected.items():
        torch.testing.assert_close(loss[key], value)
    grad = torch.autograd.grad(loss['kd/loss_obj'] + loss['kd/loss_cls'], (so, sc, to, tc),
                               allow_unused=True)
    assert all(x[0].count_nonzero() and not x[1].count_nonzero() for x in grad[:2])
    assert grad[2:] == (None, None)
    repeated = CombinationKD.average_responses(student, [teacher] * 3)
    for key in loss:
        torch.testing.assert_close(loss[key], repeated[key])
    s = tuple([torch.full((1, width, 2, 2), .1, requires_grad=True) for _ in range(3)]
              for width in (3, 4, 1))
    t = tuple([torch.arange(width).reshape(1, width, 1, 1).float().expand(1, width, 2, 2)
               + .95 for _ in range(3)] for width in (3, 4, 1))
    b = response_losses(s, t)
    object_grad, = torch.autograd.grad(b['kd/loss_obj'], s[2][0])
    torch.testing.assert_close(object_grad, (s[2][0].sigmoid() - t[2][0].sigmoid()) * .5 / 12)
    return dict(c={key: float(value.detach()) for key, value in loss.items()},
                b={key: float(value.detach()) for key, value in b.items()},
                zero_sample_gradient=True, c_teacher_gradient=False,
                identical_camera_views_equal_single_view=True, b_object_gradient_matches=True)


def load_model(train):
    status = read(train / 'status.json')
    cfg = Config.fromfile(str(train / 'resolved_config.py'), import_custom_modules=False)
    import_modules_from_strings(**cfg.custom_imports)
    init_default_scope(cfg.default_scope)
    path = train / 'raw_epoch_50.pth'
    assert sha(path) == status['raw_sha256']
    document = torch.load(path, map_location='cpu', weights_only=True)
    identity = document['workflow_weight_identity']
    assert (identity['kind'], identity['epoch'], identity['parent_sha256']) == (
        'raw', 50, status['checkpoint_sha256'])
    model = MODELS.build(cfg.model)
    model.load_state_dict(document['state_dict'], strict=True)
    return model.cuda().requires_grad_(False).eval(), status


def mirror_all(batch):
    for image, sample in zip(batch['img_sonar'], batch['data_samples_sonar'], strict=True):
        h, w = sample.img_shape
        image[:, :h, :w] = image[:, :h, :w][:, :, ::-1].copy()
        boxes = sample.gt_instances.bboxes
        boxes[:, [0, 2]] = w - boxes[:, [2, 0]]


def ranked_geometry(teacher, batch, modality):
    head = teacher.camera_head if modality == 'camera' else teacher.uncoupled_sonar_head
    extract = teacher.extract_camera_feat if modality == 'camera' else teacher.extract_sonar_feat
    packed = teacher.data_preprocessor(batch, training=False)
    samples = packed['data_samples'][modality]
    outs = head(extract(packed['inputs'][modality]))
    obj, cls, valid, priors, _ = flatten_rank_inputs(head, outs, samples)
    ro, rc, counts = select_confident(head, outs, samples, minimum_objectness=.10)
    score = obj.sigmoid()
    index = score.masked_fill(~(valid & (score >= .10)), -torch.inf).argsort(
        dim=1, descending=True, stable=True)[:, :ro.shape[1]]
    torch.testing.assert_close(obj.gather(1, index), ro)
    regressions = torch.cat([box.flatten(2) for box in outs[1]], dim=2).transpose(1, 2)
    boxes = regressions.gather(1, index[..., None].expand(-1, -1, 4))
    decoded = head._bbox_decode(priors[index].reshape(-1, 4), boxes.reshape(-1, 4)).reshape_as(boxes)
    return (ro, rc, counts), samples, decoded, index


def iou(boxes, samples):
    gt = torch.stack([s.gt_instances.bboxes for s in samples])
    intersection = (torch.minimum(boxes[..., 2:], gt[..., 2:])
                    - torch.maximum(boxes[..., :2], gt[..., :2])).clamp_min(0).prod(-1)
    area = (boxes[..., 2:] - boxes[..., :2]).clamp_min(0).prod(-1)
    target_area = (gt[..., 2:] - gt[..., :2]).prod(-1)
    return intersection / (area + target_area - intersection).clamp_min(1e-8)


def examine(stats, key, logits, counts, boxes, samples):
    valid = torch.arange(logits.shape[1], device=counts.device)[None] < counts[:, None]
    labels = torch.cat([s.gt_instances.labels for s in samples])
    overlaps = iou(boxes, samples)
    agreement = logits[..., 1:].argmax(-1) == labels[:, None]
    present = counts > 0
    tally(stats[key], candidates=counts.sum(), has_candidates=present.sum(),
          boxes_iou50=((overlaps >= .50) & valid).sum(),
          boxes_iou75=((overlaps >= .75) & valid).sum(),
          boxes_correct_class=(agreement & valid).sum(),
          top1_iou50=((overlaps[:, 0] >= .50) & present).sum(),
          top1_iou75=((overlaps[:, 0] >= .75) & present).sum(),
          top1_correct_class=(agreement[:, 0] & present).sum(),
          top1_joint=((overlaps[:, 0] >= .50) & agreement[:, 0] & present).sum())


def tally(output, **values):
    numbers = torch.stack([v.to(torch.float64) for v in values.values()]).tolist()
    for key, value in zip(values, numbers, strict=True):
        output[key] += value


def fusion_geometry(base, counts, camera, head, boxes):
    obj, cls, camera_counts = camera
    cam = torch.cat((obj[:, :1, None], cls[:, :1]), dim=-1).expand_as(base)
    logits = base + head.residual(base, cam) * (camera_counts[:, None, None] > 0)
    valid = torch.arange(base.shape[1], device=base.device)[None] < counts[:, None]
    keep = valid & (logits[..., 0].sigmoid() >= .10)
    ordered = logits[..., 0].masked_fill(~keep, -torch.inf).argsort(dim=1, descending=True, stable=True)
    positions = ordered[..., None].expand(-1, -1, 4)
    return logits.gather(1, positions), boxes.gather(1, positions)


@torch.no_grad()
def probe_train():
    free_memory, _ = torch.cuda.mem_get_info()
    if free_memory < 7 * 2**30:
        return dict(skipped='less than 7 GiB free on the shared GPU', free_bytes=free_memory)
    torch.cuda.set_per_process_memory_fraction(.20)
    register_all_modules()
    sonar, sonar_status = load_model(TC / 't/train')
    optical, optical_status = load_model(CAMERA / 'train')
    source = sonar_status['source_freeze_sha256']
    assert optical_status['identity']['source_freeze_sha256'] == source
    sonar_index, _, ledger = checked_split(TC / 'data', 'train', 2655, source)
    assert ledger == sonar_status['dataset_sha256']
    camera_index = CAMERA / 'data/camera-train-dataset.json'
    camera_ledger = CAMERA / 'data/files-sha256.json'
    assert sha(camera_ledger) == optical_status['identity']['camera_data_sha256']
    hashes = read(camera_ledger)
    assert sha(camera_index) == hashes[camera_index.name]
    camera_rows = read(camera_index)
    sonar_rows = read(sonar_index)
    expected = [(r['sample_id'], r['recording'], r['labels_sonar']) for r in sonar_rows]
    assert [(r['sample_id'], r['recording'], r['labels_camera']) for r in camera_rows] == expected
    for row in camera_rows:
        name = row['fp_camera']
        assert sha(camera_index.parent / name) == hashes[name]

    fusion_path = COMBO / 'fusion-teacher/fusion_teacher.pth'
    assert sha(fusion_path) == read(fusion_path.with_name('summary.json'))['weight_sha256']
    fusion_saved = torch.load(fusion_path, map_location='cpu', weights_only=True)
    assert fusion_saved['acoustic_sha256'] == sonar_status['raw_sha256']
    assert fusion_saved['optical_sha256'] == optical_status['raw_sha256']
    assert fusion_saved['source_freeze_sha256'] == source
    fusion = FusionHead().cuda().requires_grad_(False).eval()
    fusion.load_state_dict(fusion_saved['head'], strict=True)

    cfg = Config.fromfile(str(TC / 'c/train/resolved_config.py'), import_custom_modules=False)
    spec = deepcopy(cfg.train_dataloader)
    spec.sampler.shuffle = False
    spec.dataset.ann_file = str(sonar_index)
    spec.dataset.camera_dataset.ann_file = str(camera_index)
    loader = Runner.build_dataloader(spec, seed=0)
    seen = []
    stats = defaultdict(lambda: defaultdict(float))
    for batch in loader:
        ids = batch['sample_id']
        seen.extend(ids)
        camera = batch.pop('teacher_batch')
        views, ranks = {}, {}
        for factor in (1., .85, 1.15):
            views[factor], samples, boxes, ranks[factor] = ranked_geometry(
                optical, optical_view(camera, factor), 'camera')
            assert [s.sample_id for s in samples] == ids
            obj, cls, counts = views[factor]
            examine(stats, f'camera/{factor}', torch.cat((obj[..., None], cls), dim=-1), counts, boxes, samples)
        for factor in (.85, 1.15):
            compare_views(stats[f'camera-view-change/{factor}'], views[1.], views[factor],
                          ranks[1.][:, 0] != ranks[factor][:, 0])
        for mode in ('original', 'mirror'):
            if mode == 'mirror':
                if len(seen) == len(ids):
                    from numpy import array_equal

                    control = deepcopy(batch)
                    choices = SonarMirror(0).apply(control, 0)
                    mirror_all(batch)
                    assert any(choices)
                    for flag, probe, actual in zip(choices, batch['img_sonar'], control['img_sonar'], strict=True):
                        if flag:
                            assert array_equal(probe, actual)
                else:
                    mirror_all(batch)
            (obj, cls, base_counts), samples, boxes, _ = ranked_geometry(sonar, batch, 'sonar')
            base = torch.cat((obj[..., None], cls), dim=-1)
            assert [s.sample_id for s in samples] == ids
            if len(seen) == len(ids):
                actual, actual_counts, _ = acoustic_candidates(sonar, batch)
                torch.testing.assert_close(base, actual)
                torch.testing.assert_close(base_counts, actual_counts)
            examine(stats, f'sonar/{mode}', base, base_counts, boxes, samples)
            fused = {}
            for factor, camera_view in views.items():
                fused[factor] = fused_candidates(base, base_counts, camera_view, fusion)
                obj, cls, counts = fused[factor]
                logits, geometry = fusion_geometry(base, base_counts, camera_view, fusion, boxes)
                torch.testing.assert_close(logits[..., 0], obj)
                torch.testing.assert_close(logits[..., 1:], cls)
                examine(stats, f'fusion/{mode}/{factor}', logits, counts, geometry, samples)
            for factor in (.85, 1.15):
                compare_views(stats[f'fusion-view-change/{mode}/{factor}'], fused[1.], fused[factor])
            compare_views(stats[f'fusion-versus-sonar/{mode}'],
                          (base[..., 0], base[..., 1:], base_counts), fused[1.])
    assert seen == [sample_id for sample_id, _, _ in expected] and len(set(seen)) == 2655
    return dict(images=len(seen), stats=stats, initial_gpu_free_bytes=free_memory,
                weights=dict(sonar=sonar_status['raw_sha256'], camera=optical_status['raw_sha256'],
                             fusion=sha(fusion_path)), peak_cuda_bytes=torch.cuda.max_memory_reserved(),
                fusion_head=fusion_saved['head']['weight'].tolist())


def compare_views(stats, a, b, changed_rank=None):
    obj_a, cls_a, counts_a = a
    obj_b, cls_b, counts_b = b
    present = (counts_a > 0) & (counts_b > 0)
    width = min(obj_a.shape[1], obj_b.shape[1])
    limit = torch.minimum(counts_a, counts_b)
    valid = torch.arange(width, device=counts_a.device)[None] < limit[:, None]
    delta = (obj_a[:, :width].sigmoid() - obj_b[:, :width].sigmoid()).abs()
    p = (cls_a[:, :width] / 2).log_softmax(-1)
    q = (cls_b[:, :width] / 2).log_softmax(-1)
    values = dict(shared_top1=present.sum(), changed_count=(counts_a != counts_b).sum(),
                  top1_class_change=((cls_a[:, 0].argmax(-1) != cls_b[:, 0].argmax(-1)) & present).sum(),
                  matched_ranks=valid.sum(), sum_abs_objectness=(delta * valid).sum(),
                  sum_class_kl=((p.exp() * (p - q)).sum(-1) * valid).sum())
    if changed_rank is not None:
        values['top1_grid_change'] = (changed_rank & present).sum()
    tally(stats, **values)


if __name__ == '__main__':
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    mode = sys.argv[1]
    if mode == 'valuation':
        result = dict(val=recompute_val(), math=check_loss_math())
    else:
        assert mode == 'teachers'
        result = probe_train()
    print('AUDIT_RESULT=' + json.dumps(result))
