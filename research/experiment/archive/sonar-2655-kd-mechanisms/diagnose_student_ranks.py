"""Read-only Val885 probe of the rank pairs that would enter camera KD."""

from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import json
import sys


ROOT = Path('/root/wzl')
TC = ROOT / 'sonar-teacher-cmold-2655'
CAMERA = ROOT / 'camera-teacher-train2655-val885'
COMBO = ROOT / 'sonar-2655-combinations'
CURRENT = ROOT / 'sonar-2655-kd-mechanisms'
for folder in (ROOT / 'workflow_baselines/source', TC / 'tools/baselines', COMBO / 'scripts'):
    sys.path.insert(0, str(folder))

import torch
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmengine.runner import Runner
from mmengine.utils import import_modules_from_strings
from mmdet.registry import MODELS
from mmdet.utils import register_all_modules

from evaluate_sonar_test885 import checked_split
from prepare_scene_baselines import sha
from rank_kd_runtime import RankKDHook, flatten_rank_inputs, select_confident
from recording_repartition_runtime import read


def model_from_run(train, device):
    status = read(train / 'status.json')
    cfg = Config.fromfile(str(train / 'resolved_config.py'), import_custom_modules=False)
    import_modules_from_strings(**cfg.custom_imports)
    init_default_scope(cfg.default_scope)
    weights = train / 'raw_epoch_50.pth'
    assert sha(weights) == status['raw_sha256']
    document = torch.load(weights, map_location='cpu', weights_only=True)
    identity = document['workflow_weight_identity']
    assert (identity['kind'], identity['epoch'], identity['parent_sha256']) == ('raw', 50, status['checkpoint_sha256'])
    model = MODELS.build(cfg.model)
    model.load_state_dict(document['state_dict'], strict=True)
    return model.to(device).requires_grad_(False).eval()


def ranked(model, batch, mirror):
    if mirror:
        for image, sample in zip(batch['img_sonar'], batch['data_samples_sonar'], strict=True):
            h, w = sample.img_shape
            image[:, :h, :w] = image[:, :h, :w][:, :, ::-1].copy()
            boxes = sample.gt_instances.bboxes
            boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
    packed = model.data_preprocessor(batch, training=False)
    samples = packed['data_samples']['sonar']
    head = model.uncoupled_sonar_head
    outputs = head(model.extract_sonar_feat(packed['inputs']['sonar']))
    objects, _, valid, priors, _ = flatten_rank_inputs(head, outputs, samples)
    ranked_obj, classes, counts = select_confident(head, outputs, samples, minimum_objectness=.10)
    scores = objects.sigmoid()
    index = scores.masked_fill(~(valid & (scores >= .10)), -torch.inf).argsort(
        dim=1, descending=True, stable=True)[:, :ranked_obj.shape[1]]
    torch.testing.assert_close(objects.gather(1, index), ranked_obj)
    regressions = torch.cat([box.flatten(2) for box in outputs[1]], dim=2).transpose(1, 2)
    deltas = regressions.gather(1, index[..., None].expand(-1, -1, 4))
    boxes = head._bbox_decode(priors[index].reshape(-1, 4), deltas.reshape(-1, 4)).reshape_as(deltas)
    targets = torch.stack([sample.gt_instances.bboxes for sample in samples])
    intersection = (torch.minimum(boxes[..., 2:], targets[..., 2:])
                    - torch.maximum(boxes[..., :2], targets[..., :2])).clamp_min(0).prod(-1)
    area = (boxes[..., 2:] - boxes[..., :2]).clamp_min(0).prod(-1)
    ref_area = (targets[..., 2:] - targets[..., :2]).prod(-1)
    overlaps = intersection / (area + ref_area - intersection).clamp_min(1e-8)
    return ranked_obj.sigmoid().cpu(), classes.argmax(dim=-1).cpu(), counts.cpu(), overlaps.cpu()


def summarize(model, spec, cameras, mirror):
    loader = Runner.build_dataloader(deepcopy(spec), seed=0)
    counts = dict(frames=0, teacher_no_pair=0, students_no_pair=0, matched_ranks=0, rank_iou50=0,
                  rank_iou75=0, rank_class_correct=0, rank_teacher_wrong_class=0,
                  rank_teacher_obj90_student_iou_below_50=0, top1_iou50_class_correct=0,
                  any_rank_iou75_class_correct=0)
    seen = []
    for batch in loader:
        ids = batch['sample_id']
        labels = [int(s.gt_instances.labels.item()) for s in batch['data_samples_sonar']]
        _, classes, n, overlaps = ranked(model, batch, mirror)
        seen.extend(ids)
        for i, (sample, label) in enumerate(zip(ids, labels, strict=True)):
            teacher_obj, teacher_cls = cameras[sample]
            limit = min(len(teacher_obj), int(n[i]))
            counts['frames'] += 1
            counts['teacher_no_pair'] += int(not len(teacher_obj))
            counts['students_no_pair'] += int(not n[i])
            if limit == 0:
                continue
            overlap = overlaps[i, :limit]
            correct = classes[i, :limit] == label
            counts['matched_ranks'] += limit
            counts['rank_iou50'] += int((overlap >= .50).sum())
            counts['rank_iou75'] += int((overlap >= .75).sum())
            counts['rank_class_correct'] += int(correct.sum())
            counts['rank_teacher_wrong_class'] += int((teacher_cls[:limit] != label).sum())
            counts['rank_teacher_obj90_student_iou_below_50'] += int(((teacher_obj[:limit] >= .90) & (overlap < .50)).sum())
            counts['top1_iou50_class_correct'] += int(correct[0] & (overlap[0] >= .50))
            counts['any_rank_iou75_class_correct'] += int((correct & (overlap >= .75)).any())
    assert seen == list(cameras) and len(set(seen)) == 885
    return counts


def assignment_probe(model, spec, selected):
    loader = Runner.build_dataloader(deepcopy(spec), seed=0)
    counts = defaultdict(lambda: defaultdict(float))
    seen = set()
    head = model.uncoupled_sonar_head
    for batch in loader:
        members = [i for i, sample in enumerate(batch['sample_id']) if sample in selected]
        if not members:
            continue
        batch = {key: [values[i] for i in members] for key, values in batch.items()}
        packed = model.data_preprocessor(batch, training=False)
        samples = packed['data_samples']['sonar']
        outputs = head(model.extract_sonar_feat(packed['inputs']['sonar']))
        objects, classes, _, priors, _ = flatten_rank_inputs(head, outputs, samples)
        regressions = torch.cat([box.flatten(2) for box in outputs[1]], dim=2).transpose(1, 2)
        boxes = head._bbox_decode(priors, regressions)
        for sample, cls, decoded, obj in zip(samples, classes, boxes, objects, strict=True):
            def assign(class_logits, objectness_logits):
                return head._get_targets_single(priors, class_logits, decoded, objectness_logits,
                                                sample.gt_instances, sample.metainfo)

            actual, labels, _, _, _, actual_count = assign(cls, obj)
            seen.add(sample.sample_id)
            for name, (changed, after_labels, _, _, _, after_count) in (
                    ('objectness_flat', assign(cls, torch.zeros_like(obj))),
                    ('classification_flat', assign(torch.zeros_like(cls), obj))):
                metrics = counts[name]
                metrics['frames'] += 1
                metrics['any_assignment_change'] += int(not torch.equal(actual, changed))
                metrics['selected_anchor_jaccard_sum'] += float((actual & changed).sum() / (actual | changed).sum().clamp_min(1))
                metrics['actual_positive_anchors'] += actual_count
                metrics['modified_positive_anchors'] += after_count
                metrics['actual_anchor_iou_sum'] += float(labels.sum())
                metrics['modified_anchor_iou_sum'] += float(after_labels.sum())
    assert seen == selected
    return counts


@torch.no_grad()
def run(assignment=False):
    torch.set_num_threads(2)
    free, _ = torch.cuda.mem_get_info()
    device = 'cuda' if free >= 4 * 2**30 else 'cpu'
    if device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(.08)
    register_all_modules()
    o = read(CAMERA / 'train/status.json')
    source = o['identity']['source_freeze_sha256']
    sonar_index, gt, _ = checked_split(TC / 'data', 'val', 885, source)
    camera_index = CAMERA / 'data/camera-val-dataset.json'
    camera_ledger = camera_index.parent / 'files-sha256.json'
    assert sha(camera_ledger) == o['identity']['camera_data_sha256']
    hashes = read(camera_ledger)
    assert sha(camera_index) == hashes[camera_index.name]
    camera_rows = read(camera_index)
    assert [r['sample_id'] for r in camera_rows] == [r['sample_id'] for r in read(sonar_index)]
    for row in camera_rows:
        name = row['fp_camera']
        assert sha(camera_index.parent / name) == hashes[name]
    cfg = Config.fromfile(str(TC / 'c/train/resolved_config.py'), import_custom_modules=False)
    spec = deepcopy(cfg.train_dataloader)
    spec.sampler.shuffle = False
    spec.dataset.ann_file = str(sonar_index)
    spec.dataset.camera_dataset.ann_file = str(camera_index)
    cameras = {}
    if not assignment:
        teacher = model_from_run(CAMERA / 'train', device)
        rank = RankKDHook(teacher, [], minimum_objectness=.10)
        for batch in Runner.build_dataloader(deepcopy(spec), seed=0):
            objs, cls, n = rank.teacher_forward(batch.pop('teacher_batch'), batch['sample_id'])
            for sample, row_obj, row_cls, count in zip(batch['sample_id'], objs.cpu(), cls.cpu(), n.tolist(), strict=True):
                cameras[sample] = (row_obj[:count].sigmoid(), row_cls[:count].argmax(-1))
        del teacher, rank
    spec.dataset.type = 'SceneSingleModalDataset'
    del spec.dataset['camera_dataset']
    by_recording = defaultdict(list)
    for row in read(sonar_index):
        by_recording[row['recording']].append(row['sample_id'])
    selected = {ids[round(i * (len(ids) - 1) / 11)] for ids in by_recording.values() for i in range(12)}
    assert len(selected) == 132

    output = {}
    for seed in (0, 1):
        roots = {name: COMBO for name in ('a-flip', 'c-flip', 'f-flip')}
        roots.update({name: CURRENT for name in ('c-obj-flip', 'c-cls-flip')})
        for name, folder in roots.items():
            key = f'seed-{seed}/{name}'
            train = folder / key / 'train'
            status = train / 'status.json'
            if not status.is_file() or read(status)['status'] != 'completed':
                continue
            model = model_from_run(train, device)
            if assignment:
                output[key] = assignment_probe(model, spec, selected)
            else:
                output[key] = {mode: summarize(model, spec, cameras, mode == 'mirror') for mode in ('original', 'mirror')}
            del model
    return dict(device=device, val_gt_sha256=sha(gt), groups=output,
                assignment_probe_ids=sorted(selected) if assignment else None)


if __name__ == '__main__':
    print('AUDIT_RESULT=' + json.dumps(run(assignment=sys.argv[1:] == ['1'])))
