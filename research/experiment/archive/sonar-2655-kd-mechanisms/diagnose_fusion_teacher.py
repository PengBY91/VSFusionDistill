"""Test fixed fusion-teacher responses with matched and within-class Val885 RGB."""

from collections import defaultdict
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
import json
import random
import sys


ROOT = Path('/root/wzl')
TC = ROOT / 'sonar-teacher-cmold-2655'
CAMERA = ROOT / 'camera-teacher-train2655-val885'
COMBO = ROOT / 'sonar-2655-combinations'
CURRENT = ROOT / 'sonar-2655-kd-mechanisms'
for directory in (ROOT / 'workflow_baselines/source', TC / 'tools/baselines', COMBO / 'scripts', CURRENT / 'scripts'):
    sys.path.insert(0, str(directory))

import torch
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmengine.runner import Runner
from mmengine.utils import import_modules_from_strings
from mmdet.registry import MODELS
from mmdet.utils import register_all_modules
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.ops import batched_nms, box_iou

from evaluate_sonar_test885 import checked_split
from prepare_scene_baselines import sha
from rank_kd_runtime import RankKDHook
from recording_repartition_runtime import read
from sonar_2655_combinations_runtime import FusionHead, acoustic_candidates


def load_model(directory, device):
    status = read(directory / 'status.json')
    path = directory / 'raw_epoch_50.pth'
    assert sha(path) == status['raw_sha256']
    cfg = Config.fromfile(str(directory / 'resolved_config.py'), import_custom_modules=False)
    import_modules_from_strings(**cfg.custom_imports)
    init_default_scope(cfg.default_scope)
    raw = torch.load(path, map_location='cpu', weights_only=True)
    identity = raw['workflow_weight_identity']
    assert identity['kind'] == 'raw' and identity['epoch'] == 50 and identity['parent_sha256'] == status['checkpoint_sha256']
    model = MODELS.build(cfg.model)
    model.load_state_dict(raw['state_dict'], strict=True)
    return model.to(device).eval().requires_grad_(False), status


def load_head(directory, acoustic, optical, source, acoustic_only):
    path = directory / 'fusion_teacher.pth'
    summary = read(directory / 'summary.json')
    assert sha(path) == summary['weight_sha256']
    doc = torch.load(path, map_location='cpu', weights_only=True)
    assert (doc['acoustic_sha256'], doc['optical_sha256'], doc['source_freeze_sha256']) == (acoustic, optical, source)
    assert doc.get('acoustic_only', False) == acoustic_only
    head = FusionHead()
    head.load_state_dict(doc['head'], strict=True)
    return head.eval().requires_grad_(False)


def collect(sonar, optical, loader, expected):
    rank = RankKDHook(optical, [], minimum_objectness=.10)
    examples = []
    for batch in loader:
        ids = batch['sample_id']
        objects, classes, camera_counts = rank.teacher_forward(batch.pop('teacher_batch'), ids)
        optical_logits = torch.cat((objects[:, :1], classes[:, 0]), dim=-1).cpu()
        rows = []
        for pose in ('original', 'mirror'):
            if pose == 'mirror':
                for image, sample in zip(batch['img_sonar'], batch['data_samples_sonar'], strict=True):
                    h, w = sample.img_shape
                    image[:, :h, :w] = image[:, :h, :w][:, :, ::-1].copy()
            outputs, counts, samples, boxes = acoustic_candidates(sonar, batch, decode=True)
            assert [sample.sample_id for sample in samples] == ids
            for index, (sample, count) in enumerate(zip(samples, counts.tolist(), strict=True)):
                height, width = sample.img_shape
                frame = boxes[index, :count].cpu()
                if pose == 'mirror':
                    frame[:, [0, 2]] = width - frame[:, [2, 0]]
                frame[:, [0, 2]] = frame[:, [0, 2]].clamp(0, width)
                frame[:, [1, 3]] = frame[:, [1, 3]].clamp(0, height)
                frame /= torch.tensor([*sample.scale_factor] * 2)
                acoustic = (outputs[index, :count].cpu(), frame)
                if pose == 'original':
                    rows.append(dict(sample=sample.sample_id, id=sample.coco_image_id,
                                     label=int(sample.gt_instances.labels.item()),
                                     camera=optical_logits[index] if camera_counts[index] else None))
                rows[index][pose] = acoustic
        examples.extend(rows)
    assert [row['sample'] for row in examples] == expected and len(set(expected)) == 885
    return examples


def evaluate(examples, targets, gt, mode, head=None, *, calibrated=False):
    predictions = []
    accuracy = defaultdict(int)
    for example, source in zip(examples, targets, strict=True):
        logits, boxes = example[mode]
        if not len(logits):
            continue
        cam = source['camera'] if source is not None else None
        if head and (calibrated or cam is not None):
            logits = logits + head.residual(logits, None if calibrated else cam.expand_as(logits))
        objectness = logits[:, 0].sigmoid()
        probability, label = logits[:, 1:].sigmoid().max(dim=1)
        score = probability * objectness
        keep = (score >= .01) & (objectness >= .10) & ((boxes[:, 2:] - boxes[:, :2]) > 0).all(dim=1)
        boxes, score, label, objectness = boxes[keep], score[keep], label[keep], objectness[keep]
        retained = batched_nms(boxes, score, label, .65)[:100]
        if len(boxes):
            top = objectness.argmax()
            truth = gt.imgToAnns[example['id']][0]['bbox']
            x, y, w, h = truth
            overlap = box_iou(boxes[top:top + 1], torch.tensor([[x, y, x + w, y + h]]))[0, 0]
            accuracy['has_candidate'] += 1
            accuracy['top_objectness_label_correct'] += int(label[top] == example['label'])
            accuracy['top_objectness_iou50'] += int(overlap >= .50)
        for (x1, y1, x2, y2), confidence, cat in zip(boxes[retained].tolist(), score[retained].tolist(),
                                                     label[retained].tolist(), strict=True):
            predictions.append(dict(image_id=example['id'], category_id=cat + 1, score=confidence,
                                    bbox=[x1, y1, x2 - x1, y2 - y1]))
    with redirect_stdout(StringIO()):
        metric = COCOeval(gt, gt.loadRes(deepcopy(predictions)), 'bbox')
        metric.evaluate()
        metric.accumulate()
        metric.summarize()
    return dict(counts=accuracy, predictions=len(predictions),
                pooled={key: float(metric.stats[i]) for key, i in (('mAP', 0), ('AP50', 1), ('AP75', 2), ('AR1', 6))})


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    memory, _ = torch.cuda.mem_get_info()
    device = 'cuda' if memory >= 4 * 2**30 else 'cpu'
    if device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(.08)
    register_all_modules()
    sonar, s = load_model(TC / 't/train', device)
    optical, o = load_model(CAMERA / 'train', device)
    source = s['source_freeze_sha256']
    assert o['identity']['source_freeze_sha256'] == source
    sonar_index, gt_path, ledger = checked_split(TC / 'data', 'val', 885, source)
    assert ledger == s['dataset_sha256']
    camera_index = CAMERA / 'data/camera-val-dataset.json'
    camera_ledger = camera_index.parent / 'files-sha256.json'
    assert sha(camera_ledger) == o['identity']['camera_data_sha256']
    hashes = read(camera_ledger)
    assert sha(camera_index) == hashes[camera_index.name]
    sonar_rows, camera_rows = read(sonar_index), read(camera_index)
    assert [(r['sample_id'], r['recording'], r['labels_sonar']) for r in sonar_rows] == [
        (r['sample_id'], r['recording'], r['labels_camera']) for r in camera_rows]
    for row in camera_rows:
        name = row['fp_camera']
        assert sha(camera_index.parent / name) == hashes[name]
    cfg = Config.fromfile(str(TC / 'c/train/resolved_config.py'), import_custom_modules=False)
    spec = deepcopy(cfg.train_dataloader)
    spec.sampler.shuffle = False
    spec.dataset.ann_file = str(sonar_index)
    spec.dataset.camera_dataset.ann_file = str(camera_index)
    loader = Runner.build_dataloader(spec, seed=0)
    examples = collect(sonar, optical, loader, [row['sample_id'] for row in sonar_rows])
    with redirect_stdout(StringIO()):
        gt = COCO(str(gt_path))
    for row in examples:
        row['recording'] = gt.imgs[row['id']]['recording']
    donors = {row['sample']: [other for other in examples if other['label'] == row['label']
                              and other['recording'] != row['recording']] for row in examples}
    assert all(donors.values())
    head = load_head(COMBO / 'fusion-teacher', s['raw_sha256'], o['raw_sha256'], source, False)
    calibration = CURRENT / 'acoustic-calibration'
    single = load_head(calibration, s['raw_sha256'], o['raw_sha256'], source, True) if (calibration / 'summary.json').is_file() else None
    results = {}
    for mode in ('original', 'mirror'):
        cases = dict(acoustic_candidates=evaluate(examples, [None] * len(examples), gt, mode),
                     paired=evaluate(examples, examples, gt, mode, head),
                     permuted=evaluate(examples, random.Random(0).sample(examples, len(examples)), gt, mode, head))
        for seed in (0, 1, 2):
            rng = random.Random(seed)
            mixed = [rng.choice(donors[row['sample']]) for row in examples]
            cases[f'within_class_cross_recording_seed{seed}'] = evaluate(examples, mixed, gt, mode, head)
        if single is not None:
            cases['acoustic_calibration'] = evaluate(examples, [None] * len(examples), gt, mode, single, calibrated=True)
        results[mode] = cases
    baseline = read(COMBO / 'fusion-teacher/summary.json')['val885']
    errors = {name: abs(results['original'][name]['pooled']['mAP'] - baseline[name]['mAP'])
              for name in ('paired', 'acoustic_candidates', 'permuted')}
    assert max(errors.values()) < .001
    return dict(device=device, images=len(examples), gt_sha256=sha(gt_path),
                fit_control_available=single is not None, original_replay_ap_errors=errors, variants=results)


if __name__ == '__main__':
    print('AUDIT_RESULT=' + json.dumps(run()))
