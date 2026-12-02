"""Compare geometry-only and image-based box refinement on frozen development data."""

import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

import cv2
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / 'runs'
DATA = ROOT / 'DataSet/reviews/camera-first-paired-temporal'
SIZE = 112
SCALE = 1.5
THRESHOLDS = (.5, .75, .9, .95)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, payload):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write('\n')


def corners(box):
    x, y, w, h = box
    return np.array([x, y, x + w, y + h], dtype=np.float32)


def xywh(box):
    return [float(v) for v in [*box[:2], *(box[2:] - box[:2])]]


def iou(a, b):
    overlap = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    return float(overlap / (np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - overlap))


def measure(coco, rows):
    by_recording = defaultdict(list)
    for image in coco.imgs.values():
        by_recording[image['recording']].append(image['id'])
    with redirect_stdout(StringIO()):
        detections = coco.loadRes([dict(row) for row in rows])

        def score(image_ids=None, category_ids=None):
            evaluator = COCOeval(coco, detections, 'bbox')
            if image_ids is not None:
                evaluator.params.imgIds = image_ids
            if category_ids is not None:
                evaluator.params.catIds = category_ids
            evaluator.evaluate()
            evaluator.accumulate()
            precision = evaluator.eval['precision'][:, :, :, 0, -1]
            recall = evaluator.eval['recall'][:, :, 0, 0]

            def average(values):
                return float(values[values >= 0].mean())

            return {'mAP': average(precision), 'AR1': average(recall),
                    **{f'AP{50 + 5 * k}': average(precision[k]) for k in range(10)}}

        return {
            'pooled': score(),
            'per_class': {item['name']: score(category_ids=[key])
                          for key, item in coco.cats.items()},
            'per_recording': {key: score(image_ids=ids)
                              for key, ids in sorted(by_recording.items())},
        }


def coverage(coco, rows):
    truth = {a['image_id']: a for a in coco.anns.values()}
    best = dict.fromkeys(coco.imgs, 0.)
    for row in rows:
        target = truth[row['image_id']]
        if row['category_id'] == target['category_id']:
            best[row['image_id']] = max(best[row['image_id']],
                                        iou(corners(row['bbox']), corners(target['bbox'])))
    result = defaultdict(Counter)
    for key, value in best.items():
        for group in ('all', coco.imgs[key]['recording'], coco.cats[truth[key]['category_id']]['name']):
            result[group].update({'images': 1, **{str(t): int(value >= t) for t in THRESHOLDS}})
    return result


def oracles(coco, predictions):
    truth = {a['image_id']: a for a in coco.anns.values()}
    result = {}
    for name, indices in (('horizontal', (0, 2)), ('vertical', (1, 3)),
                          ('all_coordinates', (0, 1, 2, 3)), ('rank', ())):
        rows = []
        for pred in predictions:
            out = dict(pred)
            ann = truth[pred['image_id']]
            box, target = corners(pred['bbox']), corners(ann['bbox'])
            match = iou(box, target) if pred['category_id'] == ann['category_id'] else 0.
            if name == 'rank':
                out['score'] = match
            elif match >= .5:
                box[list(indices)] = target[list(indices)]
                out['bbox'] = xywh(box)
            rows.append(out)
        result[name] = measure(coco, rows)
    return result


def load_panel(name, staged):
    if name == 'recording':
        data = staged
        run = RUNS / 'recording-repartition-5890/camera-localization-followup/affine'
        val = run / 'monitor_val_actual_raw_epoch002'
        weights = run / 'raw.pth'
        state = read(run / 'status.json')
        assert digest(data / 'files-sha256.json') == state['dataset_sha256']
        assert digest(data / 'camera-val-coco.json') == state['val_gt_sha256']
        frozen = ROOT / 'DataSet/paired_scene_coverage_compact/recording-repartition'
        frozen_train = set((frozen / 'train.txt').read_text().splitlines())
        frozen_val = set((frozen / 'val.txt').read_text().splitlines())
        assert (len(frozen_train), len(frozen_val)) == (3872, 1045)
    else:
        data = DATA
        run = RUNS / 'recording-paper-scale/camera-first-paired-temporal/train'
        val = run / 'monitor_val_actual_raw_epoch050'
        weights = run / 'raw_epoch_50.pth'
        state = read(run / 'status.json')
        manifest = read(data / 'manifest.json')
        assert digest(data / 'manifest.json') == state['identity']['manifest_sha256']
        for filename, checksum in manifest['files'].items():
            if filename.startswith('camera-'):
                assert digest(data / filename) == checksum
        frozen_train, frozen_val = map(set, (manifest['membership']['train'], manifest['membership']['val']))
        assert (len(frozen_train), len(frozen_val)) == (1800, 600)

    assert state['status'] == 'completed'
    assert digest(weights) == state['raw_sha256']
    train_path = data / 'camera-train-dataset.json'
    val_path = data / 'camera-val-dataset.json'
    gt_path = data / 'camera-val-coco.json'
    pred_path = val / 'predictions.json'
    train, validation, predictions = map(read, (train_path, val_path, pred_path))
    assert len(train) == len(frozen_train) and len(validation) == len(frozen_val)
    assert {r['sample_id'] for r in train} == frozen_train
    assert {r['sample_id'] for r in validation} == frozen_val
    for field in ('sample_id', 'source_image_sha256'):
        assert {r[field] for r in train}.isdisjoint(r[field] for r in validation)
    if name == 'recording':
        assert {r['recording'] for r in train}.isdisjoint(r['recording'] for r in validation)
        ledger = read(staged / 'files-sha256.json')
        original = read(frozen / 'camera_train_coco.json')
        assert digest(frozen / 'camera_train_coco.json') == read(frozen / 'freeze.json')['release_sha256']['camera_train_coco.json']
        by_sample = {im['sample']: im['id'] for im in original['images']}
        anns = {a['image_id']: a for a in original['annotations']}
        for r in train:
            assert ledger[r['fp_camera']] == r['source_image_sha256']
            ann = anns[by_sample[r['sample_id']]]
            assert r['boxes_camera'] == [ann['bbox']] and r['labels_camera'] == [ann['category_id'] - 1]
    with redirect_stdout(StringIO()):
        coco = COCO(str(gt_path))
    assert len(coco.anns) == len(coco.imgs) == len(validation)
    assert set(coco.imgs) == {r['coco_camera_image_id'] for r in validation}
    anns = {a['image_id']: a for a in coco.anns.values()}
    assert len(anns) == len(coco.anns)
    for r in validation:
        key = r['coco_camera_image_id']
        assert coco.imgs[key]['recording'] == r['recording']
        assert r['boxes_camera'] == [anns[key]['bbox']] and r['labels_camera'] == [anns[key]['category_id'] - 1]
    assert {p['image_id'] for p in predictions} <= coco.imgs.keys()
    assert all(np.isfinite([*p['bbox'], p['score']]).all() and min(p['bbox'][2:]) > 0 for p in predictions)
    baseline = measure(coco, predictions)
    source_metrics = read(val / 'metrics.json')['pooled']
    for key in ('mAP', 'AP50', 'AP75', 'AR1'):
        assert abs(baseline['pooled'][key] - source_metrics[key]) < 1e-7, key
    identity = {str(path): digest(path) for path in (train_path, val_path, gt_path, pred_path, weights)}
    return train, validation, coco, predictions, baseline, identity


def image(staged, row):
    path = staged / row['fp_camera']
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == row['source_image_sha256'], path
    decoded = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == (row['height'], row['width'], 3)
    return decoded


def crop(pixels, proposal):
    size = proposal[2:] - proposal[:2]
    origin = proposal[:2] - size * (SCALE - 1) / 2
    step_x, step_y = size * SCALE / SIZE
    matrix = np.array([[step_x, 0., origin[0] + step_x / 2 - .5],
                       [0., step_y, origin[1] + step_y / 2 - .5]], dtype=np.float32)
    patch = cv2.warpAffine(pixels, matrix, (SIZE, SIZE), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_REPLICATE)
    return patch.transpose(2, 0, 1)


def geometry(proposal, width, height, category):
    return [*(proposal / [width, height, width, height]),
            *(float(i == category) for i in (1, 2, 3))]


class Refiner(nn.Module):
    def __init__(self, use_image):
        super().__init__()
        self.image_encoder = None
        if use_image:
            blocks = []
            for a, b in zip((3, 24, 40, 64), (24, 40, 64, 80)):
                blocks.extend((nn.Conv2d(a, b, 3, stride=2, padding=1, bias=False),
                               nn.BatchNorm2d(b), nn.SiLU()))
            self.image_encoder = nn.Sequential(*blocks, nn.AdaptiveAvgPool2d(4), nn.Flatten())
        self.head = nn.Sequential(nn.Linear(1287 if use_image else 7, 128), nn.SiLU(),
                                  nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 4))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, features, patches):
        if self.image_encoder is not None:
            features = torch.cat((features, self.image_encoder(patches)), dim=1)
        return .25 * torch.tanh(self.head(features))


def train_batch(rng, train, staged):
    patches, features, targets = [], [], []
    for index in rng.integers(len(train), size=32):
        row = train[index]
        target = corners(row['boxes_camera'][0])
        size = np.tile(target[2:] - target[:2], 2)
        sigma = .04 if rng.random() < .5 else .13
        noise = rng.normal(0., sigma, 4).clip(-.24, .24)
        proposed = (target + size * noise).astype(np.float32)
        proposed_size = np.tile(proposed[2:] - proposed[:2], 2)
        patches.append(crop(image(staged, row), proposed))
        features.append(geometry(proposed, row['width'], row['height'], row['labels_camera'][0] + 1))
        targets.append(((target - proposed) / proposed_size).clip(-.25, .25))
    return patches, features, targets


def tensor(values, device):
    return torch.from_numpy(np.asarray(values, dtype=np.float32)).to(device)


@torch.inference_mode()
def predict(models, validation, predictions, staged, device):
    for model in models.values():
        model.eval()
    by_id = {r['coco_camera_image_id']: r for r in validation}
    output = {key: [] for key in ('geometry', 'roi', 'roi_horizontal', 'roi_vertical')}
    for start in range(0, len(predictions), 64):
        batch = predictions[start:start + 64]
        patches, features, boxes, sizes = [], [], [], []
        for pred in batch:
            row = by_id[pred['image_id']]
            box = corners(pred['bbox'])
            size = np.array([row['width'], row['height']] * 2)
            boxes.append(box)
            sizes.append(size)
            features.append(geometry(box, *size[:2], pred['category_id']))
            patches.append(crop(image(staged, row), box))
        boxes = np.stack(boxes)
        span = np.tile(boxes[:, 2:] - boxes[:, :2], (1, 2))
        packed, inputs = tensor(patches, device).div_(255.).sub_(.5), tensor(features, device)
        for key, model in models.items():
            adjust = model(inputs, packed).cpu().numpy() * span
            assert np.isfinite(adjust).all()
            variants = {key: adjust}
            if key == 'roi':
                variants['roi_horizontal'] = adjust * [1, 0, 1, 0]
                variants['roi_vertical'] = adjust * [0, 1, 0, 1]
            for variant, delta in variants.items():
                moved = np.clip(boxes + delta, 0, sizes)
                for pred, box in zip(batch, moved):
                    output[variant].append(dict(pred, bbox=xywh(box))
                                           if np.all(box[2:] > box[:2]) else dict(pred))
    return output


def main(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device('cuda')
    train, validation, coco, predictions, baseline, identity = load_panel(args.panel, args.staged)
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / 'diagnostics.json', {
        'inputs': identity, 'seed': args.seed, 'train_images': len(train), 'val_images': len(validation),
        'torch': torch.__version__, 'device': torch.cuda.get_device_name(device),
        'baseline': baseline, 'baseline_coverage': coverage(coco, predictions),
        'diagnostic_true_box_substitution': oracles(coco, predictions)})
    print('Baseline and diagnostic substitutions verified', flush=True)
    models = {key: Refiner(key == 'roi').to(device) for key in ('geometry', 'roi')}
    optimizers = {key: torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
                  for key, model in models.items()}
    for step in range(1, 1001):
        raw_patches, raw_features, raw_targets = train_batch(rng, train, args.staged)
        patches = tensor(raw_patches, device).div_(255.).sub_(.5)
        features, targets = tensor(raw_features, device), tensor(raw_targets, device)
        for key, model in models.items():
            model.train()
            opt = optimizers[key]
            opt.zero_grad(set_to_none=True)
            loss = F.smooth_l1_loss(model(features, patches), targets, beta=.05)
            assert torch.isfinite(loss)
            loss.backward()
            opt.step()
        if step % 100 == 0:
            print(f'{step}: ROI loss {loss.item():.5f}', flush=True)
        if step in (500, 1000):
            out = {}
            for key, rows in predict(models, validation, predictions, args.staged, device).items():
                out[key] = {'metrics': measure(coco, rows), 'coverage': coverage(coco, rows)}
                if step == 1000:
                    write(args.output / f'{key}-predictions.json', rows)
            write(args.output / f'step-{step}.json', out)
            print(step, {key: round(value['metrics']['pooled']['mAP'], 4)
                         for key, value in out.items()}, flush=True)
    for key, model in models.items():
        torch.save({'state_dict': model.state_dict(), 'seed': args.seed, 'step': 1000, 'inputs': identity},
                   args.output / f'{key}.pth')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel', choices=('recording', 'temporal'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--staged', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=0)
    main(parser.parse_args())
