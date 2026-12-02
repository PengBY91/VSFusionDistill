"""Evaluate translation and scale views using fixed YOLOX-M detections as anchors."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from refine import ROOT, corners, coverage, digest, image, iou, load_panel, measure, write, xywh


VIEWS = ('original', 'shift4', 'shift12', 'zoom135', 'zoom170')


def make_view(pixels, anchor, name):
    if name == 'original':
        canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
        canvas[:pixels.shape[0], :pixels.shape[1]] = pixels
        return canvas, 1., np.zeros(2)
    if name.startswith('shift'):
        scale = 1.
        offset = np.full(2, int(name[5:]), dtype=float)
    else:
        scale = int(name[4:]) / 100.
        box = corners(anchor['bbox'])
        center = (box[:2] + box[2:]) / 2
        offset = np.array([pixels.shape[1], pixels.shape[0]]) / 2 - center * scale
    warp = np.array([[scale, 0., offset[0] + (scale - 1.) / 2],
                     [0., scale, offset[1] + (scale - 1.) / 2]])
    canvas = cv2.warpAffine(pixels, warp, (640, 640), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114))
    return canvas, scale, offset


def load_detector(args, identity):
    from mmengine.config import Config
    from mmdet.registry import MODELS
    from mmdet.utils import register_all_modules

    sys.path[:0] = [str(args.repo), str(ROOT / 'tools/baselines')]
    from aodet.cuda_compat import install_nms_cpu_fallback
    import aodet.models

    register_all_modules()
    install_nms_cpu_fallback()
    weights, = [Path(name) for name in identity if name.endswith('.pth')]
    config = Config.fromfile(weights.with_name('resolved_config.py'), import_custom_modules=False)
    assert config.test_dataloader is None and config.test_evaluator is None
    detector = MODELS.build(config.model)
    saved = torch.load(weights, map_location='cpu', weights_only=False)
    assert saved['workflow_weight_identity']['kind'] == 'raw'
    assert saved['workflow_weight_identity']['verified_against_live_models']
    detector.load_state_dict(saved['state_dict'], strict=True)
    detector.eval().cuda()
    head = detector.camera_head
    assert head.test_cfg.score_thr == .01 and head.test_cfg.nms.iou_threshold == .65
    assert head.test_cfg.max_per_img == 100
    return detector, digest(weights.with_name('resolved_config.py'))


@torch.inference_mode()
def infer(detector, validation, predictions, staged):
    by_id = defaultdict(list)
    for p in predictions:
        by_id[p['image_id']].append(p)
    proposals = {key: defaultdict(list) for key in VIEWS}
    for start in range(0, len(validation), 8):
        packed, transforms, metas = [], [], []
        for row in validation[start:start + 8]:
            key = row['coco_camera_image_id']
            anchor = max(by_id[key], key=lambda p: p['score'], default=None)
            pixels = image(staged, row)
            for name in VIEWS:
                if name.startswith('zoom') and anchor is None:
                    continue
                canvas, scale, offset = make_view(pixels, anchor, name)
                packed.append(canvas.transpose(2, 0, 1))
                transforms.append((key, name, scale, np.tile(offset, 2), [row['width'], row['height']] * 2))
                metas.append(dict(img_shape=(640, 640), scale_factor=(1., 1.)))
        for offset in range(0, len(packed), 8):
            inputs = torch.from_numpy(np.stack(packed[offset:offset + 8])).cuda().float()
            features = detector.extract_camera_feat(inputs)
            head = detector.camera_head
            detections = head.predict_by_feat(*head(features), batch_img_metas=metas[offset:offset + 8],
                                              cfg=head.test_cfg, rescale=False, with_nms=True)
            for d, (key, name, scale, origin, bounds) in zip(detections, transforms[offset:offset + 8]):
                boxes = (d.bboxes.cpu().numpy() - origin) / scale
                boxes = np.clip(boxes, 0., bounds)
                for box, label, score in zip(boxes, d.labels.tolist(), d.scores.tolist()):
                    assert np.isfinite(box).all() and np.isfinite(score)
                    if np.all(box[2:] > box[:2]):
                        proposals[name][key].append(dict(image_id=key, bbox=xywh(box),
                                                         category_id=label + 1, score=score))
        if start % 160 == 0:
            print(f'Read {min(start + 8, len(validation))}/{len(validation)}', flush=True)
    return proposals


def average(predictions, proposals, views):
    output, supports = [], Counter()
    for p in predictions:
        box = corners(p['bbox'])
        matched = [box]
        for view in views:
            candidates = [corners(row['bbox']) for row in proposals[view][p['image_id']]
                          if row['category_id'] == p['category_id']]
            best = max(candidates, key=lambda b: iou(box, b), default=None)
            if best is not None and iou(box, best) >= .60:
                matched.append(best)
                supports[view] += 1
        output.append(dict(p, bbox=xywh(np.mean(matched, axis=0))) if len(matched) > 1 else dict(p))
    return output, supports


def main(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    _, validation, coco, predictions, baseline, identity = load_panel(args.panel, args.staged)
    detector, config_sha = load_detector(args, identity)
    args.output.mkdir(parents=True, exist_ok=False)
    proposals = infer(detector, validation, predictions, args.staged)
    replay = [r for group in proposals['original'].values() for r in group]
    original = measure(coco, replay)
    write(args.output / 'replay.json', original)
    for k in ('mAP', 'AP50'):
        assert abs(baseline['pooled'][k] - original['pooled'][k]) <= .0015, k
    results = {}
    for key, views in (('shift', VIEWS[1:3]), ('zoom', VIEWS[3:]), ('all_views', VIEWS[1:])):
        rows, matched = average(predictions, proposals, views)
        results[key] = {'metrics': measure(coco, rows), 'match_counts': matched,
                        'coverage': coverage(coco, rows)}
        write(args.output / f'{key}-predictions.json', rows)
    write(args.output / 'metrics.json', {'input_sha256': identity, 'config_sha256': config_sha,
          'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(), 'baseline': baseline,
          'original_gpu_replay': original, 'results': results})
    print({k: v['metrics']['pooled']['mAP'] for k, v in results.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel', choices=('recording', 'temporal'), required=True)
    for arg in ('output', 'staged', 'repo'):
        parser.add_argument(f'--{arg}', type=Path, required=True)
    main(parser.parse_args())
