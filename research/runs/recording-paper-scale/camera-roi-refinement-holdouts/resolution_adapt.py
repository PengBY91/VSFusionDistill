"""Adapt identical camera heads to 640 or 960 using only frozen Train3872."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from multiview import load_detector
from refine import corners, coverage, image, load_panel, measure, write, xywh


def inputs(rows, size, staged):
    canvases = []
    scale = size / 640.
    for row in rows:
        pixels = image(staged, row)
        assert pixels.shape[:2] == (360, 640)
        height = round(pixels.shape[0] * scale)
        canvas = np.full((size, size, 3), 114, dtype=np.uint8)
        canvas[:height] = pixels if size == 640 else cv2.resize(pixels, (size, height))
        canvases.append(canvas.transpose(2, 0, 1))
    return torch.from_numpy(np.stack(canvases)).cuda().float()


@torch.inference_mode()
def evaluate(detector, validation, size, staged):
    detector.eval()
    result = []
    scale = size / 640.
    for start in range(0, len(validation), 4):
        rows = validation[start:start + 4]
        feats = detector.extract_camera_feat(inputs(rows, size, staged))
        head = detector.camera_head
        metas = [dict(img_shape=(size, size), scale_factor=(scale, scale)) for _ in rows]
        det = head.predict_by_feat(*head(feats), batch_img_metas=metas, cfg=head.test_cfg,
                                   rescale=True, with_nms=True)
        for row, detected in zip(rows, det):
            bounds = [row['width'], row['height']] * 2
            boxes = np.clip(detected.bboxes.cpu().numpy(), 0., bounds)
            for box, label, score in zip(boxes, detected.labels.tolist(), detected.scores.tolist()):
                assert np.isfinite(box).all() and np.isfinite(score)
                if np.all(box[2:] > box[:2]):
                    result.append(dict(bbox=xywh(box), category_id=label + 1, score=score,
                                       image_id=row['coco_camera_image_id']))
    return result


def labels(rows, size):
    from mmengine.structures import InstanceData
    from mmdet.structures import DetDataSample

    scale = size / 640.
    samples = []
    for row in rows:
        box = corners(row['boxes_camera'][0])
        scaled = box * scale
        assert np.max(np.abs(scaled / scale - box)) < 1e-4
        meta = dict(img_shape=(size, size), ori_shape=(row['height'], row['width']),
                    scale_factor=(scale, scale))
        instances = InstanceData(bboxes=torch.from_numpy(scaled[None]).cuda(),
                                 labels=torch.tensor(row['labels_camera'], device='cuda'))
        samples.append(DetDataSample(metainfo=meta, gt_instances=instances))
    return samples


def main(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    train, val, coco, _, archived, identity = load_panel('recording', args.staged)
    detector, config_sha = load_detector(args, identity)
    assert args.size in (640, 960)
    detector.requires_grad_(False)
    detector.camera_head.requires_grad_(True)
    opt = torch.optim.SGD(detector.camera_head.parameters(), lr=.000125,
                          momentum=.9, nesterov=True, weight_decay=.0005)
    args.output.mkdir(parents=True, exist_ok=False)

    def sample(step):
        predictions = evaluate(detector, val, args.size, args.staged)
        result = dict(metrics=measure(coco, predictions), coverage=coverage(coco, predictions))
        write(args.output / f'step-{step}.json', result)
        if step == 450:
            write(args.output / 'predictions.json', predictions)
        print(step, result['metrics']['pooled']['mAP'], flush=True)
        return result['metrics']['pooled']

    initial = sample(0)
    if args.size == 640:
        for key in ('mAP', 'AP50'):
            assert abs(initial[key] - archived['pooled'][key]) <= .0015
    for step in range(1, 451):
        rows = [train[index] for index in rng.integers(len(train), size=4)]
        with torch.no_grad():
            feats = detector.extract_camera_feat(inputs(rows, args.size, args.staged))
        detector.camera_head.train()
        losses = detector.camera_head.loss(feats, labels(rows, args.size))
        loss = sum(losses.values())
        assert torch.isfinite(loss), (step, losses)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 75 == 0:
            print(step, {key: round(float(value.detach()), 5) for key, value in losses.items()}, flush=True)
        if step in (225, 450):
            sample(step)
    state_path = args.output / 'camera-head.pth'
    torch.save(detector.camera_head.state_dict(), state_path)
    write(args.output / 'completion.json', {'size': args.size, 'input_sha256': identity,
          'config_sha256': config_sha, 'steps': 450, 'seed': 0, 'gpu': torch.cuda.get_device_name(),
          'trainable_parameters': sum(p.numel() for p in detector.parameters() if p.requires_grad)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--size', type=int, choices=(640, 960), required=True)
    for arg in ('output', 'staged', 'repo'):
        parser.add_argument(f'--{arg}', type=Path, required=True)
    main(parser.parse_args())
