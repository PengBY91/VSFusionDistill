"""Verify the 640/960 transforms and run an actual-raw forward pass at each size."""

from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
from time import perf_counter
import sys

import numpy as np
import torch
from mmcv.transforms import BaseTransform
from mmengine.config import Config
from mmengine.dataset import Compose, pseudo_collate
from mmengine.registry import TRANSFORMS
from mmengine.utils import import_modules_from_strings
from mmdet.registry import MODELS
from mmdet.utils import register_all_modules

from inputs import DATA, OUTPUT, ROOT, RUN, digest, dump, read


@TRANSFORMS.register_module()
class CameraPrecisionCanvas(BaseTransform):
    def __init__(self, size):
        self.size = size

    def transform(self, results):
        image = results['img_camera']
        channels, height, width = image.shape
        assert channels == 3 and height <= self.size and width <= self.size
        assert results['img_sonar'] is None
        padded = np.full((3, self.size, self.size), 114, dtype=image.dtype)
        padded[:, :height, :width] = image
        results['img_camera'] = padded
        return results


def resized_pipeline(pipeline, size):
    spec = deepcopy(pipeline)
    resize, = [t for t in spec if t['type'] == 'AOPairedResize']
    resize['camera_size'] = (size, size)
    canvas, = [t for t in spec if t['type'] == 'SceneFixedCanvas']
    canvas.clear()
    canvas.update(type='CameraPrecisionCanvas', size=size)
    return Compose(spec)


def geometry_check(transform, row, size):
    source = dict(row, fp_camera=str(DATA / row['fp_camera']))
    packed = transform(source)
    sample = packed['data_samples_camera']
    label, = sample.gt_instances.labels.tolist()
    assert label == row['labels_camera'][0]
    assert sample.ori_shape == (360, 640)
    assert sample.img_shape == (size * 9 // 16, size)
    assert sample.scale_factor == (size / 640, size / 640)
    assert sample.coco_image_id == row['coco_camera_image_id']
    assert packed['img_camera'].shape == (3, size, size)
    assert np.all(packed['img_camera'][:, sample.img_shape[0]:, :] == 114)
    x, y, w, h = row['boxes_camera'][0]
    original_box = np.array([x, y, x+w, y+h])
    original_scale = np.tile(sample.scale_factor, 2)
    recovered = np.asarray(sample.gt_instances.bboxes[0]) / original_scale
    error = float(np.max(abs(recovered - original_box)))
    assert error < .0001
    return packed, error


def main(repo):
    torch.set_num_threads(4)
    sys.path[:0] = [str(repo), str(ROOT / 'tools/baselines')]
    register_all_modules()
    parent = RUN / 'camera-diagnostics/source'
    cfg_path = parent / 'resolved_config.py'
    cfg = Config.fromfile(str(cfg_path), import_custom_modules=False)
    import_modules_from_strings(**cfg.custom_imports)
    assert cfg.test_dataloader is None and cfg.model.fused_sonar_head is None
    weight_path = parent / 'raw_epoch_50.pth'
    status = read(parent / 'status.json')
    assert digest(weight_path) == status['raw_sha256']
    model = MODELS.build(cfg.model)
    checkpoint = torch.load(weight_path, map_location='cpu', weights_only=False)
    identity = checkpoint['workflow_weight_identity']
    assert identity['kind'] == 'raw' and identity['epoch'] == 50
    assert identity['parent_sha256'] == status['checkpoint_sha256']
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device).eval()

    source_images = {role: {r['sample_id']: r for r in read(DATA / f'camera-{role}-dataset.json')}
                     for role in ('train', 'val')}
    review_path = OUTPUT / 'E1-freeze.json'
    review = list(read(review_path)['members'].values())
    by_size = {}
    for size in (640, 960):
        pipelines = {'train': resized_pipeline(cfg.train_dataloader.dataset.pipeline, size),
                     'val': resized_pipeline(cfg.test_pipeline, size)}
        legacy = Compose(cfg.test_pipeline) if size == 640 else None
        probes = {'train': {}, 'val': {}}
        worst = 0.0
        for item in sorted(review, key=lambda row: row['sample']):
            role = item['role']
            row = source_images[role][item['sample']]
            packed, error = geometry_check(pipelines[role], row, size)
            worst = max(worst, error)
            cat = item['annotation']['category_id']
            if cat not in probes[role]:
                if legacy and role == 'val':
                    original = legacy(dict(row, fp_camera=str(DATA / row['fp_camera'])))
                    assert np.array_equal(packed['img_camera'], original['img_camera'])
                    assert packed['data_samples_camera'].metainfo == original['data_samples_camera'].metainfo
                probes[role][cat] = packed
        if device == 'cuda':
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        with torch.inference_mode():
            batch = pseudo_collate(list(probes['val'].values()))
            predictions = model.test_step(batch)['camera']
            prepared = model.data_preprocessor(batch, training=False)
            network_boxes = model.predict(prepared['inputs'], prepared['data_samples'], rescale=False)['camera']
        if device == 'cuda':
            torch.cuda.synchronize()
        elapsed = perf_counter() - start
        assert len(predictions) == 3
        counts = {}
        prediction_error = 0.0
        for output, resized, probe in zip(predictions, network_boxes, probes['val'].values()):
            metadata = probe['data_samples_camera'].metainfo
            assert all(output.metainfo[key] == metadata[key] for key in metadata)
            assert output.batch_input_shape == (size, size)
            assert torch.isfinite(output.pred_instances.bboxes).all()
            assert torch.isfinite(output.pred_instances.scores).all()
            count = len(output.pred_instances)
            assert 1 <= count <= 100
            assert torch.equal(output.pred_instances.labels, resized.pred_instances.labels)
            error = (output.pred_instances.bboxes - resized.pred_instances.bboxes / (size / 640)).abs()
            prediction_error = max(prediction_error, float(error.max()))
            assert prediction_error < .0001
            counts[output.sample_id] = count
        model.train()
        with torch.no_grad():
            training_batch = pseudo_collate(list(probes['train'].values()))
            prepared_train = model.data_preprocessor(training_batch, training=True)
            losses = model.loss(prepared_train['inputs'], prepared_train['data_samples'])
        assert losses and all(torch.isfinite(value).all() for value in losses.values())
        # Undo transient running-stat changes before testing the next size.
        model.load_state_dict(checkpoint['state_dict'], strict=True)
        model.eval()
        by_size[size] = dict(max_bbox_roundtrip_error_px=worst, checked_frames=len(review),
                             max_model_prediction_rescale_error_px=prediction_error,
                             inference_batch_size=len(probes['val']), inference_predictions=counts,
                             train_forward_batch_size=len(probes['train']),
                             train_forward_samples=[row['sample_id'] for row in probes['train'].values()],
                             finite_train_forward_losses={key: float(value) for key, value in losses.items()},
                             elapsed_seconds=elapsed,
                             peak_allocated_cuda_bytes=torch.cuda.max_memory_allocated() if device == 'cuda' else None)
    dump(OUTPUT / 'E4-preflight.json', dict(device=device, torch_version=str(torch.__version__),
        cuda=torch.version.cuda, compiled_cuda_available=torch.cuda.is_available(),
        raw_sha256=digest(weight_path), config_sha256=digest(cfg_path), sampled_frames_sha256=digest(review_path),
        results=by_size, optimizer_updates=0))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('repo', type=Path, help='Local VSFusionDistill code checkout')
    main(parser.parse_args().repo.resolve())
