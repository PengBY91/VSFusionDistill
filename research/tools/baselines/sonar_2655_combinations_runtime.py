"""Training-only sonar mirroring and multi-view response distillation."""

from hashlib import blake2b
from pathlib import Path

import numpy as np
import torch
from mmengine.hooks import Hook
from torch import nn

from prepare_scene_baselines import dump
from rank_kd_runtime import RankKDHook, cmold_responses, flatten_rank_inputs, select_confident


class SonarMirror(Hook):
    priority = 'HIGHEST'

    def __init__(self, seed):
        self.seed = seed
        self.visits = self.flips = 0

    def apply(self, batch, epoch):
        decisions = []
        for image, sample in zip(batch['img_sonar'], batch['data_samples_sonar'], strict=True):
            digest = blake2b(f'sonar-horizontal:{self.seed}:{epoch}:{sample.sample_id}'.encode(), digest_size=8).digest()
            flip = digest[0] < 128
            decisions.append(flip)
            if flip:
                height, width = sample.img_shape
                image[:, :height, :width] = image[:, :height, :width][:, :, ::-1].copy()
                boxes = sample.gt_instances.bboxes
                boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
        batch['flip_applied'] = decisions
        return decisions

    def before_train_iter(self, runner, batch_idx, data_batch=None):
        choices = self.apply(data_batch, runner.epoch)
        self.visits += len(choices)
        self.flips += sum(choices)

    def after_train_epoch(self, runner):
        assert self.visits == len(runner.train_dataloader.dataset) and 0 < self.flips < self.visits
        dump(Path(runner.work_dir) / f'sonar-mirror-{runner.epoch + 1:02d}.json',
             dict(visits=self.visits, flips=self.flips, seed=self.seed))
        self.visits = self.flips = 0


def optical_view(batch, factor):
    if factor == 1:
        return batch
    images = []
    for image, sample in zip(batch['img_camera'], batch['data_samples_camera'], strict=True):
        height, width = sample.img_shape
        view = image.copy()
        pixels = image[:, :height, :width].astype(np.float32)
        view[:, :height, :width] = np.clip(pixels * factor, 0, 255).astype(image.dtype)
        images.append(view)
    return {**batch, 'img_camera': images}


class FusionHead(nn.Linear):
    """Residual objectness and category logits on acoustic candidates."""

    def __init__(self):
        super().__init__(8, 4)
        nn.init.zeros_(self.weight)
        nn.init.zeros_(self.bias)

    def residual(self, sonar, optical):
        def probabilities(logits):
            return torch.cat((logits[..., :1].sigmoid(), logits[..., 1:].softmax(dim=-1)), dim=-1)

        sonar_features = probabilities(sonar)
        optical_features = torch.zeros_like(sonar_features) if optical is None else probabilities(optical)
        return self(torch.cat((sonar_features, optical_features), dim=-1))


@torch.no_grad()
def acoustic_candidates(teacher, batch, threshold=.10, *, decode=False):
    packed = teacher.data_preprocessor(batch, training=False)
    samples = packed['data_samples']['sonar']
    head = teacher.uncoupled_sonar_head
    outputs = head(teacher.extract_sonar_feat(packed['inputs']['sonar']))
    if not decode:
        objects, classes, counts = select_confident(head, outputs, samples, minimum_objectness=threshold)
        return torch.cat((objects[..., None], classes), dim=-1), counts, samples
    objects, classes, valid, priors, _ = flatten_rank_inputs(head, outputs, samples)
    keep = valid & (objects.sigmoid() >= threshold)
    counts = keep.sum(dim=1)
    width = max(1, int(counts.max()))
    indices = objects.masked_fill(~keep, -torch.inf).argsort(dim=1, descending=True, stable=True)[:, :width]
    batch_index = torch.arange(len(samples), device=indices.device)[:, None]
    regression = torch.cat([box.flatten(2) for box in outputs[1]], dim=2).transpose(1, 2)
    boxes = head._bbox_decode(priors[indices].reshape(-1, 4), regression[batch_index, indices].reshape(-1, 4))
    logits = torch.cat((objects[batch_index, indices, None], classes[batch_index, indices]), dim=-1)
    return logits, counts, samples, boxes.reshape(len(samples), width, 4)


def fused_candidates(sonar, counts, camera, head, threshold=.10):
    scores = sonar
    if head is not None:
        if camera is None:
            scores = sonar + head.residual(sonar, None)
        else:
            objects, classes, camera_counts = camera
            optical = torch.cat((objects[:, :1, None], classes[:, :1]), dim=-1)
            optical = optical.expand(-1, sonar.shape[1], -1)
            scores = sonar + head.residual(sonar, optical) * (camera_counts[:, None, None] > 0)
    new_objects = scores[..., 0]
    mask = torch.arange(sonar.shape[1], device=sonar.device)[None, :] < counts[:, None]
    keep = mask & (new_objects.sigmoid() >= threshold)
    indices = new_objects.masked_fill(~keep, -torch.inf).argsort(dim=1, descending=True, stable=True)
    batch = torch.arange(len(sonar), device=sonar.device)[:, None]
    return new_objects[batch, indices], scores[batch, indices, 1:], keep.sum(dim=1)


class CombinationKD(RankKDHook):
    def __init__(self, camera, indices, multiview, fusion=None, *, branch='both', acoustic_only=False,
                 audit_targets=False):
        super().__init__(camera, indices, response_fn=self.branch_responses, minimum_objectness=.10)
        self.factors = (1, .85, 1.15) if multiview else (1,)
        self.fusion = fusion
        self.branch = branch
        self.acoustic_only = acoustic_only
        self.audit_targets = audit_targets
        self.target_counts = None

    @staticmethod
    def average_responses(student, targets):
        responses = [cmold_responses(student, teacher) for teacher in targets]
        return {key: torch.stack([item[key] for item in responses]).mean() for key in responses[0]}

    def branch_responses(self, student, targets):
        losses = self.average_responses(student, targets)
        if self.branch != 'both':
            disabled = 'cls' if self.branch == 'obj' else 'obj'
            losses[f'kd/diagnostic_{disabled}'] = losses.pop(f'kd/loss_{disabled}').detach()
        return losses

    @torch.no_grad()
    def targets_for_batch(self, batch):
        ids = batch['sample_id']
        camera = batch.pop('teacher_batch')
        views = [None] if self.acoustic_only else [
            self.teacher_forward(optical_view(camera, factor), ids) for factor in self.factors]
        if self.fusion is None:
            return views
        teacher, head = self.fusion
        sonar, counts, samples = acoustic_candidates(teacher, batch)
        assert [sample.sample_id for sample in samples] == ids
        return [fused_candidates(sonar, counts, view, head) for view in views]

    def before_train_iter(self, runner, batch_idx, data_batch=None):
        targets = self.targets_for_batch(data_batch)
        self.targets = (data_batch['sample_id'], targets)
        if self.audit_targets:
            assert len(targets) == 1
            _, classes, counts = targets[0]
            labels = torch.cat([sample.gt_instances.labels for sample in data_batch['data_samples_sonar']])
            mirror = torch.as_tensor(data_batch['flip_applied'], device=counts.device, dtype=torch.bool)
            available = counts > 0
            correct = available & (classes[:, 0].argmax(-1) == labels.to(counts.device))
            batch_counts = torch.stack([torch.stack((mask.sum(), (mask & available).sum(),
                                      (mask & correct).sum(), (counts * mask).sum())) for mask in (~mirror, mirror)])
            self.target_counts = batch_counts if self.target_counts is None else self.target_counts + batch_counts

    def diagnose(self, runner, epoch):
        if not self.audit_targets:
            super().diagnose(runner, epoch)

    def after_train_epoch(self, runner):
        if not self.audit_targets:
            return super().after_train_epoch(runner)
        counts = self.target_counts.tolist()
        assert sum(row[0] for row in counts) == len(runner.train_dataloader.dataset)
        names = ('samples', 'available', 'top1_correct_class', 'retained_candidates')
        dump(Path(runner.work_dir) / f'actual-kd-targets-{runner.epoch + 1:02d}.json',
             {key: dict(zip(names, row, strict=True)) for key, row in zip(('original', 'mirror'), counts, strict=True)})
        self.target_counts = None


def preflight_combination(model, kd, inputs, samples, target):
    head = model.uncoupled_sonar_head
    captured = []
    handle = head.register_forward_hook(lambda _m, _i, output: captured.append(output))
    try:
        detection = model.loss(inputs, samples)
    finally:
        handle.remove()
    assert len(captured) == 1
    classes, boxes, objects = captured[0]
    shifted = select_confident(head, (classes, boxes, [response + 4 for response in objects]),
                               samples['sonar'], minimum_objectness=.10)
    soft = kd.branch_responses(shifted, target)
    assert soft['kd/mean_pairs'] > 0 and torch.isfinite(sum(soft.values()))
    for name, layers in (('obj', head.multi_level_conv_obj), ('cls', head.multi_level_conv_cls)):
        if kd.branch not in ('both', name):
            assert f'kd/loss_{name}' not in soft and not soft[f'kd/diagnostic_{name}'].requires_grad
            continue
        grads = torch.autograd.grad(soft[f'kd/loss_{name}'], tuple(layers.parameters()), retain_graph=True)
        assert all(torch.isfinite(grad).all() for grad in grads) and any(torch.count_nonzero(grad) for grad in grads)
    teacher_modules = [kd.teacher] if kd.fusion is None else [kd.teacher, *(module for module in kd.fusion if module is not None)]
    assert all(not teacher.training and all(not p.requires_grad and p.grad is None for p in teacher.parameters())
               for teacher in teacher_modules)
    return detection, soft
