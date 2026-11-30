"""Train-only camera sidecar and objectness-ranked response KD for sonar YOLOX."""
from copy import deepcopy
from hashlib import blake2b
from pathlib import Path

import cv2
import torch
import torch.nn.functional as F
from mmengine.dataset import pseudo_collate
from mmengine.hooks import Hook
from mmengine.registry import DATASETS, HOOKS

from prepare_scene_baselines import dump
from scene_baseline_runtime import SceneSingleModalDataset

TEMPERATURE = 2.0
BLUR_PROBABILITY = 0.5


def gaussian_view(image, sample, sigma):
    height, width = sample.img_shape
    view = image.copy()
    area = image[:, :height, :width].transpose(1, 2, 0)
    kernel = 2 * int(3 * sigma) + 1
    view[:, :height, :width] = cv2.GaussianBlur(area, (kernel, kernel), sigma).transpose(2, 0, 1)
    return view


def camera_view(batch, sigmas):
    """Transform only valid camera pixels, preserving metadata and padding."""
    images = batch["img_camera"]
    samples = batch["data_samples_camera"]
    assert len(images) == len(samples) == len(sigmas)
    return {**batch, "img_camera": [
        gaussian_view(image, sample, sigma) if sigma else image
        for image, sample, sigma in zip(images, samples, sigmas)
    ]}


def blur_decision(sample_id, epoch):
    word = blake2b(f"kd-camera-blur:0:{epoch}:{sample_id}".encode(), digest_size=8).digest()
    return int.from_bytes(word, "big") < (1 << 63)


@DATASETS.register_module()
class RankKDTrainDataset(SceneSingleModalDataset):
    def __init__(self, camera_dataset, **kwargs):
        self.camera = SceneSingleModalDataset(**camera_dataset)
        self.camera_indices = {
            row["sample_id"]: i for i, row in enumerate(self.camera.data_list)
        }
        super().__init__(**kwargs)

    def prepare_data(self, idx):
        sonar = super().prepare_data(idx)
        camera = self.camera[self.camera_indices[sonar["sample_id"]]]
        if sonar["sample_id"] != camera["sample_id"]:
            raise RuntimeError("Camera/sonar pair ID mismatch")
        sonar["teacher_batch"] = camera
        return sonar


def flatten_rank_inputs(head, outputs, samples):
    classes, _, objects = outputs
    sizes = [obj.shape[-2:] for obj in objects]
    object_logits = torch.cat([obj.flatten(1) for obj in objects], dim=1)
    class_logits = torch.cat([cls.flatten(2) for cls in classes], dim=2)
    priors = torch.cat(head.prior_generator.grid_priors(
        sizes, dtype=object_logits.dtype, device=object_logits.device, with_stride=True
    ))
    centers = priors[:, :2] + 0.5 * priors[:, 2:]
    hw = object_logits.new_tensor([sample.img_shape for sample in samples])
    valid = (centers[None] < hw[:, None, [1, 0]]).all(dim=-1)
    return object_logits, class_logits.transpose(1, 2), valid, priors, sizes


def select_first(head, outputs, samples, *, diagnostic=False):
    object_logits, class_logits, valid, priors, sizes = flatten_rank_inputs(head, outputs, samples)
    ranked = object_logits.detach().masked_fill(~valid, -torch.inf)
    indices = ranked.argmax(dim=1)
    batch = torch.arange(len(samples), device=indices.device)
    obj = object_logits[batch, indices].masked_fill(~valid[batch, indices], torch.nan)
    cls = class_logits[batch, indices]
    if not diagnostic:
        return obj, cls

    box_deltas = torch.cat([box.flatten(2) for box in outputs[1]], dim=2)
    decoded = head._bbox_decode(priors[indices], box_deltas.transpose(1, 2)[batch, indices])
    targets = torch.cat([sample.gt_instances.bboxes for sample in samples])
    overlaps = head.assigner.iou_calculator(decoded, targets, is_aligned=True)
    rows = []
    for sid, j, score, logits, iou in zip(
            (sample.sample_id for sample in samples), indices.tolist(),
            obj.sigmoid().tolist(), cls.tolist(), overlaps.tolist()):
        for level, (height, width) in enumerate(sizes):
            if j < height * width:
                row, col = divmod(j, width)
                rows.append(dict(sample_id=sid, level=level, row=row, col=col,
                                 objectness=score, class_logits=logits, iou=iou))
                break
            j -= height * width
    return (obj, cls), rows


def select_confident(head, outputs, samples, *, minimum_objectness):
    objects, classes, valid, _, _ = flatten_rank_inputs(head, outputs, samples)
    scores = objects.detach().sigmoid()
    keep = valid & (scores >= minimum_objectness)
    counts = keep.sum(dim=1)
    width = max(1, int(counts.max()))
    indices = scores.masked_fill(~keep, -torch.inf).argsort(dim=1, descending=True, stable=True)[:, :width]
    ranked_objects = objects.gather(1, indices)
    ranked_classes = classes.gather(1, indices[..., None].expand(-1, -1, classes.shape[-1]))
    return ranked_objects, ranked_classes, counts


def cmold_responses(student, teacher):
    so, sc, sn = student
    to, tc, tn = teacher
    width = min(so.shape[1], to.shape[1])
    counts = torch.minimum(sn, tn)
    matched = torch.arange(width, device=so.device)[None, :] < counts[:, None]
    denominator = counts.clamp_min(1)
    obj = (so[:, :width].sigmoid() - to[:, :width].detach().sigmoid()).square()
    cls = F.kl_div(F.log_softmax(sc[:, :width] / TEMPERATURE, dim=-1),
                   F.softmax(tc[:, :width].detach() / TEMPERATURE, dim=-1),
                   reduction="none").sum(dim=-1)
    return {
        "kd/loss_obj": 0.5 * (obj.masked_fill(~matched, 0).sum(dim=1) / denominator).mean(),
        "kd/loss_cls": 0.5 * TEMPERATURE ** 2 * (cls.masked_fill(~matched, 0).sum(dim=1) / denominator).mean(),
        "kd/mean_pairs": counts.float().mean(),
        "kd/active_fraction": (counts > 0).float().mean(),
        "kd/teacher_candidates": tn.float().mean(),
        "kd/student_candidates": sn.float().mean(),
    }


def responses(student, teacher):
    so, sc = student
    to, tc = (value.detach() for value in teacher)
    obj = F.mse_loss(so.sigmoid(), to.sigmoid())
    cls = F.kl_div(F.log_softmax(sc / TEMPERATURE, dim=-1),
                   F.softmax(tc / TEMPERATURE, dim=-1), reduction="batchmean")
    return {"kd/loss_obj": 0.5 * obj, "kd/loss_cls": 0.5 * TEMPERATURE ** 2 * cls}


@HOOKS.register_module()
class RankKDSonarValHook(Hook):
    """Use the frozen A dataloader specification for sonar-only validation."""

    priority = 80

    def __init__(self, data_root, val_spec, expected_count=445, interval=10):
        self.data_root = Path(data_root)
        self.val_spec = val_spec
        self.expected_count = expected_count
        self.interval = interval
        self.loader = None

    def after_train_epoch(self, runner):
        epoch = runner.epoch + 1
        if epoch % self.interval:
            return
        from mmengine.runner import Runner
        from aodet.cuda_compat import install_nms_cpu_fallback
        from camera_baseline_runtime import evaluate_val

        if self.loader is None:
            self.loader = Runner.build_dataloader(deepcopy(self.val_spec), seed=0)
            assert len(self.loader.dataset) == self.expected_count
        model = runner.model
        was_training = model.training

        class Adapter:
            def eval(self):
                model.eval()

            def test_step(self, batch):
                return {"camera": model.test_step(batch)["sonar_uncoupled"]}

        install_nms_cpu_fallback()
        try:
            evaluate_val(Adapter(), self.loader, self.data_root / "sonar-val-coco.json",
                         Path(runner.work_dir) / f"monitor_val_actual_raw_epoch{epoch:03d}")
        finally:
            model.train(was_training)


class RankKDHook(Hook):
    """Keep the frozen teacher outside the student, EMA and optimizer."""

    def __init__(self, teacher, diagnostic_indices, blur_sigma=0, response_fn=responses,
                 minimum_objectness=None):
        self.teacher = teacher
        self.diagnostic_indices = diagnostic_indices
        self.blur_sigma = blur_sigma
        self.response_fn = response_fn
        self.minimum_objectness = minimum_objectness
        self.targets = None
        self.blurred = 0
        self.seen = 0

    def select(self, head, outputs, samples, diagnostic):
        if diagnostic or self.minimum_objectness is None:
            return select_first(head, outputs, samples, diagnostic=diagnostic)
        return select_confident(head, outputs, samples, minimum_objectness=self.minimum_objectness)

    @torch.no_grad()
    def teacher_forward(self, batch, sample_ids, diagnostic=False):
        packed = self.teacher.data_preprocessor(batch, training=False)
        samples = packed["data_samples"]["camera"]
        assert [sample.sample_id for sample in samples] == list(sample_ids)
        head = self.teacher.camera_head
        outs = head(self.teacher.extract_camera_feat(packed["inputs"]["camera"]))
        return self.select(head, outs, samples, diagnostic)

    def kd_detection(self, model, original_loss, inputs, samples, diagnostic=False):
        head = model.uncoupled_sonar_head
        captured = []
        handle = head.register_forward_hook(lambda module, args, output: captured.append(output))
        try:
            losses = original_loss(inputs, samples)
        finally:
            handle.remove()
        assert len(captured) == 1 and inputs["camera"] is None
        selected = self.select(head, captured[0], samples["sonar"], diagnostic)
        return losses, selected

    def before_train(self, runner):
        model = runner.model
        original = model.loss

        def loss(batch_inputs, batch_data_samples):
            det, student = self.kd_detection(
                model, original, batch_inputs, batch_data_samples)
            camera_ids, targets = self.targets
            assert [s.sample_id for s in batch_data_samples["sonar"]] == camera_ids
            det.update(self.response_fn(student, targets))
            if not torch.isfinite(sum(det.values())):
                raise FloatingPointError("Nonfinite detection or KD loss before optimizer step")
            return det

        model.loss = loss
        self.diagnose(runner, 0)

    def before_train_iter(self, runner, batch_idx, data_batch=None):
        ids = data_batch["sample_id"]
        camera = data_batch.pop("teacher_batch")
        if self.blur_sigma:
            sigmas = [self.blur_sigma if blur_decision(sid, runner.epoch) else 0 for sid in ids]
            self.blurred += sum(bool(sigma) for sigma in sigmas)
            self.seen += len(ids)
            camera = camera_view(camera, sigmas)
        self.targets = (ids, self.teacher_forward(camera, ids))

    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        self.targets = None

    def after_train_epoch(self, runner):
        if self.blur_sigma:
            dump(Path(runner.work_dir) / f"camera_augmentation_epoch{runner.epoch + 1:03d}.json",
                 dict(blurred_pairs=self.blurred, total_pairs=self.seen, sigma=self.blur_sigma))
            self.blurred = self.seen = 0
        if (runner.epoch + 1) % 10 == 0:
            self.diagnose(runner, runner.epoch + 1)

    @torch.no_grad()
    def diagnose(self, runner, epoch):
        dataset = runner.train_dataloader.dataset
        model = runner.model
        was_training = model.training
        model.eval()
        rows = []
        try:
            for offset in range(0, len(self.diagnostic_indices), 8):
                indices = self.diagnostic_indices[offset:offset + 8]
                batch = pseudo_collate([dataset[i] for i in indices])
                camera_batch = batch.pop("teacher_batch")
                _, cameras = self.teacher_forward(camera_batch, batch["sample_id"], diagnostic=True)
                if self.blur_sigma:
                    blurred = camera_view(camera_batch, [self.blur_sigma] * len(indices))
                    _, blurred_rows = self.teacher_forward(blurred, batch["sample_id"], diagnostic=True)
                packed = model.data_preprocessor(batch, training=False)
                head = model.uncoupled_sonar_head
                outs = head(model.extract_sonar_feat(packed["inputs"]["sonar"]))
                _, sonars = select_first(head, outs, packed["data_samples"]["sonar"], diagnostic=True)
                batch_rows = [dict(camera=c, sonar=s) for c, s in zip(cameras, sonars)]
                if self.blur_sigma:
                    for row, c in zip(batch_rows, blurred_rows):
                        row["camera_blur"] = c
                rows.extend(batch_rows)
        finally:
            model.train(was_training)
        hits = {side: sum(row[side]["iou"] >= 0.5 for row in rows)
                for side in ("camera", "sonar")}
        hits["both"] = sum(min(row["camera"]["iou"], row["sonar"]["iou"]) >= 0.5 for row in rows)
        if self.blur_sigma:
            hits["camera_blur"] = sum(row["camera_blur"]["iou"] >= 0.5 for row in rows)
            hits["both_blur"] = sum(min(row["camera_blur"]["iou"], row["sonar"]["iou"]) >= 0.5
                                    for row in rows)
        dump(Path(runner.work_dir) / f"rank_diagnostics_epoch{epoch:03d}.json",
             dict(indices=self.diagnostic_indices, count=len(rows), iou_threshold=0.5,
                  hits=hits, rows=rows))
