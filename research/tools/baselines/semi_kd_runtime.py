"""Label-scarce cross-modal KD: sonar hard loss on labeled recordings, camera rank KD on the rest.

All arms share one loader, one forward of the full batch and one hard-loss path; they differ only
in the KD term:
  none      -- no teacher, the label-scarce baseline
  paired    -- CMOLD rank KD from the paired camera, unlabeled samples only
  shuffled  -- the same, but each unlabeled sample is paired with a camera image of another
               recording (control: a gain must come from the pairing, not from the KD form)
Unlabeled sonar boxes are kept in the samples for audit only; `masked_hard_loss` never sees them.
"""

from pathlib import Path

import torch
import torch.nn.functional as F
from mmdet.models.utils import unpack_gt_instances
from mmengine.registry import DATASETS

from prepare_scene_baselines import dump
from rank_kd_runtime import TEMPERATURE, RankKDHook, select_confident
from scene_baseline_runtime import SceneSingleModalDataset

ARMS = ('none', 'paired', 'shuffled')
MIN_OBJECTNESS = 0.10


@DATASETS.register_module()
class SemiRankKDTrainDataset(SceneSingleModalDataset):
    def __init__(self, camera_dataset, labeled, unlabeled, camera_for=None, **kwargs):
        self.camera = SceneSingleModalDataset(**camera_dataset)
        self.camera_indices = {row['sample_id']: i for i, row in enumerate(self.camera.data_list)}
        self.labeled = frozenset(labeled)
        self.unlabeled = frozenset(unlabeled)
        assert not self.labeled & self.unlabeled
        self.camera_for = dict(camera_for or {})
        assert set(self.camera_for) <= self.unlabeled
        super().__init__(**kwargs)
        ids = {row['sample_id'] for row in self.data_list}
        assert ids == self.labeled | self.unlabeled == set(self.camera_indices)

    def prepare_data(self, idx):
        sonar = super().prepare_data(idx)
        sid = sonar['sample_id']
        camera = self.camera[self.camera_indices[self.camera_for.get(sid, sid)]]
        sonar['teacher_batch'] = camera
        sonar['sonar_labeled'] = sid in self.labeled
        return sonar


def _branch_rows(outputs, index):
    return tuple([level[index] for level in part] for part in outputs)


def masked_hard_loss(model, inputs, samples, labeled):
    """Detection loss of the sonar-only head on labeled rows of one shared forward."""
    head = model.uncoupled_sonar_head
    outputs = head(model.extract_sonar_feat(inputs['sonar']))
    index = torch.nonzero(labeled, as_tuple=False).flatten()
    weight = model.loss_weights.get('uncoupled_sonar', 1.0)
    if len(index):
        chosen = [samples['sonar'][i] for i in index.tolist()]
        gts, ignores, metas = unpack_gt_instances(chosen)
        raw = head.loss_by_feat(*_branch_rows(outputs, index), gts, metas, ignores)
    else:
        zero = sum(level.sum() for part in outputs for level in part) * 0
        raw = {name: zero for name in ('loss_cls', 'loss_bbox', 'loss_obj')}
    return {f'uncoupled_sonar/{k}': v * weight for k, v in raw.items()}, outputs


def masked_rank_responses(student, teacher, mask):
    """CMOLD eq. (10)-(19) rank KD averaged over the masked (unlabeled) samples only."""
    so, sc, sn = student
    to, tc, tn = teacher
    width = min(so.shape[1], to.shape[1])
    counts = torch.minimum(sn, tn)
    matched = torch.arange(width, device=so.device)[None, :] < counts[:, None]
    per_obj = (so[:, :width].sigmoid() - to[:, :width].detach().sigmoid()).square()
    per_cls = F.kl_div(F.log_softmax(sc[:, :width] / TEMPERATURE, dim=-1),
                       F.softmax(tc[:, :width].detach() / TEMPERATURE, dim=-1), reduction='none').sum(-1)
    denominator = counts.clamp_min(1)
    obj = per_obj.masked_fill(~matched, 0).sum(1) / denominator
    cls = per_cls.masked_fill(~matched, 0).sum(1) / denominator
    m = mask.to(obj.dtype)
    n = m.sum().clamp_min(1)
    return {'obj': 0.5 * (obj * m).sum() / n,
            'cls': 0.5 * TEMPERATURE ** 2 * (cls * m).sum() / n,
            'pairs': (counts.float() * m).sum() / n,
            'active': ((counts > 0).float() * m).sum() / n}


def kd_weight(epoch, warmup_epochs):
    """0 for the first `warmup_epochs` epochs (0-based), 1 afterwards."""
    return 0.0 if epoch < warmup_epochs else 1.0


class SemiKDHook(RankKDHook):
    """Replace model.loss with masked hard loss plus (optionally) unlabeled-only camera rank KD."""

    def __init__(self, teacher, *, warmup_epochs, branch='both'):
        assert branch in ('both', 'obj', 'cls')
        super().__init__(teacher, [], minimum_objectness=MIN_OBJECTNESS)
        self.warmup_epochs = warmup_epochs
        self.branch = branch
        self.labeled = None
        self.epoch = 0
        self.force_kd = False          # preflight: check KD gradients before the warmup ends
        self.audit = None

    def compute(self, model, inputs, samples):
        labeled = self.labeled.to(inputs['sonar'].device)
        losses, outputs = masked_hard_loss(model, inputs, samples, labeled)
        if self.teacher is None:
            return losses
        ids, targets = self.targets
        assert [s.sample_id for s in samples['sonar']] == ids
        student = select_confident(model.uncoupled_sonar_head, outputs, samples['sonar'],
                                   minimum_objectness=MIN_OBJECTNESS)
        kd = masked_rank_responses(student, targets, ~labeled)
        weight = 1.0 if self.force_kd else kd_weight(self.epoch, self.warmup_epochs)
        for name in ('obj', 'cls'):
            if self.branch in ('both', name):
                losses[f'kd/loss_{name}'] = weight * kd[name]
            else:
                losses[f'kd/diagnostic_{name}'] = kd[name].detach()
        losses.update({'kd/mean_pairs': kd['pairs'].detach(), 'kd/active_fraction': kd['active'].detach(),
                       'kd/weight': torch.tensor(weight, device=labeled.device),
                       'kd/unlabeled_fraction': (~labeled).float().mean()})
        return losses

    def before_train(self, runner):
        model = runner.model

        def loss(batch_inputs, batch_data_samples):
            losses = self.compute(model, batch_inputs, batch_data_samples)
            if not torch.isfinite(sum(v for k, v in losses.items() if 'loss' in k)):
                raise FloatingPointError('Nonfinite detection or KD loss before optimizer step')
            return losses

        model.loss = loss
        self.audit = dict(unlabeled=0, teacher_available=0, teacher_class_matches_sonar_gt=0)

    def prepare_batch(self, data_batch, epoch=0):
        """Pop the sidecar keys, run the teacher; usable from preflight without a runner."""
        ids = data_batch['sample_id']
        labeled = data_batch.pop('sonar_labeled')
        camera = data_batch.pop('teacher_batch')
        self.labeled = torch.as_tensor(labeled, dtype=torch.bool)
        self.epoch = epoch
        if self.teacher is None:
            self.targets = (ids, None)
            return
        targets = self.teacher_forward(camera, ids)
        self.targets = (ids, targets)
        if self.audit is not None:
            _, classes, counts = targets
            gt = torch.cat([s.gt_instances.labels for s in data_batch['data_samples_sonar']]).to(counts.device)
            unl = ~self.labeled.to(counts.device)
            hit = (counts > 0) & (classes[:, 0].argmax(-1) == gt)
            self.audit['unlabeled'] += int(unl.sum())
            self.audit['teacher_available'] += int(((counts > 0) & unl).sum())
            self.audit['teacher_class_matches_sonar_gt'] += int((hit & unl).sum())

    def before_train_iter(self, runner, batch_idx, data_batch=None):
        self.prepare_batch(data_batch, runner.epoch)

    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        self.targets = self.labeled = None

    def after_train_epoch(self, runner):
        if self.audit is not None and self.teacher is not None:
            dump(Path(runner.work_dir) / f'kd-targets-epoch{runner.epoch + 1:03d}.json',
                 dict(self.audit, kd_weight=kd_weight(runner.epoch, self.warmup_epochs)))
            self.audit = dict.fromkeys(self.audit, 0)
