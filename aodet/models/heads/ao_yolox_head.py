"""YOLOX head whose objectness loss honours ignore regions.

mmdet 3.3's ``YOLOXHead`` passes ``batch_gt_instances_ignore`` to the
assigner only; the objectness loss still treats every non-positive prior
as background, and a frame without GT returns early with all-zero
objectness targets.  On UXO that matters: about 46% of the training
frames carry only a *projected* sonar box (the target is physically
there, its echo did not pass the blob gate) and, with
``sonar_gt_sources=("blob",)``, those frames teach the sonar head "no
object here" exactly where the camera sees one (doc/logs/2026-11-08-
baseline-bottleneck-code-audit.md §2.1).

``AOYOLOXHead`` zeroes the objectness-loss weight of every prior whose
centre falls inside an ignore box (expanded by ``ignore_margin_px``);
positives are never ignored.  With no ignore boxes in the batch the loss
is bit-identical to ``YOLOXHead`` (unit test).
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn
from mmdet.models.dense_heads import YOLOXHead
from mmdet.registry import MODELS
from torch import Tensor

__all__ = ["AOYOLOXHead"]


class _WeightedObjLoss(nn.Module):
    """Wraps the objectness loss so loss_by_feat's call picks up a
    per-prior weight prepared just before it (positives keep weight 1)."""

    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner
        self.pending: Optional[Tensor] = None

    def forward(self, pred: Tensor, target: Tensor, *args, **kwargs):
        w = self.pending
        self.pending = None
        if w is None:
            return self.inner(pred, target, *args, **kwargs)
        w = torch.maximum(w.view_as(target).to(target.dtype), target)
        return self.inner(pred, target, *args, weight=w, **kwargs)


@MODELS.register_module()
class AOYOLOXHead(YOLOXHead):
    """YOLOXHead + objectness ignore regions.

    Args:
        ignore_margin_px: ignore boxes are expanded by this many input
            pixels on every side before the prior-centre test (the
            projected boxes sit a median 25 px off the echo).
        Other args: as ``YOLOXHead``.
    """

    def __init__(self, *args, ignore_margin_px: float = 0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.ignore_margin_px = float(ignore_margin_px)
        self.loss_obj = _WeightedObjLoss(self.loss_obj)

    def _ignore_weight(self, featmap_sizes, device, dtype,
                       batch_gt_instances_ignore) -> Optional[Tensor]:
        if not batch_gt_instances_ignore or all(
                g is None or len(g) == 0 for g in batch_gt_instances_ignore):
            return None
        priors = torch.cat(self.prior_generator.grid_priors(
            featmap_sizes, dtype=dtype, device=device, with_stride=True))
        cx, cy = priors[:, 0], priors[:, 1]
        m = self.ignore_margin_px
        ws = []
        for g in batch_gt_instances_ignore:
            w = torch.ones_like(cx)
            if g is not None and len(g):
                b = g.bboxes.to(device=device, dtype=dtype)
                inside = ((cx[:, None] >= b[None, :, 0] - m)
                          & (cx[:, None] <= b[None, :, 2] + m)
                          & (cy[:, None] >= b[None, :, 1] - m)
                          & (cy[:, None] <= b[None, :, 3] + m)).any(dim=1)
                w[inside] = 0.0
            ws.append(w)
        return torch.cat(ws, 0)

    def loss_by_feat(self, cls_scores: Sequence[Tensor],
                     bbox_preds: Sequence[Tensor],
                     objectnesses: Sequence[Tensor],
                     batch_gt_instances, batch_img_metas,
                     batch_gt_instances_ignore=None) -> dict:
        featmap_sizes = [c.shape[2:] for c in cls_scores]
        self.loss_obj.pending = self._ignore_weight(
            featmap_sizes, cls_scores[0].device, cls_scores[0].dtype,
            batch_gt_instances_ignore)
        try:
            return super().loss_by_feat(
                cls_scores, bbox_preds, objectnesses, batch_gt_instances,
                batch_img_metas, batch_gt_instances_ignore)
        finally:
            self.loss_obj.pending = None
