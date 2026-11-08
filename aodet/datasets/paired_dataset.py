"""PairedSonarCameraDataset: mmengine BaseDataset over the paired format.

Reading follows aodet.datasets.paired_format (setup doc §4.4(1)): every
source dataset was converted once into camera.json / sonar.json / pairs.csv
/ frame_meta.csv; this dataset only reads that layout.

Pipeline contract (transforms receive a plain dict):

    img_camera (HWC BGR), img_sonar (HWC BGR), boxes_camera, boxes_sonar,
    labels_camera, labels_sonar, sample_id, meta (frame_meta row)

The recommended order (setup doc §4.4(3) — geometric augmentation first,
then the teacher/student fork, then degradation):

    LoadPairedImages → AOPairedResize(+sync flip, usually off) →
    AOSampleDegLevel (train only) → AOStudentCameraView (fork + degrade) →
    AOPackPairedInputs

Evaluation loaders skip AOSampleDegLevel and pass a fixed ``deg_level``
override (the offline test sets of §4.4(3) are the recommended path; the
override exists for quick scans).
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from mmdet.registry import DATASETS
from mmdet.structures import DetDataSample
from mmengine.dataset import BaseDataset
from mmengine.structures import InstanceData

from .paired_format import read_paired

__all__ = ["PairedSonarCameraDataset"]


@DATASETS.register_module()
class PairedSonarCameraDataset(BaseDataset):
    """Two images, two annotation sets, one sample_id per item.

    Args:
        data_root: paired-format root (contains camera.json etc. and
            images/).
        split: value matched against frame_meta.csv's ``split`` column
            (e.g. 'train', 'val', 'test').
        camera_off: drop the camera stream at load time (B0 mode reads the
            sonar half only).
        deg_level: fixed degradation level for this loader (default: taken
            from frame_meta ``deg_level`` column or 'd0'); the
            AOSampleDegLevel transform overrides it per-sample for training.
        sonar_zero_centred: whether the sonar image bearing axis is 0°-
            centred (sync flips are only legal when True, §4.4(2)).
        sonar_gt_sources: which sonar annotation ``source`` values to
            train on ("blob" = measured echo, "projected" = calibrated
            geometry).  Default keeps both; restrict to ("blob",) when
            the projected boxes' calibration error is not yet
            acceptable -- frames left without sonar boxes become
            negative samples, so this trades label noise for occasional
            false negatives.
        sonar_ignore_sources: annotation ``source`` values (not in
            ``sonar_gt_sources``) whose boxes become *ignore regions* for
            the sonar heads (``boxes_sonar_ignore``; packed into
            ``ignored_instances``).  Default () keeps the old behaviour
            (such frames are plain negatives).  Consumed by
            ``AOYOLOXHead``; mmdet's YOLOXHead ignores them for the
            objectness loss.
        with_xp_pairs: also emit the pi correspondences of every paired
            (camera, sonar) annotation, regardless of source, as aligned
            ``xp_camera_boxes`` / ``xp_sonar_boxes`` (xywh) -- the
            per-frame bearing windows of the pi-window cross-modal
            objectness KD (``pi_window_mil_loss``).
        recordings / exclude_recordings: optional whitelist / blacklist
            of frame_meta ``recording`` values, applied after the split
            filter.  Used by the recording-level leave-one-out protocol
            (tools/run_loocv.sh; review 2026-10-31 §4.3) with
            ``split=None``.
    """

    def __init__(self,
                 data_root: str,
                 split: str = "train",
                 camera_off: bool = False,
                 deg_level: Optional[str] = None,
                 sonar_zero_centred: bool = True,
                 sonar_gt_sources: Sequence[str] = ("blob", "projected"),
                 sonar_ignore_sources: Sequence[str] = (),
                 with_xp_pairs: bool = False,
                 recordings: Optional[Sequence[str]] = None,
                 exclude_recordings: Optional[Sequence[str]] = None,
                 pipeline: Optional[list] = None,
                 **kwargs):
        self.split = split
        self.camera_off = camera_off
        self.fixed_deg_level = deg_level
        self.sonar_zero_centred = sonar_zero_centred
        self.sonar_gt_sources = tuple(sonar_gt_sources)
        self.sonar_ignore_sources = tuple(
            src for src in sonar_ignore_sources
            if src not in self.sonar_gt_sources)
        self.with_xp_pairs = bool(with_xp_pairs)
        self.recordings = (None if recordings is None
                           else {str(r) for r in recordings})
        self.exclude_recordings = {str(r) for r in exclude_recordings or ()}
        # BaseDataset will call load_data_list; data_root must be set first
        kwargs.setdefault("data_prefix", dict(img=data_root))
        super().__init__(pipeline=pipeline or [], **kwargs)

    def load_data_list(self) -> List[dict]:
        root = self.data_prefix.get("img")
        if not root:
            raise ValueError("data_prefix.img (paired root) is required")
        paired = read_paired(root, validate=True)
        by_cat_cam = {c["id"]: i for i, c in enumerate(
            paired.camera.get("categories", []))}
        by_cat_son = {c["id"]: i for i, c in enumerate(
            paired.sonar.get("categories", []))}

        data_list: List[dict] = []
        for sample in paired.samples():
            if self.split and sample["split"] != self.split:
                continue
            rec = str(sample["meta"].get("recording", ""))
            if self.recordings is not None and rec not in self.recordings:
                continue
            if rec in self.exclude_recordings:
                continue
            level = self.fixed_deg_level or str(
                sample["meta"].get("deg_level", "d0"))
            # annotations without a source tag (hand labels) always pass
            son_anns = [a for a in sample["sonar_annotations"]
                        if a.get("source", "blob") in self.sonar_gt_sources]
            extra = {}
            if self.sonar_ignore_sources:
                extra["boxes_sonar_ignore"] = [
                    a["bbox"] for a in sample["sonar_annotations"]
                    if a.get("source", "blob") in self.sonar_ignore_sources]
            if self.with_xp_pairs:
                cam_by_id = {int(a["id"]): a
                             for a in sample["camera_annotations"]}
                son_by_id = {int(a["id"]): a
                             for a in sample["sonar_annotations"]}
                xc, xs = [], []
                for p in sample.get("pairs", []):
                    ca = cam_by_id.get(int(p["camera_ann_id"]))
                    sa = son_by_id.get(int(p["sonar_ann_id"]))
                    if ca is None or sa is None:
                        continue
                    xc.append(list(ca["bbox"]))
                    xs.append(list(sa["bbox"]))
                extra["xp_camera_boxes"] = xc
                extra["xp_sonar_boxes"] = xs
            data_list.append(dict(
                sample_id=sample["sample_id"],
                fp_camera=os.path.join(root, sample["camera_file"])
                if sample["camera_file"] else None,
                fp_sonar=os.path.join(root, sample["sonar_file"])
                if sample["sonar_file"] else None,
                coco_camera_image_id=sample["camera_image_id"],
                coco_sonar_image_id=sample["sonar_image_id"],
                boxes_camera=[a["bbox"] for a in sample["camera_annotations"]],
                labels_camera=[by_cat_cam[a["category_id"]] for a in
                               sample["camera_annotations"]],
                boxes_sonar=[a["bbox"] for a in son_anns],
                labels_sonar=[by_cat_son[a["category_id"]] for a in
                              son_anns],
                deg_level=level,
                deg_seed=int(sample["meta"].get("deg_seed", 0)),
                # AOPairedSyncFlip reads this per sample; it used to live
                # only on the dataset object, so flips could never fire
                sonar_zero_centred=self.sonar_zero_centred,
                meta=dict(sample["meta"]),
                **extra,
            ))
        return data_list

    # category metainfo for the sonar side (the camera side keeps its own
    # id space; heads state num_classes explicitly in configs)
    def _get_metainfo(self) -> Dict[str, Any]:
        root = (self.data_prefix or {}).get("img")
        meta: Dict[str, Any] = {}
        if root and os.path.exists(os.path.join(root, "sonar.json")):
            paired = read_paired(root, validate=False)
            cats = paired.sonar.get("categories", [])
            meta["classes"] = tuple(c["name"] for c in cats)
        return meta
