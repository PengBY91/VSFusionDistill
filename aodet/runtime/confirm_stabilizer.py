"""Output-side >=3-frame confirmation & causal box center stabilizer.

Filters single/two-frame transient false positives and reduces frame-to-frame
center jitter (target <=5% of box width) using strictly causal history only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


def _iou_xywh(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, aw, ah = [float(v) for v in a]
    bx1, by1, bw, bh = [float(v) for v in b]
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = max(1e-6, aw * ah + bw * bh - inter)
    return inter / union


def _center_dist_norm(a: Sequence[float], b: Sequence[float]) -> float:
    acx, acy = float(a[0]) + 0.5 * float(a[2]), float(a[1]) + 0.5 * float(a[3])
    bcx, bcy = float(b[0]) + 0.5 * float(b[2]), float(b[1]) + 0.5 * float(b[3])
    diag = max(1.0, math.hypot(0.5 * (float(a[2]) + float(b[2])), 0.5 * (float(a[3]) + float(b[3]))))
    return math.hypot(acx - bcx, acy - bcy) / diag


@dataclass
class _TrackState:
    track_id: int
    bbox_xywh: List[float]
    score: float
    category_id: int
    hits: int = 1
    misses: int = 0
    confirmed: bool = False


class OutputConfirmStabilizer:
    """Strictly causal >=N-frame confirmation filter + EMA box smoother.

    Args:
        min_confirm_frames: consecutive frames required before emitting a box (>=3).
        score_thr: detection score gate.
        iou_match_thr: IoU threshold for associating consecutive detections.
        center_dist_thr: fallback normalized center distance gate for small sonar boxes.
        max_miss_frames: frames a confirmed track stays alive before deletion (never emits
            fabricated boxes during miss frames; only prevents resetting confirmation count
            on a 1-frame flicker).
        ema_alpha: causal EMA weight on newly observed box coordinates (0 < alpha <= 1).
    """

    def __init__(
        self,
        min_confirm_frames: int = 3,
        score_thr: float = 0.30,
        iou_match_thr: float = 0.25,
        center_dist_thr: float = 1.2,
        max_miss_frames: int = 2,
        ema_alpha: float = 0.45,
    ) -> None:
        if min_confirm_frames < 1:
            raise ValueError("min_confirm_frames must be >= 1")
        self.min_confirm_frames = int(min_confirm_frames)
        self.score_thr = float(score_thr)
        self.iou_match_thr = float(iou_match_thr)
        self.center_dist_thr = float(center_dist_thr)
        self.max_miss_frames = int(max_miss_frames)
        self.ema_alpha = float(ema_alpha)
        self.reset()

    def reset(self) -> None:
        self._next_id = 1
        self._tracks: List[_TrackState] = []

    def update(self, dets: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        valid = [d for d in dets if float(d.get("score", 0.0)) >= self.score_thr]
        valid.sort(key=lambda d: -float(d["score"]))

        used_det = set()
        emitted: List[Dict[str, Any]] = []
        kept: List[_TrackState] = []

        for tr in self._tracks:
            best_i = None
            best_key = -1.0
            for i, d in enumerate(valid):
                if i in used_det:
                    continue
                iou = _iou_xywh(tr.bbox_xywh, d["bbox"])
                cdist = _center_dist_norm(tr.bbox_xywh, d["bbox"])
                if iou >= self.iou_match_thr or cdist <= self.center_dist_thr:
                    key = iou - 0.1 * cdist
                    if key > best_key:
                        best_key = key
                        best_i = i
            if best_i is not None:
                used_det.add(best_i)
                d = valid[best_i]
                nb = [float(v) for v in d["bbox"]]
                a = self.ema_alpha
                tr.bbox_xywh = [
                    (1.0 - a) * tr.bbox_xywh[k] + a * nb[k] for k in range(4)
                ]
                tr.score = float(d["score"])
                tr.category_id = int(d["category_id"])
                tr.hits += 1
                tr.misses = 0
                if tr.hits >= self.min_confirm_frames:
                    tr.confirmed = True
                kept.append(tr)
                if tr.confirmed:
                    emitted.append(
                        {
                            "track_id": tr.track_id,
                            "bbox": list(tr.bbox_xywh),
                            "score": tr.score,
                            "category_id": tr.category_id,
                            "hits": tr.hits,
                        }
                    )
            else:
                tr.misses += 1
                if tr.confirmed and tr.misses <= self.max_miss_frames:
                    kept.append(tr)

        for i, d in enumerate(valid):
            if i in used_det:
                continue
            tr = _TrackState(
                track_id=self._next_id,
                bbox_xywh=[float(v) for v in d["bbox"]],
                score=float(d["score"]),
                category_id=int(d["category_id"]),
                hits=1,
                misses=0,
                confirmed=(self.min_confirm_frames <= 1),
            )
            self._next_id += 1
            kept.append(tr)
            if tr.confirmed:
                emitted.append(
                    {
                        "track_id": tr.track_id,
                        "bbox": list(tr.bbox_xywh),
                        "score": tr.score,
                        "category_id": tr.category_id,
                        "hits": tr.hits,
                    }
                )

        self._tracks = kept
        return emitted


def measure_center_jitter_pct(per_frame_boxes: Sequence[Optional[Sequence[float]]]) -> Dict[str, Any]:
    """Measure consecutive-frame box center jitter as % of mean box width."""
    jitters: List[float] = []
    prev: Optional[Sequence[float]] = None
    for b in per_frame_boxes:
        if b is not None and prev is not None:
            cx0, cy0 = float(prev[0]) + 0.5 * float(prev[2]), float(prev[1]) + 0.5 * float(prev[3])
            cx1, cy1 = float(b[0]) + 0.5 * float(b[2]), float(b[1]) + 0.5 * float(b[3])
            w_mean = max(1.0, 0.5 * (float(prev[2]) + float(b[2])))
            jitters.append(100.0 * math.hypot(cx1 - cx0, cy1 - cy0) / w_mean)
        prev = b
    if not jitters:
        return {"n_pairs": 0, "median_pct": 0.0, "mean_pct": 0.0, "p95_pct": 0.0}
    arr = np.asarray(jitters, dtype=np.float64)
    return {
        "n_pairs": int(len(arr)),
        "median_pct": round(float(np.median(arr)), 3),
        "mean_pct": round(float(np.mean(arr)), 3),
        "p95_pct": round(float(np.percentile(arr, 95)), 3),
    }
