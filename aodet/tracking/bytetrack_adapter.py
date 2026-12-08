from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from ultralytics.trackers.byte_tracker import BYTETracker


class SimpleDetections:
    """Minimal NumPy detection container compatible with ultralytics BYTETracker.update()."""

    def __init__(
        self,
        xywh: np.ndarray,
        conf: np.ndarray,
        cls: np.ndarray,
    ) -> None:
        self.xywh = np.asarray(xywh, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.asarray(cls, dtype=np.float32).reshape(-1)

    @property
    def xyxy(self) -> np.ndarray:
        if len(self.xywh) == 0:
            return np.zeros((0, 4), dtype=np.float32)
        out = np.empty_like(self.xywh)
        out[:, 0] = self.xywh[:, 0] - self.xywh[:, 2] * 0.5
        out[:, 1] = self.xywh[:, 1] - self.xywh[:, 3] * 0.5
        out[:, 2] = self.xywh[:, 0] + self.xywh[:, 2] * 0.5
        out[:, 3] = self.xywh[:, 1] + self.xywh[:, 3] * 0.5
        return out

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, idx: Any) -> "SimpleDetections":
        return SimpleDetections(self.xywh[idx], self.conf[idx], self.cls[idx])


def coco_dets_to_simple(dets: Sequence[Dict[str, Any]], min_score: float = 0.05) -> SimpleDetections:
    """Convert COCO-style detections ([x, y, w, h], score, category_id) to SimpleDetections (cx, cy, w, h)."""
    xywh_list = []
    conf_list = []
    cls_list = []
    for d in dets:
        sc = float(d.get("score", 0.0))
        if sc < min_score:
            continue
        x, y, w, h = [float(v) for v in d["bbox"]]
        if w <= 0.0 or h <= 0.0:
            continue
        xywh_list.append([x + w * 0.5, y + h * 0.5, w, h])
        conf_list.append(sc)
        cls_list.append(float(d.get("category_id", 0)))
    if not xywh_list:
        return SimpleDetections(
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )
    return SimpleDetections(
        np.asarray(xywh_list, dtype=np.float32),
        np.asarray(conf_list, dtype=np.float32),
        np.asarray(cls_list, dtype=np.float32),
    )


@dataclass
class ByteTrackConfig:
    track_high_thresh: float = 0.30
    track_low_thresh: float = 0.10
    new_track_thresh: float = 0.30
    track_buffer: int = 30
    match_thresh: float = 0.80
    fuse_score: bool = True
    frame_rate: int = 12


class ByteTrackWrapper:
    """Thin wrapper around ultralytics.trackers.byte_tracker.BYTETracker."""

    def __init__(self, cfg: Optional[ByteTrackConfig] = None) -> None:
        self.cfg = cfg or ByteTrackConfig()
        args = SimpleNamespace(
            track_high_thresh=self.cfg.track_high_thresh,
            track_low_thresh=self.cfg.track_low_thresh,
            new_track_thresh=self.cfg.new_track_thresh,
            track_buffer=self.cfg.track_buffer,
            match_thresh=self.cfg.match_thresh,
            fuse_score=self.cfg.fuse_score,
        )
        self.tracker = BYTETracker(args)

    def reset(self) -> None:
        self.tracker.reset()

    def update(self, coco_dets: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Run one BYTETracker step on COCO-format detections and return active tracks."""
        sdet = coco_dets_to_simple(coco_dets, min_score=min(0.05, self.cfg.track_low_thresh))
        arr = self.tracker.update(sdet)
        tracks: List[Dict[str, Any]] = []
        if arr is None or len(arr) == 0:
            return tracks
        for row in arr:
            x1, y1, x2, y2, tid, score, cls_id, det_idx = row[:8]
            tracks.append(
                {
                    "track_id": int(round(float(tid))),
                    "bbox_xyxy": [float(x1), float(y1), float(x2), float(y2)],
                    "bbox_xywh": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    "score": float(score),
                    "category_id": int(round(float(cls_id))),
                    "det_idx": int(round(float(det_idx))),
                }
            )
        tracks.sort(key=lambda t: -t["score"])
        return tracks


def compute_tracking_metrics(
    per_frame_records: Sequence[Dict[str, Any]],
    fps: float = 12.0,
    stable_lock_min_frames: int = 3,
) -> Dict[str, Any]:
    """Compute the 4 stability metrics for single-target continuous underwater sequences.

    Each element of `per_frame_records` should provide:
      - `track_id`: int or None (active target track ID on this frame; None if lost)
      - `is_predicted`: bool (optional, default False; True if coasting without real detection)
    """
    n_total = len(per_frame_records)
    if n_total == 0:
        return {
            "total_frames": 0,
            "tracked_frames": 0,
            "measured_tracked_frames": 0,
            "predicted_frames": 0,
            "tracked_ratio": 0.0,
            "unique_id_count": 0,
            "dominant_id": None,
            "dominant_id_frames": 0,
            "id_stability_ratio": 0.0,
            "drop_count": 0,
            "drop_frames": 0,
            "drop_duration_s": 0.0,
            "measured_only_drop_count": 0,
            "measured_only_drop_frames": 0,
            "measured_only_drop_duration_s": 0.0,
            "idsw": 0,
            "first_lock_frame": None,
            "first_lock_delay_s": None,
            "stable_lock_frame": None,
            "stable_lock_delay_s": None,
            "source_switches": 0,
        }

    id_counts: Dict[int, int] = {}
    tracked_frames = 0
    measured_tracked_frames = 0
    predicted_frames = 0

    first_lock_frame: Optional[int] = None
    stable_lock_frame: Optional[int] = None
    consec_same_id = 0
    prev_consec_id: Optional[int] = None

    last_valid_id: Optional[int] = None
    idsw = 0

    # Drop metrics (after first lock; also track before-lock misses separately)
    drop_count = 0
    drop_frames = 0
    in_drop = False

    # Measured-only drop metrics (treating predicted frames as lost, for full transparency)
    m_first_locked = False
    m_drop_count = 0
    m_drop_frames = 0
    m_in_drop = False

    prev_source: Optional[str] = None
    source_switches = 0

    for idx, rec in enumerate(per_frame_records):
        tid = rec.get("track_id", None)
        is_pred = bool(rec.get("is_predicted", False))
        src = rec.get("active_source", None)

        if src is not None:
            if prev_source is not None and src != prev_source:
                source_switches += 1
            prev_source = src

        if tid is not None:
            tid = int(tid)
            tracked_frames += 1
            if is_pred:
                predicted_frames += 1
            else:
                measured_tracked_frames += 1
            id_counts[tid] = id_counts.get(tid, 0) + 1

            if first_lock_frame is None:
                first_lock_frame = idx

            if prev_consec_id == tid:
                consec_same_id += 1
            else:
                prev_consec_id = tid
                consec_same_id = 1
            if stable_lock_frame is None and consec_same_id >= stable_lock_min_frames:
                stable_lock_frame = idx - stable_lock_min_frames + 1

            if last_valid_id is not None and tid != last_valid_id:
                idsw += 1
            last_valid_id = tid
            in_drop = False
        else:
            prev_consec_id = None
            consec_same_id = 0
            if first_lock_frame is not None:
                drop_frames += 1
                if not in_drop:
                    drop_count += 1
                    in_drop = True

        # Measured-only accounting
        has_measured = (tid is not None) and (not is_pred)
        if has_measured:
            m_first_locked = True
            m_in_drop = False
        else:
            if m_first_locked:
                m_drop_frames += 1
                if not m_in_drop:
                    m_drop_count += 1
                    m_in_drop = True

    unique_id_count = len(id_counts)
    if id_counts:
        dominant_id = max(id_counts.items(), key=lambda kv: kv[1])[0]
        dominant_id_frames = id_counts[dominant_id]
        id_stability_ratio = dominant_id_frames / float(n_total)
    else:
        dominant_id = None
        dominant_id_frames = 0
        id_stability_ratio = 0.0

    # Add pre-lock missing frames into total drop duration? Keep standard definition:
    # drop_count = number of lost segments after first lock; also expose total_untracked_frames for audit.
    total_untracked_frames = n_total - tracked_frames

    return {
        "total_frames": n_total,
        "tracked_frames": tracked_frames,
        "measured_tracked_frames": measured_tracked_frames,
        "predicted_frames": predicted_frames,
        "tracked_ratio": tracked_frames / float(n_total),
        "unique_id_count": unique_id_count,
        "dominant_id": dominant_id,
        "dominant_id_frames": dominant_id_frames,
        "id_stability_ratio": id_stability_ratio,
        "drop_count": drop_count,
        "drop_frames": drop_frames,
        "drop_duration_s": round(drop_frames / float(fps), 3),
        "total_untracked_frames": total_untracked_frames,
        "total_untracked_s": round(total_untracked_frames / float(fps), 3),
        "measured_only_drop_count": m_drop_count,
        "measured_only_drop_frames": m_drop_frames,
        "measured_only_drop_duration_s": round(m_drop_frames / float(fps), 3),
        "idsw": idsw,
        "first_lock_frame": first_lock_frame,
        "first_lock_delay_s": None if first_lock_frame is None else round(first_lock_frame / float(fps), 3),
        "stable_lock_frame": stable_lock_frame,
        "stable_lock_delay_s": None if stable_lock_frame is None else round(stable_lock_frame / float(fps), 3),
        "source_switches": source_switches,
    }
