from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .bytetrack_adapter import ByteTrackConfig, ByteTrackWrapper


def compute_camera_health(cam_bgr: Optional[np.ndarray]) -> float:
    """Estimate reference-free optical frame health in [0, 1] from contrast and sharpness.

    Higher values indicate clearer frames; low values indicate turbid haze/blur.
    """
    if cam_bgr is None or cam_bgr.size == 0:
        return 0.0
    small = cv2.resize(cam_bgr, (320, 180), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    std_val = float(np.std(gray))
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    c_score = float(np.clip((std_val - 12.0) / 38.0, 0.0, 1.0))
    s_score = float(np.clip((math.log1p(max(0.0, lap_var)) - 1.5) / 3.5, 0.0, 1.0))
    return float(np.clip(0.5 * c_score + 0.5 * s_score, 0.0, 1.0))


def _bbox_center_wh(xyxy: Sequence[float]) -> Tuple[float, float, float, float]:
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    return (0.5 * (x1 + x2), 0.5 * (y1 + y2), max(1.0, x2 - x1), max(1.0, y2 - y1))


def _shift_xyxy(xyxy: Sequence[float], dx: float, dy: float, bounds: Optional[Tuple[int, int]] = None) -> List[float]:
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    x1 += dx
    x2 += dx
    y1 += dy
    y2 += dy
    if bounds is not None:
        bw, bh = bounds
        w = x2 - x1
        h = y2 - y1
        x1 = float(np.clip(x1, 0.0, max(0.0, bw - w)))
        y1 = float(np.clip(y1, 0.0, max(0.0, bh - h)))
        x2 = x1 + w
        y2 = y1 + h
    return [x1, y1, x2, y2]


def _pick_best_track(tracks: Sequence[Dict[str, Any]], preferred_tid: Optional[int] = None) -> Optional[Dict[str, Any]]:
    if not tracks:
        return None
    if preferred_tid is not None:
        for t in tracks:
            if int(t["track_id"]) == int(preferred_tid):
                return t
    return max(tracks, key=lambda t: float(t["score"]))


@dataclass
class TemporalFusionConfig:
    bt_cfg: ByteTrackConfig = None  # type: ignore[assignment]
    # Hysteresis: require N consecutive frames before upgrading/switching to a recovering source
    switch_confirm_frames: int = 4
    # Short-term coasting prediction limit when BOTH modalities drop (frames; 6 @ 12fps = 0.50s)
    max_predict_frames: int = 6
    # Maximum lost frames allowed for spatial re-association to keep same global_id after true drop
    reassoc_max_gap_frames: int = 24
    # Spatial gate (pixels in sonar space) for re-associating after a true drop
    sonar_reassoc_dist_px: float = 120.0
    cam_reassoc_dist_px: float = 360.0
    # Health EMA smoothing and weighting bounds
    health_ema_alpha: float = 0.30
    cam_health_good_thresh: float = 0.48
    vel_ema_alpha: float = 0.40
    vel_decay: float = 0.85
    cls_ema_alpha: float = 0.35

    def __post_init__(self) -> None:
        if self.bt_cfg is None:
            self.bt_cfg = ByteTrackConfig()


class FrameLevelFusionBaseline:
    """Naive frame-level decision fusion baseline (no temporal health weighting, no hysteresis,
    no cross-modal unified ID, no coasting prediction).

    Runs independent BYTETrackers on camera and sonar; each frame picks whichever active
    modality is available (sonar preferred when camera absent, dual prefers camera if both).
    Exposed track_id encodes modality namespace (1000+cam_id vs 2000+son_id) so source
    flips cleanly reflect frame-level ID discontinuity.
    """

    def __init__(self, bt_cfg: Optional[ByteTrackConfig] = None) -> None:
        cfg = bt_cfg or ByteTrackConfig()
        self.cam_bt = ByteTrackWrapper(cfg)
        self.son_bt = ByteTrackWrapper(cfg)

    def reset(self) -> None:
        self.cam_bt.reset()
        self.son_bt.reset()

    def update(
        self,
        cam_dets: Sequence[Dict[str, Any]],
        son_dets: Sequence[Dict[str, Any]],
    ) -> Dict[str, Any]:
        cam_tracks = self.cam_bt.update(cam_dets)
        son_tracks = self.son_bt.update(son_dets)
        ct = _pick_best_track(cam_tracks)
        st = _pick_best_track(son_tracks)

        if ct is not None and st is not None:
            return {
                "track_id": 1000 + int(ct["track_id"]),
                "active_source": "DUAL_FRAME",
                "state": "DUAL_FRAME",
                "is_predicted": False,
                "category_id": int(ct["category_id"]),
                "score": max(float(ct["score"]), float(st["score"])),
                "cam_track": ct,
                "son_track": st,
                "pred_cam_xyxy": None,
                "pred_son_xyxy": None,
            }
        if st is not None:
            return {
                "track_id": 2000 + int(st["track_id"]),
                "active_source": "SONAR_FRAME",
                "state": "SONAR_FRAME",
                "is_predicted": False,
                "category_id": int(st["category_id"]),
                "score": float(st["score"]),
                "cam_track": None,
                "son_track": st,
                "pred_cam_xyxy": None,
                "pred_son_xyxy": None,
            }
        if ct is not None:
            return {
                "track_id": 1000 + int(ct["track_id"]),
                "active_source": "CAM_FRAME",
                "state": "CAM_FRAME",
                "is_predicted": False,
                "category_id": int(ct["category_id"]),
                "score": float(ct["score"]),
                "cam_track": ct,
                "son_track": None,
                "pred_cam_xyxy": None,
                "pred_son_xyxy": None,
            }
        return {
            "track_id": None,
            "active_source": "LOST",
            "state": "LOST",
            "is_predicted": False,
            "category_id": None,
            "score": 0.0,
            "cam_track": None,
            "son_track": None,
            "pred_cam_xyxy": None,
            "pred_son_xyxy": None,
        }


class TemporalFusionTracker:
    """Temporal-level optical + sonar fusion tracker built on top of dual BYTETracker instances.

    Implements three mechanisms:
      1. Reference-free optical camera health weighting (w_cam, w_son = 1 - w_cam).
      2. Track-level hysteresis switching (requires consecutive N frames to upgrade/switch
         to a recovering source; immediate zero-frame fallback when active source drops).
      3. Short-term coasting prediction when both modalities briefly drop (up to max_predict_frames),
         explicitly flagged with `is_predicted=True` and never masquerading as measured boxes.
    """

    def __init__(self, cfg: Optional[TemporalFusionConfig] = None) -> None:
        self.cfg = cfg or TemporalFusionConfig()
        self.cam_bt = ByteTrackWrapper(self.cfg.bt_cfg)
        self.son_bt = ByteTrackWrapper(self.cfg.bt_cfg)
        self.reset()

    def reset(self) -> None:
        self.cam_bt.reset()
        self.son_bt.reset()
        self._next_global_id = 1
        self._global_id: Optional[int] = None
        self._active_source: str = "INIT"  # INIT, DUAL, SONAR, CAMERA, PREDICT, LOST
        self._bound_cam_tid: Optional[int] = None
        self._bound_son_tid: Optional[int] = None

        self._health_ema: Optional[float] = None
        self._cam_conf_ema: float = 0.0
        self._son_conf_ema: float = 0.0

        # Hysteresis counters for smooth source transitions
        self._cam_present_streak: int = 0
        self._cam_absent_streak: int = 0
        self._son_present_streak: int = 0
        self._son_absent_streak: int = 0

        # Motion state for short-term coasting prediction
        self._miss_streak: int = 0
        self._lost_gap_frames: int = 0
        self._last_cam_xyxy: Optional[List[float]] = None
        self._last_son_xyxy: Optional[List[float]] = None
        self._pred_cam_xyxy: Optional[List[float]] = None
        self._pred_son_xyxy: Optional[List[float]] = None
        self._vel_cam: Tuple[float, float] = (0.0, 0.0)
        self._vel_son: Tuple[float, float] = (0.0, 0.0)
        self._last_measured_source: Optional[str] = None

        # Smoothed category confidence accumulator
        self._cls_ema: Dict[int, float] = {}
        self._last_category: Optional[int] = None

    def _update_motion(
        self,
        cam_xyxy: Optional[List[float]],
        son_xyxy: Optional[List[float]],
    ) -> None:
        a = self.cfg.vel_ema_alpha
        if cam_xyxy is not None:
            if self._last_cam_xyxy is not None and self._miss_streak == 0:
                cx1, cy1, _, _ = _bbox_center_wh(self._last_cam_xyxy)
                cx2, cy2, _, _ = _bbox_center_wh(cam_xyxy)
                self._vel_cam = (
                    (1.0 - a) * self._vel_cam[0] + a * (cx2 - cx1),
                    (1.0 - a) * self._vel_cam[1] + a * (cy2 - cy1),
                )
            self._last_cam_xyxy = list(cam_xyxy)
        if son_xyxy is not None:
            if self._last_son_xyxy is not None and self._miss_streak == 0:
                sx1, sy1, _, _ = _bbox_center_wh(self._last_son_xyxy)
                sx2, sy2, _, _ = _bbox_center_wh(son_xyxy)
                self._vel_son = (
                    (1.0 - a) * self._vel_son[0] + a * (sx2 - sx1),
                    (1.0 - a) * self._vel_son[1] + a * (sy2 - sy1),
                )
            self._last_son_xyxy = list(son_xyxy)

    def _can_reassociate(
        self,
        ct: Optional[Dict[str, Any]],
        st: Optional[Dict[str, Any]],
    ) -> bool:
        if self._global_id is None:
            return False
        if self._lost_gap_frames > self.cfg.reassoc_max_gap_frames:
            return False
        # Underlying BYTETracker preserved track_id -> strong re-association
        if st is not None and self._bound_son_tid is not None and int(st["track_id"]) == int(self._bound_son_tid):
            return True
        if ct is not None and self._bound_cam_tid is not None and int(ct["track_id"]) == int(self._bound_cam_tid):
            return True
        # Otherwise check spatial proximity to last known sonar/camera position
        if st is not None and self._last_son_xyxy is not None:
            sx0, sy0, _, _ = _bbox_center_wh(self._last_son_xyxy)
            sx1, sy1, _, _ = _bbox_center_wh(st["bbox_xyxy"])
            if math.hypot(sx1 - sx0, sy1 - sy0) <= self.cfg.sonar_reassoc_dist_px:
                return True
        if ct is not None and self._last_cam_xyxy is not None:
            cx0, cy0, _, _ = _bbox_center_wh(self._last_cam_xyxy)
            cx1, cy1, _, _ = _bbox_center_wh(ct["bbox_xyxy"])
            if math.hypot(cx1 - cx0, cy1 - cy0) <= self.cfg.cam_reassoc_dist_px:
                return True
        return False

    def _update_category(
        self,
        ct: Optional[Dict[str, Any]],
        st: Optional[Dict[str, Any]],
        w_cam: float,
        w_son: float,
    ) -> Optional[int]:
        alpha = self.cfg.cls_ema_alpha
        for k in list(self._cls_ema.keys()):
            self._cls_ema[k] *= (1.0 - alpha)
        if ct is not None:
            c_cat = int(ct["category_id"])
            self._cls_ema[c_cat] = self._cls_ema.get(c_cat, 0.0) + alpha * w_cam * float(ct["score"])
        if st is not None:
            s_cat = int(st["category_id"])
            self._cls_ema[s_cat] = self._cls_ema.get(s_cat, 0.0) + alpha * w_son * float(st["score"])
        if self._cls_ema:
            self._last_category = max(self._cls_ema.items(), key=lambda kv: kv[1])[0]
        return self._last_category

    def update(
        self,
        cam_dets: Sequence[Dict[str, Any]],
        son_dets: Sequence[Dict[str, Any]],
        cam_bgr: Optional[np.ndarray] = None,
        cam_health_override: Optional[float] = None,
        cam_bounds: Tuple[int, int] = (1920, 1080),
        son_bounds: Tuple[int, int] = (128, 780),
    ) -> Dict[str, Any]:
        # 1. Run mature BYTETracker on each modality
        cam_tracks = self.cam_bt.update(cam_dets)
        son_tracks = self.son_bt.update(son_dets)
        ct = _pick_best_track(cam_tracks, self._bound_cam_tid)
        st = _pick_best_track(son_tracks, self._bound_son_tid)

        # 2. Compute optical camera health & dynamic modality weights
        raw_health = (
            float(np.clip(cam_health_override, 0.0, 1.0))
            if cam_health_override is not None
            else compute_camera_health(cam_bgr)
        )
        if self._health_ema is None:
            self._health_ema = raw_health
        else:
            a = self.cfg.health_ema_alpha
            self._health_ema = (1.0 - a) * self._health_ema + a * raw_health

        c_conf = float(ct["score"]) if ct is not None else 0.0
        s_conf = float(st["score"]) if st is not None else 0.0
        self._cam_conf_ema = 0.7 * self._cam_conf_ema + 0.3 * c_conf
        self._son_conf_ema = 0.7 * self._son_conf_ema + 0.3 * s_conf

        # Health-weighted camera trust in [0.05, 0.95]
        cam_quality = 0.65 * self._health_ema + 0.35 * min(1.0, self._cam_conf_ema / 0.8)
        w_cam = float(np.clip(cam_quality, 0.05, 0.95))
        w_son = 1.0 - w_cam

        # Update presence/absence streaks for hysteresis switching
        if ct is not None:
            self._cam_present_streak += 1
            self._cam_absent_streak = 0
        else:
            self._cam_present_streak = 0
            self._cam_absent_streak += 1

        if st is not None:
            self._son_present_streak += 1
            self._son_absent_streak = 0
        else:
            self._son_present_streak = 0
            self._son_absent_streak += 1

        has_cam = ct is not None
        has_son = st is not None
        N = self.cfg.switch_confirm_frames

        # 3. Case A: At least one real measured track is present
        if has_cam or has_son:
            if self._global_id is None:
                self._global_id = self._next_global_id
                self._next_global_id += 1
            elif self._active_source == "LOST":
                if not self._can_reassociate(ct, st):
                    self._global_id = self._next_global_id
                    self._next_global_id += 1
                    self._cls_ema.clear()

            if ct is not None:
                self._bound_cam_tid = int(ct["track_id"])
            if st is not None:
                self._bound_son_tid = int(st["track_id"])

            # Track-level hysteresis source decision:
            # - Immediate fallback when currently active single source drops
            # - Require N consecutive frames to upgrade/switch when recovering
            prev_src = self._active_source
            if prev_src in ("INIT", "LOST", "PREDICT"):
                if has_cam and has_son:
                    new_src = "DUAL"
                elif has_son:
                    new_src = "SONAR"
                else:
                    new_src = "CAMERA"
            elif prev_src == "SONAR":
                if not has_son and has_cam:
                    # Immediate zero-drop handover to camera
                    new_src = "CAMERA"
                elif has_cam and has_son and self._cam_present_streak >= N and self._health_ema >= self.cfg.cam_health_good_thresh:
                    new_src = "DUAL"
                else:
                    new_src = "SONAR"
            elif prev_src == "CAMERA":
                if not has_cam and has_son:
                    # Immediate zero-drop handover to sonar
                    new_src = "SONAR"
                elif has_cam and has_son and self._son_present_streak >= N:
                    new_src = "DUAL"
                else:
                    new_src = "CAMERA"
            else:  # prev_src == "DUAL"
                if has_cam and has_son:
                    new_src = "DUAL"
                elif has_son and not has_cam:
                    # Stay in SONAR if camera has dropped for >= N frames or camera health is low
                    if self._cam_absent_streak >= N or self._health_ema < self.cfg.cam_health_good_thresh:
                        new_src = "SONAR"
                    else:
                        new_src = "DUAL"
                else:  # has_cam and not has_son
                    if self._son_absent_streak >= N:
                        new_src = "CAMERA"
                    else:
                        new_src = "DUAL"

            self._active_source = new_src
            self._last_measured_source = new_src
            self._update_motion(
                ct["bbox_xyxy"] if ct is not None else None,
                st["bbox_xyxy"] if st is not None else None,
            )
            self._miss_streak = 0
            self._lost_gap_frames = 0
            self._pred_cam_xyxy = None
            self._pred_son_xyxy = None

            cat_id = self._update_category(ct, st, w_cam, w_son)
            fused_score = (
                w_cam * c_conf + w_son * s_conf
                if (has_cam and has_son)
                else (c_conf if has_cam else s_conf)
            )

            return {
                "track_id": self._global_id,
                "active_source": self._active_source,
                "state": (
                    "DUAL_CONFIRM"
                    if (has_cam and has_son)
                    else ("SONAR_HANDOVER" if has_son else "CAM_HANDOVER")
                ),
                "is_predicted": False,
                "category_id": cat_id,
                "score": float(fused_score),
                "cam_health": float(self._health_ema),
                "w_cam": w_cam,
                "w_son": w_son,
                "cam_track": ct,
                "son_track": st,
                "pred_cam_xyxy": None,
                "pred_son_xyxy": None,
                "predict_step": 0,
            }

        # 4. Case B: Both modalities missed on this frame -> short-term explicit prediction coasting
        if self._global_id is not None and self._active_source != "LOST":
            self._miss_streak += 1
            if self._miss_streak <= self.cfg.max_predict_frames:
                decay = self.cfg.vel_decay ** self._miss_streak
                base_son = self._pred_son_xyxy if self._pred_son_xyxy is not None else self._last_son_xyxy
                base_cam = self._pred_cam_xyxy if self._pred_cam_xyxy is not None else self._last_cam_xyxy

                if base_son is not None:
                    self._pred_son_xyxy = _shift_xyxy(
                        base_son,
                        self._vel_son[0] * decay,
                        self._vel_son[1] * decay,
                        bounds=son_bounds,
                    )
                if base_cam is not None and self._health_ema >= self.cfg.cam_health_good_thresh:
                    self._pred_cam_xyxy = _shift_xyxy(
                        base_cam,
                        self._vel_cam[0] * decay,
                        self._vel_cam[1] * decay,
                        bounds=cam_bounds,
                    )
                elif base_son is None and base_cam is not None:
                    self._pred_cam_xyxy = _shift_xyxy(
                        base_cam,
                        self._vel_cam[0] * decay,
                        self._vel_cam[1] * decay,
                        bounds=cam_bounds,
                    )
                else:
                    self._pred_cam_xyxy = None

                self._active_source = "PREDICT"
                return {
                    "track_id": self._global_id,
                    "active_source": "PREDICT",
                    "state": "PREDICT_COAST",
                    "is_predicted": True,
                    "category_id": self._last_category,
                    "score": 0.0,
                    "cam_health": float(self._health_ema),
                    "w_cam": w_cam,
                    "w_son": w_son,
                    "cam_track": None,
                    "son_track": None,
                    "pred_cam_xyxy": self._pred_cam_xyxy,
                    "pred_son_xyxy": self._pred_son_xyxy,
                    "predict_step": self._miss_streak,
                }

        # 5. Case C: True lost / not yet initialized (honestly break track, never fabricate)
        if self._global_id is not None:
            self._active_source = "LOST"
            self._lost_gap_frames += 1
        self._pred_cam_xyxy = None
        self._pred_son_xyxy = None
        return {
            "track_id": None,
            "active_source": "LOST",
            "state": "LOST",
            "is_predicted": False,
            "category_id": None,
            "score": 0.0,
            "cam_health": float(self._health_ema),
            "w_cam": w_cam,
            "w_son": w_son,
            "cam_track": None,
            "son_track": None,
            "pred_cam_xyxy": None,
            "pred_son_xyxy": None,
            "predict_step": 0,
        }
