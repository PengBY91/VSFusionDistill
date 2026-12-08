"""Asynchronous real-time detection overlay display (display-layer only).

Contracts enforced for field acceptance:
1. Only renders live detector outputs (boxes, class names, confidence scores)
   plus frame index, timestamp, active threshold, and live FPS. Never draws GT
   or calibration back-projections.
2. Runs on a dedicated worker thread with a single-slot drop-oldest buffer so
   ``submit()`` never blocks or slows down main inference / logging / bag
   recording.
3. Closing the preview window (user clicks X, presses q/ESC, or X11 drops)
   cleanly tears down ONLY the GUI window while inference, JSONL logging, and
   recording continue uninterrupted.
4. Supports aspect-ratio-preserving 1080p output sized for HDMI-mirrored
   operator screens (<=1080p60, >=10 fps).
"""

from __future__ import annotations

import dataclasses
import logging
import os
import sys
import threading
import time
from typing import Callable, Optional, Sequence

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# High-contrast BGR palette readable on 1080p HDMI-mirrored displays
_PALETTE_BGR = (
    (36, 200, 60),    # bright green
    (0, 165, 255),    # vivid orange
    (255, 190, 0),    # cyan-blue
    (220, 60, 220),   # magenta
    (60, 230, 230),   # yellow
    (90, 90, 255),    # coral red
)


@dataclasses.dataclass(frozen=True)
class Detection:
    """Single real-time detector output box in source-image pixel coordinates."""

    class_id: int
    class_name: str
    score: float
    bbox_xyxy: tuple[float, float, float, float]


@dataclasses.dataclass
class OverlayStats:
    """Runtime telemetry for the asynchronous display thread."""

    submitted_frames: int = 0
    rendered_frames: int = 0
    dropped_frames: int = 0
    window_closed_by_user: bool = False
    gui_active: bool = False
    gui_fallback_reason: str = ""
    total_render_ms: float = 0.0
    start_monotonic: float = 0.0
    end_monotonic: float = 0.0

    @property
    def avg_render_ms(self) -> float:
        if self.rendered_frames <= 0:
            return 0.0
        return self.total_render_ms / self.rendered_frames

    @property
    def overlay_fps(self) -> float:
        elapsed = self.end_monotonic - self.start_monotonic
        if self.rendered_frames <= 0 or elapsed <= 0.0:
            return 0.0
        return self.rendered_frames / elapsed


def _fit_to_canvas(
    frame_bgr: np.ndarray, target_size: tuple[int, int]
) -> tuple[np.ndarray, float, int, int]:
    """Letterbox ``frame_bgr`` onto ``(width, height)`` without distortion."""
    src_h, src_w = frame_bgr.shape[:2]
    dst_w, dst_h = int(target_size[0]), int(target_size[1])
    if src_w <= 0 or src_h <= 0:
        raise ValueError(f"Invalid frame dimensions: {(src_h, src_w)}")

    scale = min(dst_w / float(src_w), dst_h / float(src_h))
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))

    if (new_w, new_h) != (src_w, src_h):
        interp = cv2.INTER_LINEAR if scale >= 1.0 else cv2.INTER_AREA
        resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=interp)
    else:
        resized = frame_bgr.copy()

    if (new_w, new_h) == (dst_w, dst_h):
        return resized, scale, 0, 0

    canvas = np.full((dst_h, dst_w, 3), 18, dtype=np.uint8)
    pad_x = (dst_w - new_w) // 2
    pad_y = (dst_h - new_h) // 2
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    return canvas, scale, pad_x, pad_y


def render_overlay_frame(
    frame_bgr: np.ndarray,
    detections: Sequence[Detection],
    *,
    frame_idx: int,
    timestamp_s: float,
    conf_thresh: float,
    infer_fps: float = 0.0,
    overlay_fps: float = 0.0,
    target_size: tuple[int, int] = (1920, 1080),
) -> np.ndarray:
    """Render detector boxes, labels, scores, and HUD onto a target canvas."""
    if frame_bgr.ndim == 2:
        frame_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2BGR)
    elif frame_bgr.ndim == 3 and frame_bgr.shape[2] == 4:
        frame_bgr = frame_bgr[:, :, :3]

    canvas, scale, pad_x, pad_y = _fit_to_canvas(frame_bgr, target_size)
    dst_h, dst_w = canvas.shape[:2]

    # Scale strokes and fonts cleanly with canvas height (tuned for 1080p)
    ui_scale = max(0.6, dst_h / 1080.0)
    box_thick = max(2, int(round(3 * ui_scale)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.72 * ui_scale
    font_thick = max(1, int(round(2 * ui_scale)))

    for det in detections:
        x1, y1, x2, y2 = det.bbox_xyxy
        px1 = max(0, min(dst_w - 1, int(round(x1 * scale + pad_x))))
        py1 = max(0, min(dst_h - 1, int(round(y1 * scale + pad_y))))
        px2 = max(0, min(dst_w - 1, int(round(x2 * scale + pad_x))))
        py2 = max(0, min(dst_h - 1, int(round(y2 * scale + pad_y))))
        if px2 <= px1 or py2 <= py1:
            continue

        color = _PALETTE_BGR[int(det.class_id) % len(_PALETTE_BGR)]
        cv2.rectangle(canvas, (px1, py1), (px2, py2), color, box_thick)

        label = f"{det.class_name} {det.score:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, font_thick)
        pad = max(4, int(round(5 * ui_scale)))
        bg_y2 = max(th + baseline + 2 * pad, py1)
        bg_y1 = max(0, bg_y2 - th - baseline - 2 * pad)
        bg_x2 = min(dst_w - 1, px1 + tw + 2 * pad)
        cv2.rectangle(canvas, (px1, bg_y1), (bg_x2, bg_y2), color, cv2.FILLED)
        cv2.putText(
            canvas,
            label,
            (px1 + pad, bg_y2 - baseline - pad),
            font,
            font_scale,
            (10, 10, 10),
            font_thick,
            cv2.LINE_AA,
        )

    # Semi-transparent HUD banner (frame_idx, timestamp, threshold, det count, FPS)
    hud_h = max(36, int(round(46 * ui_scale)))
    hud_roi = canvas[0:hud_h, 0:dst_w]
    dark = np.zeros_like(hud_roi)
    cv2.addWeighted(dark, 0.65, hud_roi, 0.35, 0.0, hud_roi)

    hud_text = (
        f"LIVE DETECTION OVERLAY  |  frame #{frame_idx:06d}  |  "
        f"t={timestamp_s:.3f}s  |  thr={conf_thresh:.2f}  |  "
        f"det={len(detections)}  |  infer={infer_fps:.1f} fps  |  "
        f"disp={overlay_fps:.1f} fps"
    )
    cv2.putText(
        canvas,
        hud_text,
        (14, int(round(hud_h * 0.68))),
        font,
        0.62 * ui_scale,
        (240, 245, 250),
        max(1, int(round(1.6 * ui_scale))),
        cv2.LINE_AA,
    )
    return canvas


def _has_display_server() -> bool:
    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return True


class AsyncOverlayDisplay:
    """Non-blocking display & optional MP4 overlay sink on a background thread."""

    def __init__(
        self,
        *,
        window_name: str = "Detection Overlay (HDMI Mirror)",
        target_size: tuple[int, int] = (1920, 1080),
        fullscreen: bool = False,
        headless: bool = False,
        video_path: Optional[str] = None,
        video_fps: float = 20.0,
        snapshot_path: Optional[str] = None,
        show_hook: Optional[Callable[[np.ndarray], bool]] = None,
    ) -> None:
        self.window_name = window_name
        self.target_size = (int(target_size[0]), int(target_size[1]))
        self.fullscreen = bool(fullscreen)
        self.headless = bool(headless)
        self.video_path = video_path
        self.video_fps = float(video_fps)
        self.snapshot_path = snapshot_path
        self._show_hook = show_hook

        self.stats = OverlayStats()
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._pending: Optional[dict] = None
        self._stop = False
        self._writer: Optional[cv2.VideoWriter] = None
        self._window_created = False
        self._snapshot_has_det = False
        self._snapshot_saved = False

        if self._show_hook is not None:
            self.stats.gui_active = not self.headless
        elif self.headless:
            self.stats.gui_active = False
            self.stats.gui_fallback_reason = "headless flag enabled"
        elif not _has_display_server():
            self.stats.gui_active = False
            self.stats.gui_fallback_reason = "no DISPLAY/WAYLAND_DISPLAY available"
            logger.warning(
                "Overlay GUI disabled (%s); inference, logging, and recording continue.",
                self.stats.gui_fallback_reason,
            )
        else:
            self.stats.gui_active = True

        self._thread = threading.Thread(
            target=self._worker_loop, name="async-overlay-display", daemon=True
        )
        self._thread.start()

    def submit(
        self,
        frame_bgr: np.ndarray,
        detections: Sequence[Detection],
        *,
        frame_idx: int,
        timestamp_s: float,
        conf_thresh: float,
        infer_fps: float = 0.0,
    ) -> None:
        """Enqueue latest frame for async rendering without blocking caller."""
        item = {
            "frame": frame_bgr.copy(),
            "detections": tuple(detections),
            "frame_idx": int(frame_idx),
            "timestamp_s": float(timestamp_s),
            "conf_thresh": float(conf_thresh),
            "infer_fps": float(infer_fps),
        }
        with self._cond:
            if self._stop:
                return
            self.stats.submitted_frames += 1
            if self._pending is not None:
                self.stats.dropped_frames += 1
            self._pending = item
            self._cond.notify()

    def _ensure_writer(self) -> Optional[cv2.VideoWriter]:
        if not self.video_path:
            return None
        if self._writer is None:
            parent = os.path.dirname(os.path.abspath(self.video_path))
            if parent:
                os.makedirs(parent, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            w, h = self.target_size
            writer = cv2.VideoWriter(self.video_path, fourcc, max(1.0, self.video_fps), (w, h))
            if not writer.isOpened():
                logger.warning("Failed to open overlay video writer at %s", self.video_path)
                return None
            self._writer = writer
        return self._writer

    def _show_frame_gui(self, canvas: np.ndarray) -> None:
        if not self.stats.gui_active:
            return
        try:
            if self._show_hook is not None:
                keep_open = bool(self._show_hook(canvas))
                if not keep_open:
                    self.stats.gui_active = False
                    self.stats.window_closed_by_user = True
                return

            if not self._window_created:
                cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
                if self.fullscreen:
                    cv2.setWindowProperty(
                        self.window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN
                    )
                else:
                    cv2.resizeWindow(self.window_name, self.target_size[0], self.target_size[1])
                self._window_created = True

            cv2.imshow(self.window_name, canvas)
            key = cv2.waitKey(1) & 0xFF
            visible = cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE)
            if key in (ord("q"), 27) or visible < 1:
                self.stats.gui_active = False
                self.stats.window_closed_by_user = True
                logger.info(
                    "Overlay preview window closed by user; inference and logging continue."
                )
                self._destroy_window_safe()
        except Exception as exc:
            self.stats.gui_active = False
            self.stats.gui_fallback_reason = f"gui error: {exc}"
            logger.warning(
                "Overlay GUI closed due to error (%s); inference and logging continue.",
                exc,
            )
            self._destroy_window_safe()

    def _destroy_window_safe(self) -> None:
        if not self._window_created:
            return
        try:
            cv2.destroyWindow(self.window_name)
            cv2.waitKey(1)
        except Exception:
            pass
        self._window_created = False

    def _maybe_save_snapshot(self, canvas: np.ndarray, has_det: bool) -> None:
        if not self.snapshot_path:
            return
        if self._snapshot_has_det:
            return
        if (not self._snapshot_saved) or has_det:
            parent = os.path.dirname(os.path.abspath(self.snapshot_path))
            if parent:
                os.makedirs(parent, exist_ok=True)
            cv2.imwrite(self.snapshot_path, canvas)
            self._snapshot_saved = True
            if has_det:
                self._snapshot_has_det = True

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while self._pending is None and not self._stop:
                    self._cond.wait()
                if self._pending is None and self._stop:
                    break
                item = self._pending
                self._pending = None

            # Skip all rendering work if neither GUI nor video nor snapshot needs frames
            need_render = (
                self.stats.gui_active
                or bool(self.video_path)
                or (bool(self.snapshot_path) and not self._snapshot_has_det)
            )
            if not need_render:
                continue

            t0 = time.perf_counter()
            if self.stats.start_monotonic <= 0.0:
                self.stats.start_monotonic = t0
            elapsed = max(1e-6, t0 - self.stats.start_monotonic)
            cur_disp_fps = (
                self.stats.rendered_frames / elapsed if self.stats.rendered_frames > 0 else 0.0
            )
            canvas = render_overlay_frame(
                item["frame"],
                item["detections"],
                frame_idx=item["frame_idx"],
                timestamp_s=item["timestamp_s"],
                conf_thresh=item["conf_thresh"],
                infer_fps=item["infer_fps"],
                overlay_fps=cur_disp_fps,
                target_size=self.target_size,
            )
            writer = self._ensure_writer()
            if writer is not None:
                writer.write(canvas)
            self._maybe_save_snapshot(canvas, len(item["detections"]) > 0)
            self._show_frame_gui(canvas)
            t1 = time.perf_counter()

            self.stats.rendered_frames += 1
            self.stats.total_render_ms += (t1 - t0) * 1000.0
            self.stats.end_monotonic = t1

        self._destroy_window_safe()
        if self._writer is not None:
            self._writer.release()
            self._writer = None

    def close(self, timeout_s: float = 5.0) -> OverlayStats:
        """Flush latest pending frame, stop worker thread, and return stats."""
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        self._thread.join(timeout=timeout_s)
        return self.stats
