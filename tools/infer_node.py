#!/usr/bin/env python3
"""Real-time detection inference node with optional asynchronous ``--overlay``.

Field usage on laptop HDMI-mirrored operator screen (1080p, >=10 fps):
    DISPLAY=:0 /root/pby/code/VSFusionDistill/.venv-gpu/bin/python tools/infer_node.py \
        --weights <model.pt> --source 0 --conf 0.30 --overlay --overlay-fullscreen \
        --log-jsonl run_det.jsonl --overlay-video run_overlay.mp4

When ``--overlay`` is NOT passed:
    No preview window, no display thread, and no overlay video writer are
    created; inference and JSONL logging run identically to headless mode.
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Iterator, Optional, Sequence

import cv2
import numpy as np

# Ensure repo root is importable regardless of cwd
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from aodet.runtime.overlay import AsyncOverlayDisplay, Detection

logger = logging.getLogger("infer_node")


def parse_size(spec: str) -> tuple[int, int]:
    parts = spec.lower().replace("×", "x").split("x")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Expected WxH (e.g. 1920x1080), got {spec!r}")
    w, h = int(parts[0]), int(parts[1])
    if w <= 0 or h <= 0:
        raise argparse.ArgumentTypeError(f"Width and height must be positive, got {spec!r}")
    return w, h


class BaseDetector:
    """Minimal detector interface returning real per-frame detections."""

    def predict(self, frame_bgr: np.ndarray, conf: float) -> list[Detection]:
        raise NotImplementedError


class YoloDetector(BaseDetector):
    """Ultralytics YOLO11/YOLOv8 detector wrapper."""

    def __init__(self, weights: str, imgsz: int = 640, device: str = "0") -> None:
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.imgsz = int(imgsz)
        self.device = device
        # Warm up once on a tiny dummy array so first-frame latency doesn't skew stats
        dummy = np.zeros((64, 64, 3), dtype=np.uint8)
        self.model.predict(
            source=dummy, imgsz=self.imgsz, conf=0.5, device=self.device, verbose=False
        )

    def predict(self, frame_bgr: np.ndarray, conf: float) -> list[Detection]:
        res = self.model.predict(
            source=frame_bgr,
            imgsz=self.imgsz,
            conf=float(conf),
            device=self.device,
            verbose=False,
        )[0]
        out: list[Detection] = []
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            return out
        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        clss = boxes.cls.detach().cpu().numpy()
        names = res.names
        for (x1, y1, x2, y2), sc, cid in zip(xyxy, confs, clss):
            ic = int(cid)
            cname = str(names[ic]) if isinstance(names, dict) else str(names[ic])
            out.append(
                Detection(
                    class_id=ic,
                    class_name=cname,
                    score=float(sc),
                    bbox_xyxy=(float(x1), float(y1), float(x2), float(y2)),
                )
            )
        return out


def iter_frames(
    source: str,
    *,
    max_frames: int = 0,
) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield ``(frame_idx, timestamp_s, frame_bgr)`` from camera/video/dir/image/ROS2."""
    # Optional ROS2 topic source: "ros2:/camera/image_raw"
    if source.startswith("ros2:"):
        topic = source[len("ros2:") :]
        yield from _iter_ros2_topic(topic, max_frames=max_frames)
        return

    src_path = Path(source)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    if src_path.is_dir():
        files = sorted(p for p in src_path.iterdir() if p.is_file() and p.suffix.lower() in exts)
        for idx, p in enumerate(files):
            if max_frames > 0 and idx >= max_frames:
                break
            im = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if im is not None:
                yield idx, time.time(), im
        return

    if src_path.is_file() and src_path.suffix.lower() in exts:
        im = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
        if im is None:
            raise RuntimeError(f"Failed to read image: {source}")
        n = max_frames if max_frames > 0 else 1
        for idx in range(n):
            yield idx, time.time(), im
        return

    if any(ch in source for ch in "*?["):
        files = sorted(glob.glob(source))
        for idx, p in enumerate(files):
            if max_frames > 0 and idx >= max_frames:
                break
            im = cv2.imread(p, cv2.IMREAD_COLOR)
            if im is not None:
                yield idx, time.time(), im
        return

    # Camera index or video file / RTSP URL
    cap_src: int | str = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(cap_src)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video/camera source: {source}")
    try:
        idx = 0
        while max_frames <= 0 or idx < max_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            yield idx, time.time(), frame
            idx += 1
    finally:
        cap.release()


def _iter_ros2_topic(topic: str, *, max_frames: int = 0) -> Iterator[tuple[int, float, np.ndarray]]:
    """Lazy ROS2 sensor_msgs/Image subscriber (zero dependency unless used)."""
    import queue
    import rclpy
    from cv_bridge import CvBridge
    from rclpy.node import Node
    from sensor_msgs.msg import Image as RosImage

    q: "queue.Queue[tuple[float, np.ndarray]]" = queue.Queue(maxsize=2)
    bridge = CvBridge()

    class _Sub(Node):
        def __init__(self) -> None:
            super().__init__("detection_infer_node")
            self.create_subscription(RosImage, topic, self._cb, 10)

        def _cb(self, msg: RosImage) -> None:
            im = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            ts = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
            if ts <= 0.0:
                ts = time.time()
            if q.full():
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
            q.put_nowait((ts, im))

    rclpy.init()
    node = _Sub()
    try:
        idx = 0
        while rclpy.ok() and (max_frames <= 0 or idx < max_frames):
            rclpy.spin_once(node, timeout_sec=0.05)
            try:
                ts, im = q.get_nowait()
            except queue.Empty:
                continue
            yield idx, ts, im
            idx += 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


def run_inference_loop(
    detector: BaseDetector,
    frames: Iterator[tuple[int, float, np.ndarray]],
    *,
    conf: float = 0.30,
    log_jsonl: Optional[str] = None,
    overlay: bool = False,
    overlay_window_name: str = "Detection Overlay (HDMI Mirror)",
    overlay_size: tuple[int, int] = (1920, 1080),
    overlay_fullscreen: bool = False,
    overlay_headless: bool = False,
    overlay_video: Optional[str] = None,
    overlay_video_fps: float = 20.0,
    overlay_snapshot: Optional[str] = None,
    overlay_show_hook=None,
) -> dict:
    """Execute main detection loop; attach AsyncOverlayDisplay ONLY if ``overlay=True``."""
    display: Optional[AsyncOverlayDisplay] = None
    if overlay:
        display = AsyncOverlayDisplay(
            window_name=overlay_window_name,
            target_size=overlay_size,
            fullscreen=overlay_fullscreen,
            headless=overlay_headless,
            video_path=overlay_video,
            video_fps=overlay_video_fps,
            snapshot_path=overlay_snapshot,
            show_hook=overlay_show_hook,
        )

    log_fp = None
    if log_jsonl:
        parent = os.path.dirname(os.path.abspath(log_jsonl))
        if parent:
            os.makedirs(parent, exist_ok=True)
        log_fp = open(log_jsonl, "w", encoding="utf-8")

    n_frames = 0
    total_dets = 0
    infer_ms_list: list[float] = []
    submit_ms_list: list[float] = []
    t_start = time.perf_counter()

    try:
        for frame_idx, ts, frame_bgr in frames:
            t0 = time.perf_counter()
            dets = detector.predict(frame_bgr, conf=conf)
            t1 = time.perf_counter()
            infer_ms = (t1 - t0) * 1000.0
            infer_ms_list.append(infer_ms)
            n_frames += 1
            total_dets += len(dets)

            elapsed = max(1e-6, t1 - t_start)
            cur_fps = n_frames / elapsed

            if log_fp is not None:
                rec = {
                    "frame_idx": int(frame_idx),
                    "timestamp_s": round(float(ts), 6),
                    "infer_ms": round(infer_ms, 3),
                    "conf_thresh": float(conf),
                    "detections": [
                        {
                            "class_id": d.class_id,
                            "class_name": d.class_name,
                            "score": round(d.score, 4),
                            "bbox_xyxy": [round(v, 2) for v in d.bbox_xyxy],
                        }
                        for d in dets
                    ],
                }
                log_fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
                log_fp.flush()

            if display is not None:
                ts0 = time.perf_counter()
                display.submit(
                    frame_bgr,
                    dets,
                    frame_idx=frame_idx,
                    timestamp_s=ts,
                    conf_thresh=conf,
                    infer_fps=cur_fps,
                )
                submit_ms_list.append((time.perf_counter() - ts0) * 1000.0)
    finally:
        if log_fp is not None:
            log_fp.close()
        overlay_stats = display.close() if display is not None else None

    total_s = max(1e-6, time.perf_counter() - t_start)
    summary = {
        "overlay_enabled": bool(overlay),
        "n_frames": n_frames,
        "total_detections": total_dets,
        "elapsed_s": round(total_s, 4),
        "mean_loop_fps": round(n_frames / total_s, 2),
        "mean_infer_ms": round(sum(infer_ms_list) / len(infer_ms_list), 3) if infer_ms_list else 0.0,
        "p95_infer_ms": round(float(np.percentile(infer_ms_list, 95)), 3) if infer_ms_list else 0.0,
        "mean_submit_ms": round(sum(submit_ms_list) / len(submit_ms_list), 3) if submit_ms_list else 0.0,
        "overlay_stats": (
            {
                "submitted_frames": overlay_stats.submitted_frames,
                "rendered_frames": overlay_stats.rendered_frames,
                "dropped_frames": overlay_stats.dropped_frames,
                "window_closed_by_user": overlay_stats.window_closed_by_user,
                "gui_fallback_reason": overlay_stats.gui_fallback_reason,
                "avg_render_ms": round(overlay_stats.avg_render_ms, 3),
                "overlay_fps": round(overlay_stats.overlay_fps, 2),
            }
            if overlay_stats is not None
            else None
        ),
    }
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Real-time underwater detection inference node with optional async --overlay."
    )
    ap.add_argument("--weights", required=True, help="Detector weights path (e.g. YOLO11 .pt)")
    ap.add_argument(
        "--source",
        required=True,
        help="Input source: camera index (0), video/RTSP path, image dir/file, or ros2:<topic>",
    )
    ap.add_argument("--conf", type=float, default=0.30, help="Confidence threshold")
    ap.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    ap.add_argument("--device", default="0", help="Torch device (e.g. 0 or cpu)")
    ap.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0 = unlimited)")
    ap.add_argument("--log-jsonl", default="", help="Optional per-frame JSONL detection log path")
    ap.add_argument("--summary-json", default="", help="Optional run summary JSON path")

    # Display-layer-only overlay flags (strictly no effect when --overlay is omitted)
    ap.add_argument(
        "--overlay",
        action="store_true",
        help="Enable async real-time preview window with boxes, class names, and confidence scores",
    )
    ap.add_argument(
        "--overlay-window",
        default="Detection Overlay (HDMI Mirror)",
        help="Preview window title",
    )
    ap.add_argument(
        "--overlay-size",
        type=parse_size,
        default=(1920, 1080),
        help="Target preview/video resolution WxH (default 1920x1080 for HDMI mirror)",
    )
    ap.add_argument(
        "--overlay-fullscreen",
        action="store_true",
        help="Open preview window full-screen on the HDMI-mirrored display",
    )
    ap.add_argument(
        "--overlay-headless",
        action="store_true",
        help="Render overlay video/snapshot without opening a GUI window",
    )
    ap.add_argument(
        "--overlay-video",
        default="",
        help="Optional MP4 path to record overlaid frames (only active with --overlay)",
    )
    ap.add_argument(
        "--overlay-video-fps",
        type=float,
        default=20.0,
        help="Output MP4 frame rate when --overlay-video is set",
    )
    ap.add_argument(
        "--overlay-snapshot",
        default="",
        help="Optional PNG path to save a single rendered overlay frame (only active with --overlay)",
    )
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = build_arg_parser().parse_args(argv)

    detector = YoloDetector(args.weights, imgsz=args.imgsz, device=args.device)
    frames = iter_frames(args.source, max_frames=args.max_frames)
    summary = run_inference_loop(
        detector,
        frames,
        conf=args.conf,
        log_jsonl=args.log_jsonl or None,
        overlay=args.overlay,
        overlay_window_name=args.overlay_window,
        overlay_size=args.overlay_size,
        overlay_fullscreen=args.overlay_fullscreen,
        overlay_headless=args.overlay_headless,
        overlay_video=args.overlay_video or None,
        overlay_video_fps=args.overlay_video_fps,
        overlay_snapshot=args.overlay_snapshot or None,
    )
    if args.summary_json:
        Path(args.summary_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary_json).write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
