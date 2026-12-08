"""Unit tests for the real-time detection inference node and async --overlay."""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from aodet.runtime.overlay import Detection, render_overlay_frame
from tools.infer_node import BaseDetector, run_inference_loop


class _DummyDetector(BaseDetector):
    def __init__(self, delay_s: float = 0.002) -> None:
        self.delay_s = delay_s
        self.calls = 0

    def predict(self, frame_bgr: np.ndarray, conf: float) -> list[Detection]:
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        self.calls += 1
        dets = [
            Detection(
                class_id=0,
                class_name="mortar_shell",
                score=0.87,
                bbox_xyxy=(100.0, 80.0, 260.0, 210.0),
            ),
            Detection(
                class_id=1,
                class_name="ball",
                score=0.22,
                bbox_xyxy=(300.0, 120.0, 380.0, 200.0),
            ),
        ]
        return [d for d in dets if d.score >= conf]


def _make_frames(n: int = 25, shape=(480, 640, 3)):
    base = np.full(shape, 40, dtype=np.uint8)
    for i in range(n):
        yield i, 1700000000.0 + i * 0.05, base


def test_no_overlay_is_exact_noop_and_matches_overlay_detections(tmp_path: Path):
    log_off = tmp_path / "off.jsonl"
    log_on = tmp_path / "on.jsonl"
    snap = tmp_path / "snap.png"

    s_off = run_inference_loop(
        _DummyDetector(delay_s=0.0),
        _make_frames(15),
        conf=0.30,
        log_jsonl=str(log_off),
        overlay=False,
    )
    assert s_off["overlay_enabled"] is False
    assert s_off["overlay_stats"] is None
    assert s_off["n_frames"] == 15

    s_on = run_inference_loop(
        _DummyDetector(delay_s=0.0),
        _make_frames(15),
        conf=0.30,
        log_jsonl=str(log_on),
        overlay=True,
        overlay_headless=True,
        overlay_snapshot=str(snap),
    )
    assert s_on["overlay_enabled"] is True
    assert s_on["n_frames"] == 15
    assert snap.exists()

    recs_off = [json.loads(line) for line in log_off.read_text().splitlines()]
    recs_on = [json.loads(line) for line in log_on.read_text().splitlines()]
    assert len(recs_off) == len(recs_on) == 15
    for a, b in zip(recs_off, recs_on):
        assert a["frame_idx"] == b["frame_idx"]
        assert a["detections"] == b["detections"]


def test_async_overlay_does_not_stall_main_inference():
    """Even if display takes 120ms/frame, main loop stays >>10 fps and drops stale display frames."""
    shown = []

    def slow_show(_canvas: np.ndarray) -> bool:
        shown.append(1)
        time.sleep(0.12)
        return True

    summary = run_inference_loop(
        _DummyDetector(delay_s=0.002),
        _make_frames(30),
        conf=0.30,
        overlay=True,
        overlay_size=(1280, 720),
        overlay_show_hook=slow_show,
    )
    assert summary["n_frames"] == 30
    assert summary["mean_loop_fps"] >= 30.0
    assert summary["mean_submit_ms"] < 15.0
    assert summary["overlay_stats"]["dropped_frames"] > 0


def test_closing_preview_window_never_stops_inference_or_logging(tmp_path: Path):
    """Closing window on frame 2 must not interrupt remaining frames or JSONL log."""
    log_path = tmp_path / "det.jsonl"
    call_count = {"n": 0}

    def close_after_two(_canvas: np.ndarray) -> bool:
        call_count["n"] += 1
        return call_count["n"] < 2  # False signals user closed the preview window

    summary = run_inference_loop(
        _DummyDetector(delay_s=0.003),
        _make_frames(20),
        conf=0.30,
        log_jsonl=str(log_path),
        overlay=True,
        overlay_size=(1280, 720),
        overlay_show_hook=close_after_two,
    )
    assert summary["n_frames"] == 20
    assert summary["overlay_stats"]["window_closed_by_user"] is True
    lines = log_path.read_text().splitlines()
    assert len(lines) == 20


def test_render_overlay_1080p_and_video_output(tmp_path: Path):
    frame = np.full((512, 640, 3), 30, dtype=np.uint8)
    det = Detection(0, "100lbs_aircraft_bomb", 0.91, (120.0, 90.0, 340.0, 260.0))
    canvas = render_overlay_frame(
        frame,
        [det],
        frame_idx=7,
        timestamp_s=12.345,
        conf_thresh=0.30,
        infer_fps=42.5,
        overlay_fps=38.0,
        target_size=(1920, 1080),
    )
    assert canvas.shape == (1080, 1920, 3)
    # Empty detections draws HUD only, leaving center region unchanged (value 30)
    empty_canvas = render_overlay_frame(
        frame,
        [],
        frame_idx=8,
        timestamp_s=12.400,
        conf_thresh=0.30,
        target_size=(1920, 1080),
    )
    assert int(empty_canvas[540, 960, 0]) == 30

    vid = tmp_path / "out.mp4"
    summary = run_inference_loop(
        _DummyDetector(delay_s=0.0),
        _make_frames(12),
        conf=0.30,
        overlay=True,
        overlay_headless=True,
        overlay_size=(1280, 720),
        overlay_video=str(vid),
        overlay_video_fps=20.0,
    )
    assert vid.exists() and vid.stat().st_size > 1000
    cap = cv2.VideoCapture(str(vid))
    assert cap.isOpened()
    assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 1280
    assert int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 720
    cap.release()
    assert summary["overlay_stats"]["rendered_frames"] > 0
