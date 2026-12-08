import numpy as np
import pytest

from aodet.tracking import (
    ByteTrackWrapper,
    FrameLevelFusionBaseline,
    TemporalFusionConfig,
    TemporalFusionTracker,
    compute_camera_health,
    compute_tracking_metrics,
)


def _det(x, y, w, h, score=0.8, cat=2):
    return {"bbox": [float(x), float(y), float(w), float(h)], "score": float(score), "category_id": int(cat)}


def test_bytetrack_wrapper_tracks_moving_box():
    bt = ByteTrackWrapper()
    tids = []
    for t in range(10):
        tracks = bt.update([_det(100 + t * 4, 200 + t * 2, 80, 60, score=0.75, cat=2)])
        assert len(tracks) == 1
        tids.append(tracks[0]["track_id"])
    assert len(set(tids)) == 1


def test_compute_camera_health_distinguishes_clear_vs_haze():
    rng = np.random.default_rng(0)
    clear = np.zeros((180, 320, 3), dtype=np.uint8)
    clear[:, :160] = 220
    clear[:, 160:] = 30
    clear[40:140, 80:240] = rng.integers(0, 255, size=(100, 160, 3), dtype=np.uint8)
    hazy = np.full((180, 320, 3), 90, dtype=np.uint8)
    h_clear = compute_camera_health(clear)
    h_haze = compute_camera_health(hazy)
    assert h_clear > 0.70
    assert h_haze < 0.10


def test_compute_tracking_metrics_counts_drops_idsw_and_delay():
    recs = [
        {"track_id": None, "is_predicted": False},  # pre-lock miss (frame 0)
        {"track_id": None, "is_predicted": False},  # pre-lock miss (frame 1)
        {"track_id": 1, "is_predicted": False},     # first lock at frame 2
        {"track_id": 1, "is_predicted": False},
        {"track_id": 1, "is_predicted": False},
        {"track_id": None, "is_predicted": False},  # drop 1 (2 frames)
        {"track_id": None, "is_predicted": False},
        {"track_id": 2, "is_predicted": False},     # IDSW #1
        {"track_id": 2, "is_predicted": True},      # predicted frame (no drop in full, drop in measured-only)
        {"track_id": 2, "is_predicted": False},
    ]
    m = compute_tracking_metrics(recs, fps=10.0)
    assert m["first_lock_frame"] == 2
    assert m["first_lock_delay_s"] == 0.2
    assert m["stable_lock_frame"] == 2
    assert m["unique_id_count"] == 2
    assert m["idsw"] == 1
    assert m["drop_count"] == 1
    assert m["drop_frames"] == 2
    assert m["drop_duration_s"] == 0.2
    assert m["predicted_frames"] == 1
    assert m["measured_only_drop_count"] == 2
    assert m["measured_only_drop_frames"] == 3


def test_temporal_fusion_hysteresis_and_explicit_coasting_limit():
    cfg = TemporalFusionConfig(switch_confirm_frames=3, max_predict_frames=2)
    tf = TemporalFusionTracker(cfg)

    # 1) Start with sonar only (camera blind) -> SONAR
    r0 = tf.update([], [_det(40, 200, 20, 30, 0.9, 2)], cam_health_override=0.1)
    assert r0["track_id"] == 1
    assert r0["active_source"] == "SONAR"
    assert not r0["is_predicted"]

    # 2) Single-frame camera flicker under good health must NOT immediately flip active_source
    r1 = tf.update([_det(500, 400, 120, 80, 0.7, 2)], [_det(41, 202, 20, 30, 0.9, 2)], cam_health_override=0.8)
    assert r1["track_id"] == 1
    assert r1["active_source"] == "SONAR"

    # 3) Brief 2-frame total blackout -> explicit prediction coasting keeping same ID
    p1 = tf.update([], [], cam_health_override=0.1)
    p2 = tf.update([], [], cam_health_override=0.1)
    assert p1["track_id"] == 1 and p1["is_predicted"] is True and p1["pred_son_xyxy"] is not None
    assert p2["track_id"] == 1 and p2["is_predicted"] is True

    # 4) 3rd missed frame exceeds max_predict_frames=2 -> MUST honestly drop (no fabrication!)
    p3 = tf.update([], [], cam_health_override=0.1)
    assert p3["track_id"] is None
    assert p3["state"] == "LOST"
    assert p3["is_predicted"] is False


def test_frame_level_baseline_exposes_id_switch_on_modality_flip():
    fb = FrameLevelFusionBaseline()
    r0 = fb.update([_det(500, 400, 120, 80, 0.8, 2)], [])
    # BYTETracker requires 2 consecutive frames to activate a brand-new track after frame 1
    _ = fb.update([], [_det(40, 200, 20, 30, 0.9, 2)])
    r2 = fb.update([], [_det(41, 201, 20, 30, 0.9, 2)])
    assert r0["track_id"] is not None and r2["track_id"] is not None
    assert r0["track_id"] != r2["track_id"]
