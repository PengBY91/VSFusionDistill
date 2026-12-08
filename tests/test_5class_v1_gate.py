"""Unit tests for segment-level splitting (2m lock) and 12-17 5-class v1 gates."""

from __future__ import annotations

import pytest

from tools.eval_5class_v1_gate import evaluate_v1_gates
from tools.prepare_5class_dataset import audit_split, recording_level_split


def test_segment_split_locks_2m_eval_only_and_zero_leakage():
    rows = []
    # 5 classes x 4 trainable segments + 1 eval-only 2m segment + 2 BG segments
    for t in range(1, 6):
        for seg in (f"T{t}-ON-0750-01", f"T{t}-ON-1000-01", f"T{t}-OFF-1000-01", f"T{t}-ON-WRAP-01"):
            for k in range(3):
                rows.append({"sample_id": f"{seg}_{k}", "segment_id": seg, "recording": seg})
        seg2m = f"T{t}-ON-2000-01"
        for k in range(2):
            rows.append({
                "sample_id": f"{seg2m}_{k}",
                "segment_id": seg2m,
                "recording": seg2m,
                "segment_type": "检测专用",
            })
    for bg in ("BK-ON-01", "BK-OFF-01", "BK-BUBBLE-01", "BK-WALL-01"):
        for k in range(2):
            rows.append({
                "sample_id": f"{bg}_{k}",
                "segment_id": bg,
                "recording": bg,
                "segment_type": "纯背景段",
            })

    seg_map = recording_level_split(rows, seed=0, lock_2m_eval=True, lock_bk_eval=True)
    for t in range(1, 6):
        assert seg_map[f"T{t}-ON-2000-01"] == "test"
    for bg in ("BK-ON-01", "BK-OFF-01", "BK-BUBBLE-01", "BK-WALL-01"):
        assert seg_map[bg] == "val"
    for r in rows:
        r["split"] = seg_map[r["segment_id"]]

    audit = audit_split(rows, allow_2m_in_train=False, allow_bk_in_train=False)
    assert audit["segments_per_split"]["test"] >= 5
    assert audit["segments_per_split"]["val"] >= 9
    assert audit["segments_per_split"]["train"] >= 10

    # Explicitly verify placing a 2.0m segment or BK-* segment into train fails hard
    bad_rows = [dict(r) for r in rows]
    for r in bad_rows:
        if r["segment_id"] == "T5-ON-2000-01":
            r["split"] = "train"
    with pytest.raises(SystemExit):
        audit_split(bad_rows, allow_2m_in_train=False)

    bad_bk = [dict(r) for r in rows]
    for r in bad_bk:
        if r["segment_id"] == "BK-ON-01":
            r["split"] = "train"
    with pytest.raises(SystemExit):
        audit_split(bad_bk, allow_bk_in_train=False)


def test_v1_gate_pass_and_failure_modes():
    # Build 5 classes x 4 frames + 20 pure-background frames
    gt = {}
    pred_pass = {}
    for cid in range(5):
        for k in range(4):
            fid = f"c{cid}_f{k}.jpg"
            gt[fid] = [(cid, (100.0, 100.0, 200.0, 200.0))]
            # IoU > 0.30 for 3 frames per class
            box = (110.0, 110.0, 210.0, 210.0) if k < 3 else (300.0, 300.0, 350.0, 350.0)
            pred_pass[fid] = [(cid, 0.75, box)]
    for b in range(20):
        fid = f"bg_{b:02d}.jpg"
        gt[fid] = []
        # 1/20 = 5% < 10%
        pred_pass[fid] = [(1, 0.40, (10.0, 10.0, 50.0, 50.0))] if b == 0 else []

    res_ok = evaluate_v1_gates(gt, pred_pass, n_segments=7)
    assert res_ok["overall_pass"] is True
    assert res_ok["gates"]["bg_fp_rate"] == 0.05
    assert res_ok["scope"]["n_segments"] == 7

    # Failure 1: cable (cid=4) has 0 boxes
    pred_zero = {k: list(v) for k, v in pred_pass.items()}
    for k in range(4):
        pred_zero[f"c4_f{k}.jpg"] = []
    res_zero = evaluate_v1_gates(gt, pred_zero)
    assert res_zero["overall_pass"] is False
    assert res_zero["gates"]["gate1_no_zero_box_class"] is False
    assert "cable" in res_zero["gates"]["zero_box_classes"]

    # Failure 2: background FP rate = 2/20 = 10% (must be strictly < 10%)
    pred_bg = {k: list(v) for k, v in pred_pass.items()}
    pred_bg["bg_01.jpg"] = [(1, 0.45, (20.0, 20.0, 60.0, 60.0))]
    res_bg = evaluate_v1_gates(gt, pred_bg)
    assert res_bg["overall_pass"] is False
    assert res_bg["gates"]["gate3_bg_fp_rate_lt_10pct"] is False
