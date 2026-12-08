"""Evaluate tracking stability across 4 routes on continuous UXO 2024 sequences:
  1. Pure Camera (BYTETracker)
  2. Pure Sonar (BYTETracker)
  3. Frame-level Decision Fusion (naive frame-by-frame switching)
  4. Temporal-level Fusion (health weighting + hysteresis + <=0.5s explicit prediction coasting)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from aodet.tracking import (
    ByteTrackWrapper,
    FrameLevelFusionBaseline,
    TemporalFusionConfig,
    TemporalFusionTracker,
    compute_camera_health,
    compute_tracking_metrics,
)
from aodet.tracking.bytetrack_adapter import ByteTrackConfig
from tools.decision_fusion_demo import degrade_camera_for_display

PREV_SCRATCH = "/root/.gemini/antigravity-cli/brain/bd4a9d57-f173-46ad-9c08-3a849a6ee147/scratch"
RAW_BASE = "/mnt/d/pby/uxo-full/extracted/recordings"
FPS = 12.0


def load_all_dets(path: str, min_score: float = 0.05) -> Dict[int, List[Dict[str, Any]]]:
    with open(path) as f:
        rows = json.load(f) or []
    d: Dict[int, List[Dict[str, Any]]] = {}
    for r in rows:
        if float(r.get("score", 0.0)) >= min_score:
            d.setdefault(int(r["image_id"]), []).append(r)
    for v in d.values():
        v.sort(key=lambda x: -float(x["score"]))
    return d


def pick_primary_track(tracks: List[Dict[str, Any]], prev_tid: int | None) -> Dict[str, Any] | None:
    if not tracks:
        return None
    if prev_tid is not None:
        for t in tracks:
            if int(t["track_id"]) == int(prev_tid):
                return t
    return max(tracks, key=lambda t: float(t["score"]))


def build_sequences() -> List[Dict[str, Any]]:
    df_103140 = pd.read_csv(
        os.path.join(REPO, "results/decision-fusion-2026-12-10/paired_103140_228_653/frame_meta.csv")
    ).sort_values("frame_idx")
    c_103140_d4 = load_all_dets(os.path.join(REPO, "results/decision-fusion-2026-12-10/cont_b2/pred.camera.d4.json"))
    s_103140_d4 = load_all_dets(os.path.join(REPO, "results/decision-fusion-2026-12-10/cont_b0/pred.sonar_uncoupled.d4.json"))

    df_3 = pd.read_csv(os.path.join(PREV_SCRATCH, "tmp_paired_3recs/frame_meta.csv"))
    c_3_d0 = load_all_dets(os.path.join(PREV_SCRATCH, "pred_cont_b2/pred.camera.d0.json"))
    c_3_d4 = load_all_dets(os.path.join(PREV_SCRATCH, "pred_cont_b2/pred.camera.d4.json"))
    s_3 = load_all_dets(os.path.join(PREV_SCRATCH, "pred_cont_b0/pred.sonar_uncoupled.d0.json"))

    def make_frames(sub_df, cls_dir, rec, level_fn, cam_d0, cam_d4, son_d):
        frames = []
        sub_df = sub_df.sort_values("frame_idx").reset_index(drop=True)
        n = len(sub_df)
        for pos, r in sub_df.iterrows():
            iid = int(r["camera_image_id"])
            sid = int(r["sonar_image_id"])
            fidx = int(r["frame_idx"])
            lvl = level_fn(pos, n, fidx)
            frames.append(
                {
                    "pos": pos,
                    "sample_id": r["sample_id"],
                    "recording": rec,
                    "cls_dir": cls_dir,
                    "frame_idx": fidx,
                    "level": lvl,
                    "cam_dets": cam_d0.get(iid, []) if lvl == "d0" else cam_d4.get(iid, []),
                    "son_dets": son_d.get(sid, []),
                }
            )
        return frames

    sub_121327 = df_3[df_3["recording"] == "2023-09-21_121327"]
    sub_110229 = df_3[df_3["recording"] == "2023-09-21_110229"]
    sub_124915 = df_3[df_3["recording"] == "2023-09-21_124915"]

    return [
        {
            "seq_id": "seq1_incendiary_halfblind_139",
            "title": "20磅燃烧弹 · 全程合成浑水半盲（139帧）",
            "scenario": "相机半盲 + 声呐偶漏",
            "target_zh": "20磅燃烧弹",
            "recording": "2023-09-21_121327",
            "frames": make_frames(sub_121327, "20lbs_incendiary", "2023-09-21_121327", lambda p, n, f: "d4", c_3_d0, c_3_d4, s_3),
        },
        {
            "seq_id": "seq2_incendiary_clear_haze_clear_139",
            "title": "20磅燃烧弹 · 清晰→浑水半盲→恢复清晰（139帧）",
            "scenario": "跨工况切换（半盲）",
            "target_zh": "20磅燃烧弹",
            "recording": "2023-09-21_121327",
            "frames": make_frames(
                sub_121327, "20lbs_incendiary", "2023-09-21_121327",
                lambda p, n, f: "d0" if (p < 30 or p >= n - 30) else "d4", c_3_d0, c_3_d4, s_3
            ),
        },
        {
            "seq_id": "seq3_mortar_clear_blind_clear_136",
            "title": "15cm迫击炮弹俯视 · 清晰→全盲→恢复清晰（136帧）",
            "scenario": "跨工况切换（相机全盲）",
            "target_zh": "15cm迫击炮弹（俯视）",
            "recording": "2023-09-21_110229",
            "frames": make_frames(
                sub_110229, "15cm_mortar", "2023-09-21_110229",
                lambda p, n, f: "d0" if (p < 30 or p >= n - 30) else "d4", c_3_d0, c_3_d4, s_3
            ),
        },
        {
            "seq_id": "seq4_mortar_long_blind_426",
            "title": "15cm迫击炮弹 · 全程重度浑水长序列（426帧）",
            "scenario": "相机几乎全盲 + 长时声呐缺失边界",
            "target_zh": "15cm迫击炮弹",
            "recording": "2023-09-21_103140",
            "frames": make_frames(df_103140, "15cm_mortar", "2023-09-21_103140", lambda p, n, f: "d4", c_103140_d4, c_103140_d4, s_103140_d4),
        },
        {
            "seq_id": "seq5_weak_sonar_clear_97",
            "title": "声呐极弱 + 相机清晰对照（97帧）",
            "scenario": "反面压测（验证不被弱声呐拖垮）",
            "target_zh": "20磅燃烧弹",
            "recording": "2023-09-21_124915",
            "frames": make_frames(sub_124915, "20lbs_incendiary", "2023-09-21_124915", lambda p, n, f: "d0", c_3_d0, c_3_d4, s_3),
        },
    ]


def compute_frame_health_cache(seq: Dict[str, Any]) -> List[float]:
    healths = []
    for fr in seq["frames"]:
        rdir = os.path.join(RAW_BASE, fr["cls_dir"], fr["recording"])
        img_path = os.path.join(rdir, "gopro", f"{fr['frame_idx']:04d}.jpg")
        bgr = cv2.imread(img_path)
        if bgr is None:
            healths.append(0.0)
            continue
        if fr["level"] != "d0":
            bgr = degrade_camera_for_display(bgr, fr["sample_id"], fr["level"])
        healths.append(compute_camera_health(bgr))
    return healths


def evaluate_sequence(
    seq: Dict[str, Any],
    healths: List[float],
    bt_cfg: ByteTrackConfig,
    tf_cfg: TemporalFusionConfig,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    bt_cam = ByteTrackWrapper(bt_cfg)
    bt_son = ByteTrackWrapper(bt_cfg)
    fb = FrameLevelFusionBaseline(bt_cfg)
    tf = TemporalFusionTracker(tf_cfg)

    recs = {"camera": [], "sonar": [], "frame_fusion": [], "temporal_fusion": []}
    prev_cam_id = None
    prev_son_id = None

    for fr, h in zip(seq["frames"], healths):
        # 1. Pure Camera
        ctks = bt_cam.update(fr["cam_dets"])
        ct = pick_primary_track(ctks, prev_cam_id)
        if ct is not None:
            prev_cam_id = int(ct["track_id"])
        recs["camera"].append(
            {
                "frame_idx": fr["frame_idx"],
                "level": fr["level"],
                "track_id": None if ct is None else int(ct["track_id"]),
                "is_predicted": False,
                "active_source": "CAMERA" if ct is not None else "LOST",
                "track": ct,
                "cam_health": h,
            }
        )

        # 2. Pure Sonar
        stks = bt_son.update(fr["son_dets"])
        st = pick_primary_track(stks, prev_son_id)
        if st is not None:
            prev_son_id = int(st["track_id"])
        recs["sonar"].append(
            {
                "frame_idx": fr["frame_idx"],
                "level": fr["level"],
                "track_id": None if st is None else int(st["track_id"]),
                "is_predicted": False,
                "active_source": "SONAR" if st is not None else "LOST",
                "track": st,
                "cam_health": h,
            }
        )

        # 3. Frame-level Decision Fusion
        fr_res = fb.update(fr["cam_dets"], fr["son_dets"])
        fr_res["frame_idx"] = fr["frame_idx"]
        fr_res["level"] = fr["level"]
        fr_res["cam_health"] = h
        recs["frame_fusion"].append(fr_res)

        # 4. Temporal-level Fusion
        tf_res = tf.update(fr["cam_dets"], fr["son_dets"], cam_health_override=h)
        tf_res["frame_idx"] = fr["frame_idx"]
        tf_res["level"] = fr["level"]
        recs["temporal_fusion"].append(tf_res)

    metrics = {k: compute_tracking_metrics(v, fps=FPS) for k, v in recs.items()}
    return metrics, recs


def check_acceptance(m: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    mc, ms, mt = m["camera"], m["sonar"], m["temporal_fusion"]
    # Compare temporal fusion vs best of (camera, sonar)
    best_single_drop = min(mc["drop_count"], ms["drop_count"])
    best_single_idsw = min(mc["idsw"], ms["idsw"])
    delays = [x for x in (mc["first_lock_delay_s"], ms["first_lock_delay_s"]) if x is not None]
    best_single_delay = min(delays) if delays else None

    strict_drop_lt = mt["drop_count"] < best_single_drop
    nonworse_drop = mt["drop_count"] <= best_single_drop
    strict_idsw_lt = mt["idsw"] < best_single_idsw
    nonworse_idsw = mt["idsw"] <= best_single_idsw
    delay_ok = (
        mt["first_lock_delay_s"] is not None
        and best_single_delay is not None
        and (mt["first_lock_delay_s"] - best_single_delay) <= 1.0
    )
    return {
        "best_single_drop": best_single_drop,
        "best_single_idsw": best_single_idsw,
        "best_single_delay_s": best_single_delay,
        "drop_strictly_lower": strict_drop_lt,
        "drop_no_worse": nonworse_drop,
        "idsw_strictly_lower": strict_idsw_lt,
        "idsw_no_worse": nonworse_idsw,
        "delay_within_1s": delay_ok,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        default="/root/.dsh/bot/workspace/水下声光/03-感知/时序融合跟踪-2026-12-08",
    )
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    bt_cfg = ByteTrackConfig(
        track_high_thresh=0.30,
        track_low_thresh=0.10,
        new_track_thresh=0.30,
        track_buffer=30,
        match_thresh=0.80,
        fuse_score=True,
        frame_rate=int(FPS),
    )
    tf_cfg = TemporalFusionConfig(
        bt_cfg=bt_cfg,
        switch_confirm_frames=4,
        max_predict_frames=6,  # 0.50s @ 12 fps
        reassoc_max_gap_frames=24,  # 2.00s @ 12 fps
    )

    seqs = build_sequences()
    summary_rows = []
    all_details = {}

    for seq in seqs:
        healths = compute_frame_health_cache(seq)
        metrics, recs = evaluate_sequence(seq, healths, bt_cfg, tf_cfg)
        acc = check_acceptance(metrics)
        all_details[seq["seq_id"]] = {"seq": {k: v for k, v in seq.items() if k != "frames"}, "metrics": metrics, "acceptance": acc}
        print(f"\n=== {seq['seq_id']} | {seq['title']} (avg_health={np.mean(healths):.2f}) ===")
        for route, r_zh in [
            ("camera", "纯相机(ByteTrack)"),
            ("sonar", "纯声呐(ByteTrack)"),
            ("frame_fusion", "帧级决策融合"),
            ("temporal_fusion", "时序级融合(本文)"),
        ]:
            mm = metrics[route]
            print(
                f"  {r_zh:18s} | tracked={mm['tracked_frames']:3d}/{mm['total_frames']:3d} (pred={mm['predicted_frames']:2d}) "
                f"| uniqID={mm['unique_id_count']:2d} stab={mm['id_stability_ratio']*100:5.1f}% "
                f"| drop={mm['drop_count']:2d} ({mm['drop_duration_s']:5.2f}s; meas_only={mm['measured_only_drop_count']:2d}/{mm['measured_only_drop_duration_s']:5.2f}s) "
                f"| IDSW={mm['idsw']:2d} | delay={mm['first_lock_frame']}f({mm['first_lock_delay_s']}s) | srcSw={mm['source_switches']:2d}"
            )
            summary_rows.append(
                {
                    "seq_id": seq["seq_id"],
                    "seq_title": seq["title"],
                    "scenario": seq["scenario"],
                    "route": route,
                    "route_zh": r_zh,
                    **mm,
                }
            )
        print(f"  >> Acceptance vs best single: {acc}")

    csv_path = os.path.join(args.out_dir, "跟踪稳定性四项指标对比.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    json_path = os.path.join(args.out_dir, "跟踪稳定性汇总.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_details, f, ensure_ascii=False, indent=2)

    print(f"\nSAVED: {csv_path}\nSAVED: {json_path}")


if __name__ == "__main__":
    main()
