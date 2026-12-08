"""Aggregate 3-seed E12 gated-fusion evaluation results (D0/D2/D4/Dinf + per-class +
camera-off ablation + 372 no-echo false-positive count + 60s continuous stabilizer check)
and render publication-grade Chinese comparison figures.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from aodet.runtime.confirm_stabilizer import (
    OutputConfirmStabilizer,
    measure_center_jitter_pct,
)

FONT_PATH = "/root/.fonts/NotoSansSC-Regular.otf"
fp_zh = fm.FontProperties(fname=FONT_PATH)
plt.rcParams["axes.unicode_minus"] = False

LEVELS = ["d0", "d2", "d4", "dinf"]
LEVEL_ZH = {"d0": "D0 (原始)", "d2": "D2 (中度退化)", "d4": "D4 (重度退化)", "dinf": "D∞ (关相机)"}
CLS_ZH = {
    "100lbs_aircraft_bomb": "100磅航空炸弹",
    "incindiary_grenade": "20磅燃烧弹",
    "mortar_shell": "15cm迫击炮弹",
}


def get_git_sha() -> str:
    try:
        return subprocess.check_output(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def load_ap50(eval_dir: str, branch: str, level: str, gt_mode: str = "blob") -> float:
    rows = json.load(open(os.path.join(eval_dir, "ap_summary.json")))
    for r in rows:
        if r["branch"] == branch and r["level"] == level and r["gt"] == gt_mode:
            return float(r["AP50"])
    raise KeyError(f"Missing ({branch}, {level}, {gt_mode}) in {eval_dir}")


def load_per_class_d0(eval_dir: str, branch: str, gt_mode: str = "blob") -> Dict[str, float]:
    p = os.path.join(eval_dir, "ap_breakdown.json")
    rows = json.load(open(p))
    out: Dict[str, float] = {}
    for r in rows:
        if (
            r.get("branch") == branch
            and r.get("level") == "d0"
            and r.get("gt") == gt_mode
            and r.get("group") == "all"
            and r.get("category") in CLS_ZH
        ):
            out[r["category"]] = float(r["AP50"])
    return out


def count_no_echo_fps(eval_dir: str, branch: str, level: str = "d0", score_thr: float = 0.30) -> int:
    # Identify the 372 val sonar images with no blob GT
    df_meta = pd.read_csv(os.path.join(REPO, "data/paired/uxo_full/frame_meta.csv"))
    val_sonar_ids = set(df_meta[df_meta["split"] == "val"]["sonar_image_id"].astype(int))
    ann_son = json.load(open(os.path.join(REPO, "data/paired/uxo_full/sonar.json")))
    blob_ids = set(int(a["image_id"]) for a in ann_son["annotations"] if a.get("gt_source") == "blob")
    no_echo_ids = val_sonar_ids - blob_ids

    pred_path = os.path.join(eval_dir, f"pred.{branch}.{level}.json")
    preds = json.load(open(pred_path))
    return sum(
        1 for r in preds
        if int(r["image_id"]) in no_echo_ids and float(r.get("score", 0.0)) >= score_thr
    )


def eval_stabilizer_on_val_recordings(eval_dir: str, branch: str = "sonar", level: str = "d0", score_thr: float = 0.30) -> Dict[str, Any]:
    """Run >=3-frame causal confirmation stabilizer over all val recordings ordered by frame_idx."""
    df_meta = pd.read_csv(os.path.join(REPO, "data/paired/uxo_full/frame_meta.csv"))
    df_val = df_meta[df_meta["split"] == "val"].copy()
    ann_son = json.load(open(os.path.join(REPO, "data/paired/uxo_full/sonar.json")))
    blob_ids = set(int(a["image_id"]) for a in ann_son["annotations"] if a.get("gt_source") == "blob")

    preds = json.load(open(os.path.join(eval_dir, f"pred.{branch}.{level}.json")))
    by_img: Dict[int, List[Dict[str, Any]]] = {}
    for r in preds:
        by_img.setdefault(int(r["image_id"]), []).append(r)

    raw_bg_fps = 0
    stab_bg_fps = 0
    raw_boxes_all = []
    stab_boxes_all = []

    for rec, g in df_val.groupby("recording"):
        g = g.sort_values("frame_idx")
        stab = OutputConfirmStabilizer(min_confirm_frames=3, score_thr=score_thr, ema_alpha=0.45)
        raw_seq = []
        stab_seq = []
        for _, row in g.iterrows():
            sid = int(row["sonar_image_id"])
            dets = [d for d in by_img.get(sid, []) if float(d["score"]) >= score_thr]
            dets.sort(key=lambda d: -float(d["score"]))
            emitted = stab.update(dets)
            is_bg = sid not in blob_ids
            if is_bg:
                raw_bg_fps += len(dets)
                stab_bg_fps += len(emitted)
            raw_seq.append(dets[0]["bbox"] if dets else None)
            stab_seq.append(emitted[0]["bbox"] if emitted else None)
        raw_boxes_all.extend(raw_seq + [None])
        stab_boxes_all.extend(stab_seq + [None])

    return {
        "raw_no_echo_fps": raw_bg_fps,
        "stabilized_no_echo_fps": stab_bg_fps,
        "raw_jitter": measure_center_jitter_pct(raw_boxes_all),
        "stabilized_jitter": measure_center_jitter_pct(stab_boxes_all),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-prefix", default="work_dirs/e12_frozen_echo_gated_bearing_yoloxs")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--out-dir", default="/root/.dsh/bot/workspace/水下声光/03-感知/门控融合头-3种子实测-2026-12-08")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    sha = get_git_sha()

    b0_s0_dir = os.path.join(REPO, "work_dirs/e11_b0_sonar_only_yoloxs_seed0/eval_val")
    b0_s0_blob = load_ap50(b0_s0_dir, "sonar_uncoupled", "d0", "blob")
    b0_s0_all = load_ap50(b0_s0_dir, "sonar_uncoupled", "d0", "all")
    b0_s0_cls = load_per_class_d0(b0_s0_dir, "sonar_uncoupled", "blob")
    b0_s0_noecho = count_no_echo_fps(b0_s0_dir, "sonar_uncoupled", "d0", 0.30)

    b0_3seed_blobs = [
        load_ap50(os.path.join(REPO, f"work_dirs/e11_b0_sonar_only_yoloxs_seed{s}/eval_val"), "sonar_uncoupled", "d0", "blob")
        for s in (0, 1, 2)
    ]
    b0_3seed_mean = float(np.mean(b0_3seed_blobs))

    seed_rows = []
    per_level_fused = {lv: [] for lv in LEVELS}
    per_level_uncoupled = {lv: [] for lv in LEVELS}
    per_cls_fused = {c: [] for c in CLS_ZH}
    noecho_fused_list = []
    stab_summaries = {}

    for s in args.seeds:
        edir = os.path.join(REPO, f"{args.work_prefix}_seed{s}", "eval_val")
        row = {"seed": s}
        for lv in LEVELS:
            f_blob = load_ap50(edir, "sonar", lv, "blob")
            u_blob = load_ap50(edir, "sonar_uncoupled", lv, "blob")
            f_all = load_ap50(edir, "sonar", lv, "all")
            per_level_fused[lv].append(f_blob)
            per_level_uncoupled[lv].append(u_blob)
            row[f"fused_{lv}_blob"] = round(f_blob, 4)
            row[f"fused_{lv}_all"] = round(f_all, 4)
            row[f"uncoupled_{lv}_blob"] = round(u_blob, 4)
        row["delta_d0_vs_b0s0_pts"] = round((row["fused_d0_blob"] - b0_s0_blob) * 100, 2)
        row["delta_d0_vs_b0mean_pts"] = round((row["fused_d0_blob"] - b0_3seed_mean) * 100, 2)
        row["cam_off_drop_pts"] = round((row["fused_d0_blob"] - row["fused_dinf_blob"]) * 100, 2)
        row["dinf_vs_b0s0_pts"] = round((row["fused_dinf_blob"] - b0_s0_blob) * 100, 2)
        ne = count_no_echo_fps(edir, "sonar", "d0", 0.30)
        noecho_fused_list.append(ne)
        row["no_echo_372_fp_d0"] = ne

        cls_d0 = load_per_class_d0(edir, "sonar", "blob")
        for c in CLS_ZH:
            val = cls_d0.get(c, 0.0)
            per_cls_fused[c].append(val)
            row[f"cls_{c}_d0"] = round(val, 4)

        stab_summaries[f"seed{s}"] = eval_stabilizer_on_val_recordings(edir, "sonar", "d0", 0.30)
        row["stab_no_echo_fp"] = stab_summaries[f"seed{s}"]["stabilized_no_echo_fps"]
        row["stab_jitter_median_pct"] = stab_summaries[f"seed{s}"]["stabilized_jitter"]["median_pct"]
        seed_rows.append(row)

    # Save CSV & JSON
    csv_path = os.path.join(args.out_dir, "门控融合头-三种子全评读数.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(seed_rows[0].keys()))
        w.writeheader()
        w.writerows(seed_rows)

    summary = {
        "git_sha": sha,
        "baseline_b0_seed0_blob": round(b0_s0_blob, 4),
        "baseline_b0_seed0_all": round(b0_s0_all, 4),
        "baseline_b0_3seed_mean_blob": round(b0_3seed_mean, 4),
        "baseline_b0_seed0_no_echo_fp": b0_s0_noecho,
        "fused_mean_by_level_blob": {lv: round(float(np.mean(per_level_fused[lv])), 4) for lv in LEVELS},
        "fused_std_by_level_blob": {lv: round(float(np.std(per_level_fused[lv])), 4) for lv in LEVELS},
        "fused_mean_no_echo_fp": round(float(np.mean(noecho_fused_list)), 2),
        "seeds": seed_rows,
        "stabilizer": stab_summaries,
    }
    json_path = os.path.join(args.out_dir, "门控融合头-三种子汇总.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # ==================== 3-Panel Publication Figure ====================
    fig, axes = plt.subplots(1, 3, figsize=(19.5, 6.8), dpi=200)
    fig.patch.set_facecolor("#0E141F")

    # Panel 1: 4-level double bars (Pure Sonar vs Echo-Gated Fusion mean +- std)
    ax = axes[0]
    ax.set_facecolor("#141D2C")
    for sp in ax.spines.values(): sp.set_color("#334155")
    x = np.arange(len(LEVELS))
    w = 0.34
    u_means = [float(np.mean(per_level_uncoupled[lv])) * 100 for lv in LEVELS]
    f_means = [float(np.mean(per_level_fused[lv])) * 100 for lv in LEVELS]
    f_stds = [float(np.std(per_level_fused[lv])) * 100 for lv in LEVELS]

    b1 = ax.bar(x - w/2, u_means, width=w, color="#FB923C", edgecolor="#0B111C", label="纯声呐冻结骨干 (B0 种子0)")
    b2 = ax.bar(x + w/2, f_means, width=w, yerr=f_stds, capsize=5, color="#22C55E", edgecolor="#0B111C", error_kw=dict(ecolor="#F8FAFC", lw=1.4), label="门控融合头 (3种子均值±标准差)")
    # Plot individual seed dots so no seed is hidden
    for li, lv in enumerate(LEVELS):
        ys = [v * 100 for v in per_level_fused[lv]]
        ax.scatter([x[li] + w/2] * len(ys), ys, color="#FACC15", s=26, zorder=5, edgecolor="#0E141F", lw=0.6)
    for bar, v in zip(b1, u_means):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=9.5, color="#FDBA74", fontproperties=fp_zh)
    for bar, v, sd in zip(b2, f_means, f_stds):
        ax.text(bar.get_x() + bar.get_width()/2, v + sd + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#4ADE80", fontproperties=fp_zh)
    ax.axhline(27.0, color="#38BDF8", linestyle="--", lw=1.2, label="D0 验收线 (27.0%)")
    ax.set_xticks(x)
    ax.set_xticklabels([LEVEL_ZH[lv] for lv in LEVELS], fontproperties=fp_zh, fontsize=10, color="#E2E8F0")
    ax.set_ylabel("有回波帧 AP50 (%)", fontproperties=fp_zh, fontsize=11, color="#E2E8F0")
    ax.set_title("A. 四档退化双柱对比（全 3 种子散点）", fontproperties=fp_zh, fontsize=13, color="#F8FAFC", fontweight="bold", pad=10)
    ax.tick_params(colors="#CBD5E1")
    ax.grid(axis="y", color="#263248", linestyle="--", alpha=0.8)
    ax.set_ylim(0, max(max(f_means) + max(f_stds) + 8, 36))
    leg = ax.legend(loc="lower right", frameon=True, facecolor="#162032", edgecolor="#334155", prop=fp_zh, fontsize=9)
    for t in leg.get_texts(): t.set_color("#F1F5F9")

    # Panel 2: Per-class D0 AP50
    ax = axes[1]
    ax.set_facecolor("#141D2C")
    for sp in ax.spines.values(): sp.set_color("#334155")
    cats = list(CLS_ZH.keys())
    xc = np.arange(len(cats))
    u_c = [b0_s0_cls.get(c, 0.0) * 100 for c in cats]
    f_c = [float(np.mean(per_cls_fused[c])) * 100 for c in cats]
    f_csd = [float(np.std(per_cls_fused[c])) * 100 for c in cats]
    b1c = ax.bar(xc - w/2, u_c, width=w, color="#FB923C", edgecolor="#0B111C", label="纯声呐 (B0 种子0)")
    b2c = ax.bar(xc + w/2, f_c, width=w, yerr=f_csd, capsize=5, color="#22C55E", edgecolor="#0B111C", error_kw=dict(ecolor="#F8FAFC", lw=1.4), label="门控融合头 (D0, 3种子)")
    for bar, v in zip(b1c, u_c):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=9.5, color="#FDBA74", fontproperties=fp_zh)
    for bar, v, sd in zip(b2c, f_c, f_csd):
        ax.text(bar.get_x() + bar.get_width()/2, v + sd + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#4ADE80", fontproperties=fp_zh)
    ax.set_xticks(xc)
    ax.set_xticklabels([CLS_ZH[c] for c in cats], fontproperties=fp_zh, fontsize=10, color="#E2E8F0")
    ax.set_ylabel("D0 逐类 AP50 (%)", fontproperties=fp_zh, fontsize=11, color="#E2E8F0")
    ax.set_title("B. D0 逐类 AP50 对比（3 类全报）", fontproperties=fp_zh, fontsize=13, color="#F8FAFC", fontweight="bold", pad=10)
    ax.tick_params(colors="#CBD5E1")
    ax.grid(axis="y", color="#263248", linestyle="--", alpha=0.8)
    ax.set_ylim(0, max(max(u_c + f_c) + 12, 45))
    leg = ax.legend(loc="upper right", frameon=True, facecolor="#162032", edgecolor="#334155", prop=fp_zh, fontsize=9)
    for t in leg.get_texts(): t.set_color("#F1F5F9")

    # Panel 3: Camera-off ablation per seed (D0 ON vs Dinf OFF) + Pure Sonar line
    ax = axes[2]
    ax.set_facecolor("#141D2C")
    for sp in ax.spines.values(): sp.set_color("#334155")
    xs = np.arange(len(args.seeds))
    on_vals = [r["fused_d0_blob"] * 100 for r in seed_rows]
    off_vals = [r["fused_dinf_blob"] * 100 for r in seed_rows]
    bo1 = ax.bar(xs - w/2, on_vals, width=w, color="#22C55E", edgecolor="#0B111C", label="开相机 (D0)")
    bo2 = ax.bar(xs + w/2, off_vals, width=w, color="#38BDF8", edgecolor="#0B111C", label="关相机 (D∞)")
    ax.axhline(b0_s0_blob * 100, color="#FB923C", linestyle="--", lw=1.6, label=f"纯声呐基线 ({b0_s0_blob*100:.2f}%)")
    for i, (v1, v2) in enumerate(zip(on_vals, off_vals)):
        ax.text(xs[i] - w/2, v1 + 0.6, f"{v1:.2f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#4ADE80", fontproperties=fp_zh)
        ax.text(xs[i] + w/2, v2 + 0.6, f"{v2:.2f}", ha="center", va="bottom", fontsize=9.5, color="#7DD3FC", fontproperties=fp_zh)
        drop = v1 - v2
        ax.text(xs[i], max(v1, v2) + 3.0, f"关相机掉 {drop:+.2f} 点", ha="center", va="bottom", fontsize=9.5, color="#FACC15", fontproperties=fp_zh)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"种子 {s}" for s in args.seeds], fontproperties=fp_zh, fontsize=10.5, color="#E2E8F0")
    ax.set_ylabel("有回波帧 AP50 (%)", fontproperties=fp_zh, fontsize=11, color="#E2E8F0")
    ax.set_title("C. 逐种子关相机消融（全 3 种子不挑）", fontproperties=fp_zh, fontsize=13, color="#F8FAFC", fontweight="bold", pad=10)
    ax.tick_params(colors="#CBD5E1")
    ax.grid(axis="y", color="#263248", linestyle="--", alpha=0.8)
    ax.set_ylim(0, max(max(on_vals + off_vals) + 10, 38))
    leg = ax.legend(loc="lower right", frameon=True, facecolor="#162032", edgecolor="#334155", prop=fp_zh, fontsize=9)
    for t in leg.get_texts(): t.set_color("#F1F5F9")

    fig.suptitle(
        "冻结强单模骨干 + 声呐回波门控方位列带融合（模态丢弃 D0:D2:D4:D∞ = 0.35:0.20:0.20:0.25 · 3 种子全报）",
        fontproperties=fp_zh, fontsize=15.5, color="#FACC15", y=0.98, fontweight="bold",
    )
    fig.text(
        0.012, 0.96, " 实测 · 含合成浑水退化 ",
        fontproperties=fp_zh, fontsize=10.5, color="#FFFFFF", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#16A34A", edgecolor="#4ADE80", lw=1.2),
    )
    fig.text(
        0.5, 0.015,
        f"数据：UXO 2024 验证集 900 帧（528 帧有回波 + 372 帧无回波，测试集 900 帧封存未动）| "
        f"无回波 372 帧误报(conf≥0.30)：纯声呐 {b0_s0_noecho} vs 融合均值 {np.mean(noecho_fused_list):.1f} | 代码：VSFusionDistill@{sha}",
        ha="center", fontproperties=fp_zh, fontsize=10, color="#94A3B8",
    )
    plt.tight_layout(rect=[0.01, 0.04, 0.99, 0.93])
    fig_path = os.path.join(args.out_dir, "图1-门控融合头三种子四档与消融对比.png")
    fig.savefig(fig_path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)

    print("E12_EVAL_PLOT_DONE")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
