#!/usr/bin/env python
"""Aggregate the E11 degradation scans into the 12-11 review material.

Reads the existing ``eval_val/ap_summary.json`` of the E11 arms (no training,
no re-inference), pivots AP50/AP by arm x branch x level with seed mean/std,
draws the two figures, and runs ``tools/correlation_table.py`` on the fusion
arms to get the per-level branch-error correlation.

Outputs land in ``results/degrad-scan-2026-12-10/``:

    scan_table.csv    long format, one row per (arm, seed, branch, level, gt)
    scan_table.md     pivot table, AP50 mean +- std across seeds
    degrad_curves.png panel A sonar side (blob GT), panel B camera side (all)
    fusion_gain.png   panel A fused - uncoupled, panel B fused - B0 (matched)
    corr_<arm>.csv    per-level phi / dP_miss / spearman (fixed tau)

Usage::

    .venv-gpu/bin/python tools/degrad_scan_report.py
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEVELS = ["d0", "d1", "d2", "d3", "d4", "dinf"]
LEVEL_LABELS = ["D0", "D1", "D2", "D3", "D4", "D∞"]

# arm -> (label, [(run, seed), ...], branches to read)
ARMS = {
    "b0": ("B0 sonar-only", [(f"e11_b0_sonar_only_yoloxs_seed{s}", s) for s in (0, 1, 2)],
           ["sonar_uncoupled"]),
    "b2": ("B2 fusion", [(f"e11_b2_cross_attn_nominal_yoloxs_seed{s}", s) for s in (0, 1, 2)],
           ["sonar", "sonar_uncoupled", "camera"]),
    "b2a": ("B2a gamma-fix", [("e11_b2a_gamma_fix_yoloxs_seed0", 0)],
            ["sonar", "sonar_uncoupled", "camera"]),
    "b2b": ("B2b query-drop", [("e11_b2b_sonar_qdrop_yoloxs_seed0", 0)],
            ["sonar", "sonar_uncoupled", "camera"]),
    "bcam": ("Bcam camera-only", [(f"e11_bcam_camera_only_yoloxs_seed{s}", s) for s in (0, 1, 2)],
             ["camera"]),
}


def read_run(run: str, branches) -> list[dict]:
    path = os.path.join(REPO, "work_dirs", run, "eval_val", "ap_summary.json")
    if not os.path.exists(path):
        print(f"[skip] {run}: no eval_val/ap_summary.json", file=sys.stderr)
        return []
    with open(path) as f:
        rows = json.load(f)
    return [r for r in rows if r["branch"] in branches and r["level"] in LEVELS]


def pivot(rows: list[dict], branch: str, gt: str, metric: str) -> dict:
    """level -> list of per-seed values for one (branch, gt)."""
    out = {lv: [] for lv in LEVELS}
    for r in rows:
        if r["branch"] == branch and r["gt"] == gt:
            out[r["level"]].append(float(r[metric]))
    return out


def fmt(vals: list[float]) -> str:
    if not vals:
        return "—"
    m = statistics.fmean(vals)
    if len(vals) == 1:
        return f"{m:.3f}"
    return f"{m:.3f}±{statistics.stdev(vals):.3f}"


def write_table(long_rows: list[dict], out_dir: str) -> None:
    fields = ["arm", "label", "seed", "branch", "level", "gt", "AP", "AP50",
              "AR@100", "run"]
    with open(os.path.join(out_dir, "scan_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(long_rows)

    lines = ["# E11 退化扫描 AP50（val，六档，种子均值±标准差）", "",
             "口径：AP50 = COCO AP@IoU0.50；数值来自各 run 的 "
             "`eval_val/ap_summary.json`（未重训、未重推理）。"
             "B0/B2 声呐侧训练 GT 为 blob，相机侧只有 all 口径。", ""]
    header = "| 臂 | 支路 | GT | " + " | ".join(LEVEL_LABELS) + " |"
    sep = "|---|---|---|" + "---|" * len(LEVELS)
    lines += [header, sep]
    specs = [
        ("b0", "sonar_uncoupled", "blob"),
        ("b0", "sonar_uncoupled", "all"),
        ("b2", "sonar", "blob"),
        ("b2", "sonar_uncoupled", "blob"),
        ("b2", "camera", "all"),
        ("b2a", "sonar", "blob"),
        ("b2b", "sonar", "blob"),
        ("bcam", "camera", "all"),
    ]
    for arm, branch, gt in specs:
        rows = [r for r in long_rows if r["arm"] == arm]
        pv = pivot(rows, branch, gt, "AP50")
        cells = [fmt(pv[lv]) for lv in LEVELS]
        lines.append(f"| {ARMS[arm][0]} | {branch} | {gt} | " + " | ".join(cells) + " |")
    lines += ["", "同表 mAP@[.5:.95] 见 `scan_table.csv`（字段 AP）。", ""]
    with open(os.path.join(out_dir, "scan_table.md"), "w") as f:
        f.write("\n".join(lines))


def curve(ax, rows, branch, gt, label, color, marker):
    pv = pivot(rows, branch, gt, "AP50")
    means = [statistics.fmean(pv[lv]) if pv[lv] else float("nan") for lv in LEVELS]
    stds = [statistics.stdev(pv[lv]) if len(pv[lv]) > 1 else 0.0 for lv in LEVELS]
    x = list(range(len(LEVELS)))
    ax.plot(x, means, marker=marker, color=color, label=label, lw=2)
    ax.fill_between(x,
                    [m - s for m, s in zip(means, stds)],
                    [m + s for m, s in zip(means, stds)],
                    color=color, alpha=0.15)


def make_figures(all_rows: dict, out_dir: str) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    curve(ax1, all_rows["b0"], "sonar_uncoupled", "blob", "B0 sonar-only", "#1f77b4", "o")
    curve(ax1, all_rows["b2"], "sonar", "blob", "B2 fused sonar head", "#d62728", "s")
    curve(ax1, all_rows["b2"], "sonar_uncoupled", "blob", "B2 non-fused sonar head",
          "#ff9896", "^")
    ax1.set_title("sonar side (GT=blob)")
    ax1.set_ylabel("AP50")
    ax1.set_xlabel("camera degradation level")
    ax1.set_xticks(range(len(LEVELS)))
    ax1.set_xticklabels(LEVEL_LABELS)
    ax1.set_ylim(0, 1)
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8, loc="lower left")

    curve(ax2, all_rows["bcam"], "camera", "all", "Bcam camera-only", "#2ca02c", "o")
    curve(ax2, all_rows["b2"], "camera", "all", "B2 camera head", "#9467bd", "s")
    ax2.set_title("camera side (GT=all)")
    ax2.set_xlabel("camera degradation level")
    ax2.set_xticks(range(len(LEVELS)))
    ax2.set_xticklabels(LEVEL_LABELS)
    ax2.set_ylim(0, 1)
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8, loc="lower left")

    fig.suptitle("E11 degradation scan, val split (mean ± seed std; B0/B2 3 seeds, Bcam 3 seeds)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "degrad_curves.png"), dpi=160)
    plt.close(fig)

    # fusion gain: fused - uncoupled, and fused - B0 (seed-matched)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for arm, color, marker in (("b2", "#d62728", "o"), ("b2a", "#ff7f0e", "s"),
                               ("b2b", "#8c564b", "^")):
        rows = all_rows[arm]
        fused = pivot(rows, "sonar", "blob", "AP50")
        unc = pivot(rows, "sonar_uncoupled", "blob", "AP50")
        d = [statistics.fmean(fused[lv]) - statistics.fmean(unc[lv]) if fused[lv] and unc[lv]
             else float("nan") for lv in LEVELS]
        ax1.plot(range(len(LEVELS)), d, marker=marker, color=color, label=ARMS[arm][0], lw=2)
        # fused - B0 per seed, then mean
        b0 = pivot(all_rows["b0"], "sonar_uncoupled", "blob", "AP50")
        dd = []
        for lv in LEVELS:
            pairs = []
            for run, seed in ARMS[arm][1]:
                b0r = [r for r in all_rows["b0"] if r["seed"] == seed and r["level"] == lv
                       and r["branch"] == "sonar_uncoupled" and r["gt"] == "blob"]
                fr = [r for r in rows if r["seed"] == seed and r["level"] == lv
                      and r["branch"] == "sonar" and r["gt"] == "blob"]
                if b0r and fr:
                    pairs.append(float(fr[0]["AP50"]) - float(b0r[0]["AP50"]))
            dd.append(statistics.fmean(pairs) if pairs else float("nan"))
        ax2.plot(range(len(LEVELS)), dd, marker=marker, color=color, label=ARMS[arm][0], lw=2)
    for ax, title in ((ax1, "fused head − non-fused head"), (ax2, "fused head − B0 (seed-matched)")):
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(title)
        ax.set_xlabel("camera degradation level")
        ax.set_xticks(range(len(LEVELS)))
        ax.set_xticklabels(LEVEL_LABELS)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    ax1.set_ylabel("Δ AP50")
    fig.suptitle("Does the fused sonar head gain anything from the camera? (val, GT=blob)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fusion_gain.png"), dpi=160)
    plt.close(fig)


def make_corr_figure(corr_rows: list[dict], out_dir: str) -> None:
    """phi and conditional-miss lift per level, B2 fused head with CI."""
    if not corr_rows:
        return
    sel = [r for r in corr_rows if r["arm"] == "b2" and r["sonar_branch"] == "sonar"]
    if not sel:
        return
    order = {lv: i for i, lv in enumerate(LEVELS)}
    sel.sort(key=lambda r: order[r["level"]])
    x = [order[r["level"]] for r in sel]
    phi = [float(r["phi"]) for r in sel]
    phi_lo = [float(r["phi_ci95"].strip("()").split(",")[0]) for r in sel]
    phi_hi = [float(r["phi_ci95"].strip("()").split(",")[1]) for r in sel]
    dp = [float(r["delta_p_miss"]) for r in sel]
    dp_lo = [float(r["delta_p_miss_ci95"].strip("()").split(",")[0]) for r in sel]
    dp_hi = [float(r["delta_p_miss_ci95"].strip("()").split(",")[1]) for r in sel]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.errorbar(x, phi, yerr=[(p - l) for p, l in zip(phi, phi_lo)],
                 fmt="o-", color="#1f77b4", ecolor="#1f77b4", capsize=4, lw=2)
    ax1.axhline(0, color="k", lw=0.8)
    ax1.set_title("Branch miss correlation φ (B2 fused sonar head)")
    ax1.set_ylabel("φ (negative = complementary misses)")
    ax1.set_xticks(range(len(LEVELS)))
    ax1.set_xticklabels(LEVEL_LABELS)
    ax1.grid(alpha=0.3)

    ax2.errorbar(x, dp, yerr=[(p - l) for p, l in zip(dp, dp_lo)],
                 fmt="s-", color="#d62728", ecolor="#d62728", capsize=4, lw=2)
    ax2.axhline(0, color="k", lw=0.8)
    ax2.set_title("P(miss sonar | miss camera) − P(miss sonar)")
    ax2.set_ylabel("ΔP_miss")
    ax2.set_xticks(range(len(LEVELS)))
    ax2.set_xticklabels(LEVEL_LABELS)
    ax2.grid(alpha=0.3)

    fig.suptitle("Sonar–camera branch error correlation, val split, 528 matched pairs, "
                 "existence tau=0.25 (fixed), IoU 0.5, GT=blob", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "branch_corr.png"), dpi=160)
    plt.close(fig)


def run_correlation(out_dir: str) -> list[dict]:
    rows = []
    for arm in ("b2", "b2a", "b2b"):
        run = ARMS[arm][1][0][0]
        run_dir = os.path.join(REPO, "work_dirs", run, "eval_val")
        out_csv = os.path.join(out_dir, f"corr_{arm}.csv")
        cmd = [sys.executable, os.path.join(REPO, "tools", "correlation_table.py"),
               run_dir, "--paired", os.path.join(REPO, "data", "paired", "uxo_full"),
               "--split", "val", "--levels", *LEVELS, "--out", out_csv]
        print(f"[corr] {arm}: {' '.join(cmd[1:])}", file=sys.stderr)
        p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
        if p.returncode != 0:
            print(p.stdout[-2000:], p.stderr[-2000:], file=sys.stderr)
            continue
        with open(out_csv) as f:
            for r in csv.DictReader(f):
                r["arm"] = arm
                rows.append(r)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "results", "degrad-scan-2026-12-10"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    all_rows = {}
    long_rows = []
    for arm, (label, runs, branches) in ARMS.items():
        rows = []
        for run, seed in runs:
            for r in read_run(run, branches):
                r = dict(r)
                r.update(arm=arm, label=label, seed=seed, run=run)
                rows.append(r)
                long_rows.append({k: r.get(k) for k in
                                  ["arm", "label", "seed", "branch", "level", "gt",
                                   "AP", "AP50", "AR@100", "run"]})
        all_rows[arm] = rows
        print(f"[read] {arm}: {len(rows)} rows", file=sys.stderr)

    long_rows.sort(key=lambda r: (r["arm"], r["seed"], r["branch"], r["level"]))
    write_table(long_rows, args.out)
    make_figures(all_rows, args.out)
    corr = run_correlation(args.out)
    if corr:
        with open(os.path.join(args.out, "corr_all.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(corr[0].keys()))
            w.writeheader()
            w.writerows(corr)
        make_corr_figure(corr, args.out)
    print(f"done -> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
