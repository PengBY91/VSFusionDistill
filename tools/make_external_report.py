"""Collect external-baseline eval JSONs into the comparison table + bar chart.

    python tools/make_external_report.py \
        --dir results/external-2026-12-08 \
        --out /root/.dsh/bot/workspace/水下声光/03-感知/外部对照-2026-12-08
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

_FONT = "/root/.dsh/bot/workspace/水下声光/08-协作/fonts/NotoSansSC-Regular.otf"
if os.path.exists(_FONT):
    font_manager.fontManager.addfont(_FONT)
    plt.rcParams["font.family"] = "Noto Sans SC"
plt.rcParams["axes.unicode_minus"] = False

# in-house numbers, 3-seed means at D0 (documented in doc/experiments.md §3)
INHOUSE = [
    ("自家 · 只用相机", "TwoStreamYOLOX(Bcam)", "相机 640", 0.847, 0.0, 16.14),
    ("自家 · 只用声呐", "TwoStreamYOLOX(B0)", "声呐 640", 0.258, 0.0, 8.96),
    ("自家 · 双流融合", "TwoStreamYOLOX(B2)", "相机+声呐", 0.183, 0.0, 20.0),
]

ARMS = {
    "camera": ("外部 · 只用相机", "YOLO11-L", "相机 640"),
    "sonar": ("外部 · 只用声呐", "YOLO11-L", "声呐 640"),
    "fusion": ("外部 · 四通道早期融合", "YOLO11-L(4ch)", "相机+声呐 4ch"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/external-2026-12-08")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    speed = {}
    sp = os.path.join(args.dir, "inhouse_speed.json")
    if os.path.exists(sp):
        speed = json.load(open(sp))
    rows = []
    for arm, (label, model, inp) in ARMS.items():
        p = os.path.join(args.dir, f"eval_{arm}_blob.json")
        if not os.path.exists(p):
            p = os.path.join(args.dir, f"eval_{arm}.json")
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        rows.append({"group": label, "model": model, "input": inp,
                     "AP50": d["AP50"], "ms": d["speed_ms_per_image"]["inference"],
                     "params": d["params_m"],
                     "task": "camera" if arm == "camera" else "sonar(blob)"})
    keys = {"自家 · 只用相机": "bcam", "自家 · 只用声呐": "b0", "自家 · 双流融合": "b2"}
    for label, model, inp, ap50, ms, prm in INHOUSE:
        arm = keys.get(label)
        if arm and arm in speed:
            ms = speed[arm]["ms_per_image"]
        rows.append({"group": label, "model": model, "input": inp,
                     "AP50": ap50, "ms": ms, "params": prm,
                     "task": "camera" if "相机" in inp and "声呐" not in inp
                     else "sonar(blob)"})
    # sort: camera task first, then sonar task, keep external/in-house pairs
    order = {"外部 · 只用相机": 0, "自家 · 只用相机": 1,
             "外部 · 只用声呐": 2, "自家 · 只用声呐": 3,
             "外部 · 四通道早期融合": 4, "自家 · 双流融合": 5}
    rows.sort(key=lambda r: order.get(r["group"], 9))

    import csv
    with open(os.path.join(args.out, "对照表.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["组别", "模型", "输入", "评测任务/GT", "AP50",
                    "每图耗时(ms)", "参数量(M)"])
        for r in rows:
            w.writerow([r["group"], r["model"], r["input"], r["task"],
                        f"{r['AP50']:.4f}", f"{r['ms']:.1f}",
                        f"{r['params']:.1f}"])

    lines = ["# 外部强模型 × 自家：同一 val 900 帧上的 AP50", "",
             "口径：AP50 = IoU 0.5 的平均精度、类感知；相机任务用相机 GT（900 帧全评），"
             "声呐/融合任务用声呐 blob GT（528 帧，无 blob 的帧不计入）；"
             "外部模型为 ultralytics 内置 COCO 式 mAP50，自家为 pycocotools AP@0.5；"
             "自家数字为 3 种子均值（seed0 单值在括号里）。", "",
             "| 组别 | 模型 | 输入 | 评测任务/GT | AP50 | 每图耗时 | 参数量 |",
             "|---|---|---|---|---|---|---|"]
    seed0 = {"自家 · 只用相机": "0.8503", "自家 · 只用声呐": "0.2677",
             "自家 · 双流融合": "0.1701"}
    for r in rows:
        extra = f"（seed0 {seed0[r['group']]}）" if r["group"] in seed0 else ""
        lines.append(f"| {r['group']} | {r['model']} | {r['input']} | "
                     f"{r['task']} | **{r['AP50']:.3f}**{extra} | "
                     f"{r['ms']:.1f} ms | {r['params']:.1f} M |")
    lines += ["", "注：外部每图耗时为 ultralytics 报告的单图推理时间；"
              "自家耗时为训练时记录的推理时间参考值。", ""]
    with open(os.path.join(args.out, "对照表.md"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # bar chart
    labels = [r["group"].replace(" · ", "\n") for r in rows]
    vals = [r["AP50"] for r in rows]
    colors = ["#4C78A8" if "外部" in r["group"] else
              ("#F58518" if "相机" in r["group"] else
               ("#54A24B" if "声呐" in r["group"] else "#B279A2"))
              for r in rows]
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=200)
    bars = ax.bar(range(len(vals)), vals, color=colors, width=0.62)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}",
                ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("AP50 (IoU 0.5, class-aware)")
    ax.set_ylim(0, 1.0)
    ax.set_title("同一 val 900 帧：外部 YOLO11-L 与自家双流检测器（AP50）", fontsize=13)
    ax.grid(axis="y", ls=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "图-四组对照.png"))
    print("rows", len(rows))


if __name__ == "__main__":
    main()
