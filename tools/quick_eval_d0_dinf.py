#!/usr/bin/env python3
"""Fast 900-frame full-val D0 & Dinf evaluation for periodic checkpoints.

Loads the model once, runs val inference on d0 and dinf, computes exact 900-frame
all900 (528 blob GT + 372 no-echo negatives) AP50 and per-class AP50 for fused
sonar head and uncoupled sonar head, appends one row to the target CSV, and prints
a single greppable [AUDIT_EVAL_30EP] summary line.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import pandas as pd
import torch
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmengine.runner import Runner, load_checkpoint

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import aodet.datasets  # noqa: E402,F401
import aodet.models  # noqa: E402,F401
from aodet.cuda_compat import install_nms_cpu_fallback  # noqa: E402
from aodet.evaluation.coco_results import to_coco_results  # noqa: E402
from aodet.evaluation.per_branch_metric import (  # noqa: E402
    ap_by_group_and_category,
    blob_eval_img_ids,
    evaluate_prediction_file,
    filter_gt_sources,
)
from aodet.torch_load_compat import trusted_torch_load  # noqa: E402

CATS = ["100lbs_aircraft_bomb", "incindiary_grenade", "mortar_shell"]


def sha256_short(path: str, n: int = 12) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def run_eval(config_path: str, ckpt_path: str, epoch: int, out_dir: str,
             csv_paths: list[str], levels: list[str], device: str = "cuda"):
    cfg = Config.fromfile(config_path)
    init_default_scope(cfg.get("default_scope", "mmdet"))
    install_nms_cpu_fallback()
    os.makedirs(out_dir, exist_ok=True)

    from mmdet.registry import MODELS as DET_MODELS
    model = DET_MODELS.build(cfg.model)
    with trusted_torch_load():
        load_checkpoint(model, ckpt_path, map_location="cpu")
    model = model.to(device).eval()

    dl_cfg = cfg.test_dataloader
    dl_cfg.shuffle = False
    root = dl_cfg.dataset.data_root

    with open(os.path.join(root, "sonar.json")) as f:
        gt_sonar = json.load(f)
    gt_blob = filter_gt_sources(gt_sonar, ("blob",))
    cat_map_sonar = {i: c["id"] for i, c in enumerate(gt_sonar["categories"])}

    meta = pd.read_csv(os.path.join(root, "frame_meta.csv"))
    df_val = meta[meta["split"] == "val"]
    val_ids = sorted(int(x) for x in df_val["sonar_image_id"].dropna().unique())
    blob_ids = blob_eval_img_ids(gt_sonar, val_ids)
    no_echo_ids = set(val_ids) - set(blob_ids)

    metrics = {}
    for lv in levels:
        dl_cfg.dataset.deg_level = lv
        dl = Runner.build_dataloader(dl_cfg)
        preds = None
        for data in dl:
            prepped = model.data_preprocessor(data, False)
            with torch.no_grad():
                out = model.predict(prepped["inputs"], prepped["data_samples"])
            if preds is None:
                preds = {b: [] for b in out}
            for b, ds_list in out.items():
                preds[b].extend(ds_list)

        metrics[lv] = {}
        for branch in ("sonar", "sonar_uncoupled"):
            if branch not in preds:
                continue
            p_path = os.path.join(out_dir, f"pred.{branch}.{lv}.json")
            res = to_coco_results(preds[branch], cat_map_sonar)
            with open(p_path, "w") as f:
                json.dump(res, f)
            m_all = evaluate_prediction_file(gt_blob, p_path, img_ids=val_ids)
            m_blob = evaluate_prediction_file(gt_blob, p_path, img_ids=blob_ids)
            bd = ap_by_group_and_category(gt_blob, res, val_ids, group_of_img=None)
            pc = {r["category"]: round(float(r["AP50"]), 4) for r in bd
                  if r["group"] == "all" and r["category"] in CATS}
            fp_frames = len({
                int(r["image_id"]) for r in res
                if int(r["image_id"]) in no_echo_ids and float(r.get("score", 0.0)) >= 0.30
            })
            metrics[lv][branch] = {
                "all900_AP50": round(float(m_all["AP50"]), 4),
                "blob528_AP50": round(float(m_blob["AP50"]), 4),
                "per_class": pc,
                "no_echo_fp_frames_thr030": fp_frames,
            }

    ckpt_sha = sha256_short(ckpt_path, 12)
    d0 = metrics["d0"]["sonar"]
    di = metrics["dinf"]["sonar"]
    unc = metrics["d0"]["sonar_uncoupled"]
    base = 0.2400

    row = {
        "epoch": epoch,
        "checkpoint": os.path.basename(ckpt_path),
        "ckpt_sha256_12": ckpt_sha,
        "d0_fused_all900_AP50": f"{d0['all900_AP50']:.4f}",
        "dinf_fused_all900_AP50": f"{di['all900_AP50']:.4f}",
        "cam_off_drop_pts": f"{(d0['all900_AP50'] - di['all900_AP50']) * 100:.2f}",
        "diff_d0_vs_02400_pts": f"{(d0['all900_AP50'] - base) * 100:+.2f}",
        "diff_dinf_vs_02400_pts": f"{(di['all900_AP50'] - base) * 100:+.2f}",
        "uncoupled_sonar_all900_AP50": f"{unc['all900_AP50']:.4f}",
        "d0_blob528_AP50": f"{d0['blob528_AP50']:.4f}",
        "dinf_blob528_AP50": f"{di['blob528_AP50']:.4f}",
        "d0_bomb_AP50": f"{d0['per_class']['100lbs_aircraft_bomb']:.4f}",
        "d0_grenade_AP50": f"{d0['per_class']['incindiary_grenade']:.4f}",
        "d0_mortar_AP50": f"{d0['per_class']['mortar_shell']:.4f}",
        "dinf_bomb_AP50": f"{di['per_class']['100lbs_aircraft_bomb']:.4f}",
        "dinf_grenade_AP50": f"{di['per_class']['incindiary_grenade']:.4f}",
        "dinf_mortar_AP50": f"{di['per_class']['mortar_shell']:.4f}",
        "d0_no_echo_fp_frames_thr030": d0["no_echo_fp_frames_thr030"],
        "dinf_no_echo_fp_frames_thr030": di["no_echo_fp_frames_thr030"],
        "data_provenance": "实测",
    }

    with open(os.path.join(out_dir, "quick_eval_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"row": row, "metrics": metrics}, f, ensure_ascii=False, indent=2)

    fieldnames = list(row.keys())
    for csv_p in csv_paths:
        if not csv_p:
            continue
        os.makedirs(os.path.dirname(os.path.abspath(csv_p)), exist_ok=True)
        write_header = not os.path.exists(csv_p) or os.path.getsize(csv_p) == 0
        with open(csv_p, "a", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                w.writeheader()
            w.writerow(row)

    print(
        f"[AUDIT_EVAL_30EP] epoch={epoch} ckpt_sha={ckpt_sha} "
        f"D0_all900={row['d0_fused_all900_AP50']} Dinf_all900={row['dinf_fused_all900_AP50']} "
        f"drop_pts={row['cam_off_drop_pts']} uncoupled_all900={row['uncoupled_sonar_all900_AP50']} "
        f"D0_cls=(bomb:{row['d0_bomb_AP50']},grenade:{row['d0_grenade_AP50']},mortar:{row['d0_mortar_AP50']}) "
        f"D0_no_echo_fp={row['d0_no_echo_fp_frames_thr030']}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("checkpoint")
    ap.add_argument("--epoch", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--csv", action="append", default=[])
    ap.add_argument("--levels", nargs="+", default=["d0", "dinf"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    run_eval(args.config, args.checkpoint, args.epoch, args.out_dir, args.csv, args.levels, args.device)


if __name__ == "__main__":
    main()
