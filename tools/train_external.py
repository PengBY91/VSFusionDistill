"""Train an ultralytics YOLO model on one of the exported UXO arms.

Usage:
    python tools/train_external.py --arm camera --epochs 100
    python tools/train_external.py --arm sonar  --epochs 100
    python tools/train_external.py --arm fusion --epochs 100 --ch 4

Arms read from ``/root/pby/data/uxo_external/<arm>/data.yaml``; runs are
written under ``results/external-2026-12-08/runs/<arm>``.
"""

from __future__ import annotations

import argparse
import os
import yaml


def _load_data_meta(data_yaml: str) -> tuple[int, dict[int, str]]:
    with open(data_yaml) as f:
        cfg = yaml.safe_load(f)
    raw_names = cfg["names"]
    if isinstance(raw_names, list):
        names = {i: str(n) for i, n in enumerate(raw_names)}
    elif isinstance(raw_names, dict):
        names = {int(k): str(v) for k, v in raw_names.items()}
    else:
        raise ValueError(f"unsupported names format in {data_yaml}")
    nc = int(cfg.get("nc", len(names)))
    return nc, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["camera", "sonar", "fusion"])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="0")
    ap.add_argument("--ch", type=int, default=3)
    ap.add_argument("--weights", default="yolo11l.pt")
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--name", default="")
    ap.add_argument("--data", default="")
    ap.add_argument("--project", default="")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from ultralytics import YOLO

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data = args.data or f"/root/pby/data/uxo_external/{args.arm}/data.yaml"
    project = args.project or os.path.join(root, "results",
                                           "external-2026-12-08", "runs")
    nc, names = _load_data_meta(data)

    if args.ch == 3:
        model = YOLO(args.weights)
    else:
        # 4-channel input: rebuild the detection model with ch=4, then copy
        # every matching pretrained tensor; the first conv keeps its first 3
        # input planes and zero-initialises the extra channel(s).
        import torch
        from ultralytics.nn.tasks import DetectionModel

        base = YOLO(args.weights)
        cfg = base.model.yaml
        cfg = {k: v for k, v in cfg.items() if k != "channels"}
        m = DetectionModel(cfg, ch=args.ch, nc=nc)
        sd = base.model.state_dict()
        new = m.state_dict()
        with torch.no_grad():
            for k, v in new.items():
                if k in sd and sd[k].shape == v.shape:
                    new[k].copy_(sd[k])
                else:
                    # first conv: 3 -> ch, keep RGB planes
                    if k.endswith("conv.weight") and sd.get(k) is not None \
                            and sd[k].shape[1] == 3 and v.shape[1] == args.ch \
                            and v.shape[2:] == sd[k].shape[2:]:
                        v.zero_()
                        v[:, :3] = sd[k]
                        print("expanded", k, tuple(v.shape))
        m.load_state_dict(new)
        base.model = m
        base.task = "detect"
        m.names = names
        model = base

    model.train(data=data, imgsz=args.imgsz, epochs=args.epochs,
                patience=args.patience, batch=args.batch,
                workers=args.workers, device=args.device, plots=False,
                project=project, name=args.name or args.arm, exist_ok=True,
                amp=True, seed=args.seed, deterministic=False, val=True,
                save_period=-1)


if __name__ == "__main__":
    main()
