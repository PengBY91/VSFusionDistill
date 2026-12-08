#!/usr/bin/env python3
"""Unified CLI wrapper for underwater detection & optical-sonar fusion pipeline.

Thin shell around existing training, evaluation, and inference scripts under
`VSFusionDistill/tools/`. Does not alter existing script internals; externalizes
all task parameters into `pipeline/run.yaml`.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = Path(__file__).resolve().parent / "run.yaml"


def load_yaml_config(path: Path) -> Dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError(
            "PyYAML is required to read run.yaml. Run with the repo venv:\n"
            f"  {REPO_ROOT / '.venv-gpu/bin/python'} {Path(__file__)} ..."
        ) from exc
    if not path.is_file():
        raise FileNotFoundError(f"Pipeline config not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping at top level of {path}")
    return data


def resolve_python(cfg: Dict[str, Any]) -> str:
    py = cfg.get("project", {}).get("python_bin")
    if py and Path(py).exists():
        return str(py)
    venv_py = REPO_ROOT / ".venv-gpu/bin/python"
    if venv_py.exists():
        return str(venv_py)
    return sys.executable


def resolve_repo_path(p: str) -> str:
    if not p:
        return ""
    path = Path(p)
    return str(path if path.is_absolute() else (REPO_ROOT / path))


def run_cmd(cmd: List[str], dry_run: bool) -> int:
    printable = " ".join(shlex.quote(c) for c in cmd)
    print(f"[pipeline] cmd: {printable}")
    if dry_run:
        return 0
    return subprocess.call(cmd, cwd=str(REPO_ROOT))


def cmd_train(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    py = resolve_python(cfg)
    mod = cfg.get("modality", {})
    data = cfg.get("data", {})
    trn = cfg.get("train", {})
    proj = cfg.get("project", {})
    thr = cfg.get("thresholds", {})

    use_sonar = bool(mod.get("use_sonar", True))
    fusion_mode = str(mod.get("fusion_mode", "echo_gated_bearing"))
    data_format = str(data.get("format", "paired_coco"))
    work_dir = resolve_repo_path(args.work_dir or proj.get("work_dir", "work_dirs/pipeline_run"))
    seed = int(args.seed if args.seed is not None else proj.get("seed", 0))

    if not use_sonar:
        # Delegate to existing optical single-modality 5-class / custom-class pipeline
        script = REPO_ROOT / "tools/run_5class_pipeline.sh"
        if not script.is_file():
            raise FileNotFoundError(f"Missing existing optical pipeline script: {script}")
        if data_format == "yolo_single":
            raise NotImplementedError(
                "Direct `yolo_single` training wrapper is not wired yet: "
                "tools/run_5class_pipeline.sh expects a `paired_coco` directory "
                "(images/camera + camera.json + frame_meta.csv) and converts it via "
                "tools/prepare_5class_dataset.py. Provide `data.format: paired_coco` "
                "or add a direct Ultralytics data.yaml branch here."
            )
        cmd = [
            "bash",
            str(script),
            "--paired", resolve_repo_path(data["root"]),
            "--out-data", resolve_repo_path(data.get("out_external_dir", "/root/pby/data/external_prepared")),
            "--out-run", work_dir,
            "--weights", resolve_repo_path(mod.get("single_optical_weights", "yolo11l.pt")),
            "--epochs", str(trn.get("epochs", 100)),
            "--patience", str(trn.get("patience", 20)),
            "--batch", str(trn.get("batch_size", 16)),
            "--imgsz", str(trn.get("imgsz", 640)),
            "--device", str(proj.get("device", "0")),
            "--conf", str(thr.get("conf", 0.30)),
            "--seed", str(seed),
        ]
        return run_cmd(cmd, dry_run=args.dry_run)

    # Sonar + camera two-stream training via existing tools/train.py
    if fusion_mode not in ("none", "cross_attn", "echo_gated_bearing"):
        raise NotImplementedError(
            f"Training for fusion_mode={fusion_mode!r} is not implemented as a trainable "
            "two-stream head: `decision_frame` and `temporal_track` are inference-time "
            "fusion wrappers over trained single-modality detectors. Use `eval` or `infer` "
            "for those modes, or set `fusion_mode` to `echo_gated_bearing` / `cross_attn`."
        )
    mm_cfg = resolve_repo_path(mod.get("two_stream_config", ""))
    if not mm_cfg or not Path(mm_cfg).is_file():
        raise FileNotFoundError(f"Two-stream mmdet config not found: {mm_cfg}")

    data_root = resolve_repo_path(data["root"]).rstrip("/") + "/"
    classes = cfg.get("classes", [])
    cmd = [
        py,
        str(REPO_ROOT / "tools/train.py"),
        mm_cfg,
        "--work-dir", work_dir,
        "--seed", str(seed),
        "--val-interval", str(trn.get("val_interval", 10)),
        "--cfg-options",
        f"train_dataloader.dataset.data_root={data_root}",
        f"test_dataloader.dataset.data_root={data_root}",
        f"train_cfg.max_epochs={int(trn.get('epochs', 65))}",
    ]
    if classes:
        n_cls = len(classes)
        cmd.extend([
            f"model.camera_head.num_classes={n_cls}",
            f"model.fused_sonar_head.num_classes={n_cls}",
            f"model.uncoupled_sonar_head.num_classes={n_cls}",
        ])
    return run_cmd(cmd, dry_run=args.dry_run)


def cmd_eval(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    py = resolve_python(cfg)
    mod = cfg.get("modality", {})
    data = cfg.get("data", {})
    proj = cfg.get("project", {})

    use_sonar = bool(mod.get("use_sonar", True))
    fusion_mode = str(mod.get("fusion_mode", "echo_gated_bearing"))
    out_dir = resolve_repo_path(args.out_dir or os.path.join(proj.get("work_dir", "work_dirs/pipeline_run"), "eval_val"))
    split = args.split or str(data.get("val_split", "val"))
    if split == str(data.get("sealed_test_split", "test")) and not args.allow_sealed_test:
        raise ValueError(
            f"Refusing to evaluate sealed split {split!r} without --allow-sealed-test."
        )

    if fusion_mode == "temporal_track":
        cmd = [
            py,
            str(REPO_ROOT / "tools/eval_temporal_fusion_tracking.py"),
            "--out-dir", out_dir,
        ]
        return run_cmd(cmd, dry_run=args.dry_run)

    if not use_sonar:
        raise NotImplementedError(
            "Standalone single-optical `eval` wrapper is not wired yet: "
            "existing `tools/eval_5class_v1_gate.py` requires `--data-yaml`, `--weights`, "
            "and `--bg-dir` generated by `tools/run_5class_pipeline.sh`. "
            "Add `eval_data_yaml` & `eval_bg_dir` fields to `run.yaml` to enable direct optical eval."
        )

    mm_cfg = resolve_repo_path(mod.get("two_stream_config", ""))
    ckpt = resolve_repo_path(args.checkpoint or mod.get("checkpoint", ""))
    if not mm_cfg or not Path(mm_cfg).is_file():
        raise FileNotFoundError(f"Two-stream mmdet config not found: {mm_cfg}")
    if not args.dry_run and (not ckpt or not Path(ckpt).is_file()):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")

    levels = [str(lv) for lv in data.get("degradation_levels", ["d0", "d2", "d4", "dinf"])]
    data_root = resolve_repo_path(data["root"]).rstrip("/") + "/"
    device = "cpu" if str(proj.get("device", "0")).lower() == "cpu" else "cuda"
    cmd = [
        py,
        str(REPO_ROOT / "tools/test.py"),
        mm_cfg,
        ckpt,
        "--out-dir", out_dir,
        "--split", split,
        "--device", device,
        "--levels", *levels,
        "--cfg-options",
        f"test_dataloader.dataset.data_root={data_root}",
    ]
    return run_cmd(cmd, dry_run=args.dry_run)


def cmd_infer(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    py = resolve_python(cfg)
    mod = cfg.get("modality", {})
    thr = cfg.get("thresholds", {})
    trn = cfg.get("train", {})
    proj = cfg.get("project", {})
    inf = cfg.get("infer", {})

    use_sonar = bool(mod.get("use_sonar", True))
    fusion_mode = str(mod.get("fusion_mode", "echo_gated_bearing"))
    source = args.source or str(inf.get("source", ""))

    if use_sonar and fusion_mode in ("echo_gated_bearing", "cross_attn", "temporal_track", "decision_frame"):
        raise NotImplementedError(
            f"Live dual-stream `infer` for use_sonar=True & fusion_mode={fusion_mode!r} "
            "is not wired yet: existing `tools/infer_node.py` only ingests a single optical "
            "video/camera stream with Ultralytics `.pt` weights. Missing pieces: "
            "(1) synchronized sonar+camera live frame reader (e.g. ROS2/UDP/paired folder), "
            "(2) dual-stream TwoStreamYOLOX + TemporalFusionTracker online loop, "
            "(3) dual-view overlay renderer. Set `modality.use_sonar: false` to run optical live infer."
        )

    if not source:
        raise ValueError("Missing inference source: set `infer.source` in run.yaml or pass --source.")
    weights = resolve_repo_path(args.checkpoint or mod.get("single_optical_weights", ""))
    cmd = [
        py,
        str(REPO_ROOT / "tools/infer_node.py"),
        "--weights", weights,
        "--source", source,
        "--conf", str(thr.get("conf", 0.30)),
        "--imgsz", str(trn.get("imgsz", 640)),
        "--device", str(proj.get("device", "0")),
        "--max-frames", str(inf.get("max_frames", 0)),
    ]
    if inf.get("overlay", True):
        cmd.append("--overlay")
    if inf.get("log_jsonl"):
        cmd.extend(["--log-jsonl", resolve_repo_path(str(inf["log_jsonl"]))])
    if inf.get("summary_json"):
        cmd.extend(["--summary-json", resolve_repo_path(str(inf["summary_json"]))])
    return run_cmd(cmd, dry_run=args.dry_run)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="run.py",
        description="水下检测与声光融合统一流程入口（薄包壳：读取 pipeline/run.yaml，调用现有 tools/ 脚本）",
    )
    ap.add_argument(
        "-c", "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"外置流程配置文件路径（默认：{DEFAULT_CONFIG}）",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="只打印即将执行的底层命令，不实际运行训练/评测/推理",
    )

    sub = ap.add_subparsers(dest="command", required=True, help="可执行子命令")

    p_train = sub.add_parser("train", help="按 run.yaml 启动训练（声光双流调用 tools/train.py，纯光学调用 tools/run_5class_pipeline.sh）")
    p_train.add_argument("--work-dir", default=None, help="覆盖 run.yaml 中的 project.work_dir")
    p_train.add_argument("--seed", type=int, default=None, help="覆盖 run.yaml 中的 project.seed")

    p_eval = sub.add_parser("eval", help="按 run.yaml 启动离线评测（声光双流调用 tools/test.py，时序跟踪调用 tools/eval_temporal_fusion_tracking.py）")
    p_eval.add_argument("--checkpoint", default=None, help="覆盖 run.yaml 中的 modality.checkpoint")
    p_eval.add_argument("--out-dir", default=None, help="评测结果落盘目录")
    p_eval.add_argument("--split", default=None, help="评测切分名（默认读 data.val_split；禁止误评封存测试集）")
    p_eval.add_argument("--allow-sealed-test", action="store_true", help="显式解锁评测封存测试集（默认禁止）")

    p_infer = sub.add_parser("infer", help="按 run.yaml 启动推理/实时叠框（纯光学调用 tools/infer_node.py；双流在线推理待接入硬件同步流）")
    p_infer.add_argument("--source", default=None, help="覆盖 run.yaml 中的 infer.source（视频/目录/摄像头编号）")
    p_infer.add_argument("--checkpoint", default=None, help="覆盖模型权重路径")

    return ap


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_yaml_config(args.config)

    dispatch = {
        "train": cmd_train,
        "eval": cmd_eval,
        "infer": cmd_infer,
    }
    return dispatch[args.command](cfg, args)


if __name__ == "__main__":
    raise SystemExit(main())
