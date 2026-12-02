"""Prepare and run the sonar-only control on the frozen 4787/445 split."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from prepare_scene_baselines import CLASSES, dump, sha
import run_compact_sonar_s_student as sonar
import run_scene_baseline as scene

ROOT = Path(__file__).resolve().parents[2]
NAME = "sonar_s_baseline_4787"
COUNTS = {"train": 4787, "val": 445}
SOURCES = {
    "train": ROOT / "DataSet/reviews/grenade_paired_camera_expansion/sonar_train_coco.json",
    "val": ROOT / "DataSet/paired_scene_coverage_compact/bomb-val-test-swap-4787/sonar_val_coco.json",
}
EPOCHS = 50
BATCH = 8
STEPS = (COUNTS["train"] + BATCH - 1) // BATCH


def read(path):
    return json.loads(path.read_bytes())


def prepare(data):
    from PIL import Image

    assert not (data / "dataset-freeze.json").exists()
    (data / "sonar").mkdir(parents=True, exist_ok=True)
    hashes = {}
    by_role = {}
    for role, source in SOURCES.items():
        coco = read(source)
        assert [(c["id"], c["name"]) for c in coco["categories"]] == list(enumerate(CLASSES, 1))
        annotations = {a["image_id"]: a for a in coco["annotations"]}
        assert len(coco["images"]) == len(coco["annotations"]) == len(annotations) == COUNTS[role]
        rows = []
        for image in coco["images"]:
            original = (ROOT / image["file_name"]).resolve()
            assert original.is_relative_to(ROOT / "DataSet") and original.suffix.lower() == ".png"
            sample = image["sample"]
            assert Path(sample).name == sample
            relative = f"sonar/{sample}.png"
            assert relative not in hashes
            target = data / relative
            if not target.exists():
                shutil.copyfile(original, target)
            width, height = image["width"], image["height"]
            with Image.open(target) as png:
                assert png.size == (width, height)
                png.load()
            digest = sha(target)
            assert digest == sha(original)
            hashes[relative] = digest
            annotation = annotations[image["id"]]
            x, y, w, h = annotation["bbox"]
            assert 0 <= x < x + w <= width and 0 <= y < y + h <= height
            assert annotation["category_id"] in (1, 2, 3)
            image["file_name"] = relative
            rows.append(dict(sample_id=sample, recording=image["recording"], role=role,
                             scene_id=image.get("scene_id") or image["scene"], width=width, height=height,
                             fp_camera=None, boxes_camera=[], labels_camera=[],
                             fp_sonar=relative, boxes_sonar=[annotation["bbox"]],
                             labels_sonar=[annotation["category_id"] - 1],
                             coco_sonar_image_id=image["id"], source_image_sha256=digest,
                             deg_level="d0", deg_seed=0))
        by_role[role] = rows
        for suffix, payload in (("dataset", rows), ("coco", coco)):
            name = f"sonar-{role}-{suffix}.json"
            dump(data / name, payload)
            hashes[name] = sha(data / name)
    for field in ("sample_id", "recording", "source_image_sha256"):
        assert {r[field] for r in by_role["train"]}.isdisjoint(r[field] for r in by_role["val"]), field
    assert {p.relative_to(data).as_posix() for p in (data / "sonar").iterdir()} == {
        path for path in hashes if path.startswith("sonar/")}
    dump(data / "files-sha256.json", hashes)
    dump(data / "dataset-freeze.json",
         dict(counts=COUNTS, classes=CLASSES, only_sonar_trainval=True,
              source_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in SOURCES.values()},
              dataset_sha256=sha(data / "files-sha256.json")))


def run(stage, data, repo, checkpoint, output):
    assert sha(checkpoint) == sonar.CKPT_SHA
    frozen = read(data / "dataset-freeze.json")
    assert frozen["counts"] == COUNTS and frozen["only_sonar_trainval"]
    assert sha(data / "files-sha256.json") == frozen["dataset_sha256"]
    for name, digest in read(data / "files-sha256.json").items():
        path = (data / name).resolve()
        assert path.is_relative_to(data) and sha(path) == digest, name

    sys.path.insert(0, str(repo))
    import torch
    from mmengine.dataset import pseudo_collate
    from mmengine.runner import Runner
    from mmengine.utils import import_modules_from_strings
    from aodet.torch_load_compat import trusted_torch_load
    from scene_baseline_runtime import identified_state

    assert torch.cuda.is_available()
    torch.set_num_threads(8)
    sonar.DATA, sonar.COUNTS = data, COUNTS
    scene.COUNTS = COUNTS
    args = argparse.Namespace(repo=repo, checkpoint=checkpoint, work_dir=output, data=data, modality="sonar")
    cfg, loader = sonar.configure(args)
    cfg.experiment_name = NAME
    cfg.known_deviations.update(data="sonar 4787 Train / Val445", primary_weights="epoch50 actual raw")
    cfg.max_epochs = cfg.train_cfg.max_epochs = EPOCHS
    cfg.warmup_epochs = cfg.num_last_epochs = 0
    cfg.param_scheduler = []
    cfg.custom_hooks[-1]["expected_count"] = COUNTS["val"]
    cfg.custom_hooks.append(dict(type="SceneStratifiedLearningRateHook", total_updates=STEPS * EPOCHS))
    cfg.custom_imports.imports.append("scene_stratified_camera_runtime")
    import_modules_from_strings(**cfg.custom_imports)
    semantic_config = cfg.to_dict()
    del semantic_config["work_dir"]
    output.mkdir(parents=True)
    cfg.dump(str(output / "resolved_config.py"))
    identity = dict(dataset_sha256=frozen["dataset_sha256"], freeze_sha256=sha(data / "dataset-freeze.json"),
                    initialization_sha256=sha(checkpoint), config=semantic_config,
                    implementation_sha256={p.name: sha(p) for p in Path(__file__).parent.glob("*.py")})
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()
    meta = dict(status="configured", stage=stage, name=NAME, gpu=torch.cuda.get_device_name(0),
                run_sha256=digest, epochs=EPOCHS, counts=COUNTS, total_updates=STEPS * EPOCHS)
    status_path = output / "status.json"
    dump(status_path, meta)
    try:
        with trusted_torch_load():
            runner = Runner.from_cfg(cfg)
            dl = runner.train_dataloader
            assert len(dl.dataset) == COUNTS["train"] and len(dl) == STEPS
            if stage == "preflight":
                checks = scene.preflight(runner, loader, args, checkpoint, output)
                batches = list(dl.batch_sampler)
                assert [len(batch) for batch in batches] == [BATCH] * (STEPS - 1) + [3]
                assert sorted(i for batch in batches for i in batch) == list(range(COUNTS["train"]))
                runner.model.train()
                batch = pseudo_collate([dl.dataset[i] for i in batches[-1]])
                packed = runner.model.data_preprocessor(batch, training=True)
                assert packed["inputs"]["camera"] is None
                assert tuple(packed["inputs"]["sonar"].shape) == (3, 3, 640, 640)
                loss, _ = runner.model.parse_losses(runner.model(**packed, mode="loss"))
                assert torch.isfinite(loss)
                loss.backward()
                gradients = [p.grad for p in runner.model.parameters() if p.grad is not None]
                assert gradients and all(torch.isfinite(grad).all() for grad in gradients)
                meta.update(status="preflight_passed", checks=checks, tail_loss=float(loss.detach()))
            else:
                ready = read(output.parent / "preflight/status.json")
                assert ready["status"] == "preflight_passed" and ready["run_sha256"] == digest
                meta.update(status="training", training_started_at=datetime.now(timezone.utc).isoformat())
                dump(status_path, meta)
                runner.train()
                checkpoint_path = output / f"epoch_{EPOCHS}.pth"
                saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
                assert saved["meta"]["epoch"] == EPOCHS and saved["meta"]["iter"] == STEPS * EPOCHS
                checksum = sha(checkpoint_path)
                for kind in ("raw", "ema"):
                    torch.save(dict(state_dict=identified_state(saved, kind), workflow_weight_identity=dict(
                        kind=kind, epoch=EPOCHS, parent_sha256=checksum, verified_against_live_models=True)),
                        output / f"{kind}_epoch_{EPOCHS}.pth")
                val = output / f"monitor_val_actual_raw_epoch{EPOCHS:03d}"
                metrics = read(val / "metrics.json")
                assert sum(record["images"] for record in metrics["per_recording"].values()) == COUNTS["val"]
                meta.update(status="completed", checkpoint_sha256=checksum, val_pooled=metrics["pooled"],
                            completed_at=datetime.now(timezone.utc).isoformat())
    except BaseException as exc:
        meta.update(status="failed", error=repr(exc))
        raise
    finally:
        dump(status_path, meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "preflight", "train", "launch"])
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.data.resolve())
        return
    if not all((args.repo, args.checkpoint, args.output)):
        parser.error("--repo, --checkpoint and --output are required for GPU work")
    if args.stage == "launch":
        for stage in ("preflight", "train"):
            with (args.output / f"{stage}.log").open("x", encoding="utf-8") as log:
                subprocess.run([sys.executable, "-B", "-u", __file__, stage, "--data", str(args.data),
                                "--repo", str(args.repo), "--checkpoint", str(args.checkpoint),
                                "--output", str(args.output / stage)],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
    else:
        run(args.stage, args.data.resolve(), args.repo.resolve(), args.checkpoint.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
