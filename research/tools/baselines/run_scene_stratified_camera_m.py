"""Freeze and train the scene-stratified camera-only YOLOX-M baselines."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from prepare_scene_baselines import CLASSES, dump, sha


PRIMARY = "cmhd50_camera_scene_stratified"
EXPANDED = "cmhd50_camera_flyby_expanded"
GRENADE = "cmhd50_camera_grenade_sweep_fill"
GRENADE_RECORDINGS = "cmhd50_camera_grenade_recordings_4661"
GRENADE_PAIRED = "cmhd50_camera_grenade_paired_4787"
CAMERA_SCALE = "camera_scale_4787"
RUN_COUNTS = {GRENADE_RECORDINGS: {"train": 4661, "val": 535},
              CAMERA_SCALE: {"train": 4787, "val": 445},
              GRENADE_PAIRED: {"train": 4787, "val": 535}, PRIMARY: {"train": 1995, "val": 249},
              EXPANDED: {"train": 3282, "val": 583},
              GRENADE: {"train": 4490, "val": 535}}
BATCH = 8
EPOCHS = 50
INITIALIZATION = "eaab1cad97fa5f3b404db01e75e7cd7931b6d81a21b4c0fbee7be4eefea11488"


def load(path):
    return json.loads(path.read_bytes())


def status(path, value):
    temp = path.with_suffix(".tmp")
    dump(temp, value)
    temp.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


def prepare(source, output, expanded=False):
    from PIL import Image

    root = source.parent
    name = EXPANDED if expanded else PRIMARY
    counts = RUN_COUNTS[name]
    base = root / "scene-stratified-main" if expanded else source
    frozen = load(base / "verification.json")["output_sha256"]
    manifest_path = base / "manifest.json"
    assert sha(manifest_path) == frozen["manifest.json"]
    source_hashes = {}

    def checked(path, digest):
        actual = sha(path)
        assert actual == digest, path
        source_hashes[path.relative_to(root).as_posix()] = actual
        return path

    inputs = {}
    for role in counts:
        prefix = "full/" if expanded else ""
        inputs[role] = tuple(checked(base / key, frozen[key]) for key in
                             (f"{prefix}camera/coco_{role}.json", f"{prefix}{role}.txt"))
    manifest = {r["sample"]: r for r in load(manifest_path) if r["role"] in counts}
    if expanded:
        ancestor = root / "recording-val-mother-test"
        proof_path = ancestor / "verification.json"
        assert sha(proof_path) == load(base / "verification.json")["prior_verification_sha256"]
        proof = load(proof_path)["export_sha256"]
        original = {r["sample"]: r for r in load(checked(ancestor / "manifest.json", proof["manifest.json"]))}
        added = checked(base / "added-pairs.json", frozen["added-pairs.json"])
        original.update((r["sample"], r) for r in load(added))
        manifest = {}
        for role, (_, role_list) in inputs.items():
            for sample in role_list.read_text().splitlines():
                member = original[sample]
                assert sample not in manifest
                assert member["role"] == role or (
                    member["recording"] == "2023-09-21_110049"
                    and member["role"] == "test" and role == "train")
                manifest[sample] = {**member, "role": role}
        fill = root / "scene-stratified-recording-fill"
        for directory in (fill, source):
            proof = load(directory / "verification.json")["asset_sha256"]
            additions = checked(directory / "added-pairs.json", proof["added-pairs.json"])
            for member in load(additions):
                assert member["role"] == "train" and member["sample"] not in manifest
                manifest[member["sample"]] = member
        proof = load(source / "verification.json")["asset_sha256"]
        inputs["train"] = tuple(checked(source / key, proof[key])
                                for key in ("camera_coco_train.json", "train.txt"))
    assert Counter(r["role"] for r in manifest.values()) == counts
    output.mkdir(parents=True)
    (output / "camera/images").mkdir(parents=True)
    for role, count in counts.items():
        path, role_list = inputs[role]
        coco = load(path)
        assert coco["categories"] == [dict(id=i + 1, name=n) for i, n in enumerate(CLASSES)]
        boxes = {a["image_id"]: a for a in coco["annotations"]}
        assert count == len(coco["images"]) == len(coco["annotations"]) == len(boxes)
        assert [i["sample"] for i in coco["images"]] == role_list.read_text().splitlines()
        rows = []
        for img in coco["images"]:
            sample = img["sample"]
            member = manifest[sample]
            ann = boxes[img["id"]]
            x, y, w, h = ann["bbox"]
            assert member["role"] == role and img["id"] == member["pair_id"]
            assert member["camera_boxes_xyxy"] == [[x, y, x + w, y + h]]
            assert img["recording"] == member["recording"] and CLASSES[ann["category_id"] - 1] == member["category"]
            image = (root / img["file_name"]).resolve()
            assert image.is_relative_to(root) and image.is_file()
            assert sha(image) == member["camera_image_sha256"]
            with Image.open(image) as decoded:
                decoded.load()
                assert decoded.size == (640, 360) and decoded.mode == "RGB"
            relative = f"camera/images/{sample}.jpg"
            shutil.copyfile(image, output / relative)
            assert sha(output / relative) == member["camera_image_sha256"]
            img.update(file_name=relative, scene_id=member["scene_id"])
            rows.append(dict(sample_id=sample, recording=member["recording"],
                             group_id=member["registered_group_id"], scene_id=member["scene_id"],
                             gopro_mother=member["gopro_mother"], role=role, width=640, height=360,
                             fp_camera=relative, fp_sonar=None, boxes_camera=[ann["bbox"]],
                             labels_camera=[ann["category_id"] - 1], boxes_sonar=[], labels_sonar=[],
                             coco_camera_image_id=img["id"], deg_level="d0", deg_seed=0,
                             source_image_sha256=member["camera_image_sha256"]))
        dump(output / f"camera-{role}-dataset.json", rows)
        dump(output / f"camera-{role}-coco.json", coco)
    files = {path.relative_to(output).as_posix(): sha(path)
             for path in sorted(output.rglob("*")) if path.is_file()}
    dump(output / "files-sha256.json", files)
    dump(output / "dataset-freeze.json", dict(
        run=name, counts=counts, dataset_sha256=sha(output / "files-sha256.json"),
        source_manifest_sha256=sha(manifest_path), source_files=source_hashes,
        classes=CLASSES, test_included=False, sonar_included=False,
        created_at=now(),
    ))
    verify_data(output)


def verify_data(data):
    freeze = load(data / "dataset-freeze.json")
    counts = RUN_COUNTS[freeze["run"]]
    assert freeze["counts"] == counts and freeze["classes"] == CLASSES
    assert not freeze["test_included"] and not freeze["sonar_included"]
    file_list = data / "files-sha256.json"
    assert sha(file_list) == freeze["dataset_sha256"]
    files = load(file_list)
    assert len(files) == sum(counts.values()) + 4
    for name, digest in files.items():
        path = (data / name).resolve()
        assert path.is_relative_to(data) and sha(path) == digest
    owners = {}
    for role, count in counts.items():
        rows = load(data / f"camera-{role}-dataset.json")
        assert len(rows) == len({r["sample_id"] for r in rows}) == count
        compact = freeze["run"] in (GRENADE, GRENADE_RECORDINGS, GRENADE_PAIRED, CAMERA_SCALE)
        compact_train_recordings = 39 if freeze["run"] in (GRENADE_RECORDINGS, GRENADE_PAIRED, CAMERA_SCALE) else 35
        assert len({r["recording"] for r in rows}) == (
            {"train": compact_train_recordings, "val": 4} if compact else {"train": 24, "val": 6})[role]
        assert len({r["scene_id"] for r in rows}) == {"train": 8, "val": 4 if compact else 6}[role]
        for row in rows:
            assert row["role"] == role and row["fp_sonar"] is None
            assert files[row["fp_camera"]] == row["source_image_sha256"]
            fields = ("sample_id", "recording", "source_image_sha256")
            if freeze["run"] != CAMERA_SCALE:
                fields += ("group_id",)
            for field in fields:
                assert owners.setdefault((field, row[field]), role) == role
    return freeze


def run(stage, data, repo, checkpoint, output, *, size="M", initialization=INITIALIZATION):
    assert not output.exists()
    assert sha(checkpoint) == initialization
    frozen = verify_data(data)
    name, counts = frozen["run"], frozen["counts"]
    if name == CAMERA_SCALE:
        assert size in ("S", "L")
        name = f"{name}_{size.lower()}"
    else:
        assert size == "M"
    full_batches, tail_batch = divmod(counts["train"], BATCH)
    steps = full_batches + bool(tail_batch)
    updates = steps * EPOCHS
    sys.path.insert(0, str(repo))
    import torch
    from mmengine.dataset import pseudo_collate
    from mmengine.runner import Runner
    import aodet.datasets
    import aodet.engine
    import aodet.models
    import camera_baseline_runtime
    import weak_coverage_teacher_runtime
    from aodet.torch_load_compat import trusted_torch_load
    import run_cmhd50_camera_m_teacher_lrfix as recipe
    import run_scene_baseline as baseline
    from scene_baseline_runtime import identified_state
    from scene_stratified_camera_runtime import SceneStratifiedLearningRateHook, scene_summary

    assert torch.cuda.is_available()
    torch.set_num_threads(8)
    recipe.DATA, recipe.COUNTS = data, counts
    baseline.COUNTS = counts
    args = argparse.Namespace(repo=repo, checkpoint=checkpoint, work_dir=output, data=data, modality="camera")
    cfg, loader = recipe.configure(args)
    if size in ("S", "L"):
        depth, width, channels, blocks = (.33, .5, 128, 1) if size == "S" else (1., 1., 256, 3)
        cfg.model.camera_backbone.update(deepen_factor=depth, widen_factor=width)
        cfg.model.camera_neck.update(in_channels=[channels, channels * 2, channels * 4],
                                     out_channels=channels, num_csp_blocks=blocks)
        cfg.model.camera_head.update(in_channels=channels, feat_channels=channels)
        cfg.known_deviations.initialization = f"fresh COCO-{size} backbone/neck; random 3-class head"
    cfg.experiment_name = name
    cfg.known_deviations.data = f"{name}: camera-only {counts['train']} train / {counts['val']} val"
    for hook in cfg.custom_hooks:
        if hook["type"] == "WeakCoverageTeacherValHook":
            hook["expected_count"] = counts["val"]
        if hook["type"] == "CMHD50LearningRateHook":
            hook.update(type="SceneStratifiedLearningRateHook", total_updates=updates)
    cfg.custom_hooks.append(dict(type="SceneStratifiedValSummaryHook", data_root=str(data)))
    cfg.custom_imports.imports.append("scene_stratified_camera_runtime")
    config = cfg.to_dict()
    del config["work_dir"]
    semantic_hash = hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()
    assert cfg.train_cfg.max_epochs == EPOCHS and cfg.val_dataloader is None and cfg.test_dataloader is None
    output.mkdir(parents=True)
    cfg.dump(str(output / "resolved_config.py"))
    meta = dict(name=name, status="configured", stage=stage, configured_at=now(),
                epochs=EPOCHS, batch=BATCH, seed=0, train_images=counts["train"],
                val_images=counts["val"], steps_per_epoch=steps, tail_batch=tail_batch,
                total_updates=updates, gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                data_dir=str(data), shared_source=str(repo), initialization_sha256=initialization,
                dataset_sha256=frozen["dataset_sha256"], freeze_sha256=sha(data / "dataset-freeze.json"),
                configuration_semantics_sha256=semantic_hash, augmentation=False, fresh_coco=True,
                test_content_read=False,
                code_sha256={p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))})
    state = output / "status.json"
    status(state, meta)
    try:
        with trusted_torch_load():
            runner = Runner.from_cfg(cfg)
            dl = runner.train_dataloader
            assert len(dl.dataset) == counts["train"] and len(dl) == steps
            if stage == "preflight":
                checks = baseline.preflight(runner, loader, args, checkpoint, output)
                batches = list(dl.batch_sampler)
                sizes = [BATCH] * full_batches + ([tail_batch] if tail_batch else [])
                assert [len(b) for b in batches] == sizes
                assert sorted(i for batch in batches for i in batch) == list(range(counts["train"]))
                for key, batch in ((f"first_batch{BATCH}", batches[0]),
                                   (f"tail_batch{sizes[-1]}", batches[-1])):
                    inputs = pseudo_collate([dl.dataset[i] for i in batch])
                    runner.model.train()
                    packed = runner.model.data_preprocessor(inputs, training=True)
                    assert packed["inputs"]["sonar"] is None
                    assert tuple(packed["inputs"]["camera"].shape) == (len(batch), 3, 640, 640)
                    loss, _ = runner.model.parse_losses(runner.model(**packed, mode="loss"))
                    assert torch.isfinite(loss)
                    loss.backward()
                    gradients = [p.grad for p in runner.model.parameters() if p.grad is not None]
                    assert gradients and all(torch.isfinite(g).all() for g in gradients)
                    runner.model.zero_grad(set_to_none=True)
                    checks[key] = dict(samples=len(batch), loss=float(loss.detach()), finite_gradients=True)
                lr = SceneStratifiedLearningRateHook(updates)
                assert lr.value(0) == .00125 and lr.value(updates - 1) == .0000625
                checks["learning_rate_endpoints"] = [lr.value(0), lr.value(updates - 1)]
                checks["peak_cuda_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
                checks["peak_cuda_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20, 1)
                meta.update(status="preflight_passed", checks=checks)
            else:
                ready = load(output.parent / "preflight/status.json")
                assert ready["status"] == "preflight_passed"
                for key in ("dataset_sha256", "freeze_sha256", "configuration_semantics_sha256", "code_sha256"):
                    assert meta[key] == ready[key], key
                meta.update(status="training", training_started_at=now())
                status(state, meta)
                runner.train()
                final = output / "epoch_50.pth"
                saved = torch.load(final, map_location="cpu", weights_only=False)
                assert saved["meta"]["epoch"] == EPOCHS and saved["meta"]["iter"] == updates
                digest = sha(final)
                for kind in ("raw", "ema"):
                    torch.save(dict(state_dict=identified_state(saved, kind),
                                    workflow_weight_identity=dict(kind=kind, epoch=EPOCHS,
                                                                  parent_sha256=digest,
                                                                  verified_against_live_models=True)),
                               output / f"{kind}_epoch_50.pth")
                val_dir = output / "monitor_val_actual_raw_epoch050"
                metrics = load(val_dir / "metrics.json")
                scene_metrics = load(val_dir / "scene-metrics.json")
                assert scene_metrics == scene_summary(val_dir, data / "camera-val-coco.json")
                meta.update(status="completed", completed_at=now(), checkpoint_sha256=digest,
                            val_pooled=metrics["pooled"], val_scene_metrics=scene_metrics)
    except BaseException as exc:
        meta.update(status="failed", error=repr(exc), failed_at=now())
        raise
    finally:
        status(state, meta)


def launch(args):
    destination = args.output.resolve()
    assert destination.is_dir()
    state = destination / "launcher-status.json"
    with state.open("x", encoding="utf-8") as f:
        json.dump({"status": "launching", "updated_at": now()}, f)
    try:
        busy = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
        ).strip()
        assert not busy, "GPU has an active compute job"
        for stage in ("preflight", "train"):
            status(state, dict(status=stage, updated_at=now()))
            command = [sys.executable, "-B", "-u", str(Path(__file__).resolve()), stage,
                       "--data", str(args.data), "--repo", str(args.repo),
                       "--checkpoint", str(args.checkpoint), "--output", str(destination / stage)]
            with (destination / f"{stage}.log").open("x", encoding="utf-8") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        status(state, dict(status="completed", updated_at=now()))
    except BaseException as exc:
        status(state, dict(status="failed", updated_at=now(), error=repr(exc)))
        raise


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="mode", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--source", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--expanded", action="store_true")
    for mode in ("launch", "preflight", "train"):
        cmd = sub.add_parser(mode)
        for arg in ("data", "repo", "checkpoint", "output"):
            cmd.add_argument(f"--{arg}", type=Path, required=True)
    options = cli.parse_args()
    if options.mode == "prepare":
        prepare(options.source.resolve(), options.output.resolve(), options.expanded)
    elif options.mode == "launch":
        launch(options)
    else:
        run(options.mode, options.data.resolve(), options.repo.resolve(),
            options.checkpoint.resolve(), options.output.resolve())
