"""Preflight or train B (kd-clear) using the frozen A and camera-M configurations."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import random
import sys

from prepare_scene_baselines import CLASSES, dump, sha
from run_compact_sonar_s_student import CKPT_SHA

ROOT = Path(__file__).resolve().parents[2]
A = ROOT / "runs/sonar_s_baseline_4787"
M = ROOT / "runs/cmhd50_camera_grenade_paired_4787"
TEACHER = M / "5090/train/raw_epoch_50.pth"
TEACHER_SHA = "36b763e7a51d9c9006cc607b601f80c69e59e7b8ba7a0a66cf9efcaf9dc8feea"
COUNTS = {"train": 4787, "val": 445}
STEPS = 599
EPOCHS = 50
BLUR_RUN = "kd-camera-blur"
CMOLD_RUN = "cmold-topk-4787"
CMOLD_MIN_OBJECTNESS = 0.10


def read(path):
    return json.loads(path.read_bytes())


def verify_data(sonar, camera):
    """Check all sonar Train/Val and camera Train files against the existing freezes."""
    identity = {}
    for side, directory, roles, source in (
            ("sonar", sonar, COUNTS, A / "data"),
            ("camera", camera, {"train": COUNTS["train"]}, M / "data")):
        index = directory / "files-sha256.json"
        digest = sha(index)
        assert digest == read(source / "dataset-freeze.json")["dataset_sha256"], side
        hashes = read(index)
        identity[side] = digest
        for role, count in roles.items():
            prefix = f"{side}-{role}"
            for suffix in ("dataset", "coco"):
                name = f"{prefix}-{suffix}.json"
                assert sha(directory / name) == hashes[name], name
            rows = read(directory / f"{prefix}-dataset.json")
            coco = read(directory / f"{prefix}-coco.json")
            assert len({r["sample_id"] for r in rows}) == len(rows) == count
            assert len(coco["images"]) == len(coco["annotations"]) == count
            assert [(c["id"], c["name"]) for c in coco["categories"]] == list(enumerate(CLASSES, 1))
            for row in rows:
                key = row[f"fp_{side}"]
                path = (directory / key).resolve()
                assert path.is_relative_to(directory) and sha(path) == hashes[key], key
    def members(directory, side):
        return {row["sample_id"]: (row["recording"], row[f"labels_{side}"])
                for row in read(directory / f"{side}-train-dataset.json")}

    assert members(sonar, "sonar") == members(camera, "camera")
    return identity


def probe_blur(runner, kd, output):
    """Select the strongest registered view with sufficient teacher target coverage."""
    from collections import defaultdict
    from statistics import mean
    import numpy as np
    import torch
    from mmengine.dataset import pseudo_collate
    from rank_kd_runtime import camera_view

    dataset = runner.train_dataloader.dataset
    by_class = defaultdict(list)
    for i, row in enumerate(dataset.data_list):
        by_class[row["labels_sonar"][0]].append(i)
    rng = random.Random(0)
    indices = [i for label in sorted(by_class) for i in rng.sample(by_class[label], 48)]
    cases = ("clear", "blur2", "blur4", "dark050")
    rows = []
    for offset in range(0, len(indices), 8):
        batch = pseudo_collate([dataset[i] for i in indices[offset:offset+8]])
        raw = batch["teacher_batch"]
        ids = batch["sample_id"]
        labels = [int(s.gt_instances.labels[0]) for s in raw["data_samples_camera"]]
        dark = []
        for image, sample in zip(raw["img_camera"], raw["data_samples_camera"]):
            h, w = sample.img_shape
            view = image.copy()
            view[:, :h, :w] = (image[:, :h, :w].astype(np.float32) * 0.5).astype(image.dtype)
            dark.append(view)
        variants = {
            "clear": raw,
            "blur2": camera_view(raw, [2] * len(ids)),
            "blur4": camera_view(raw, [4] * len(ids)),
            "dark050": {**raw, "img_camera": dark},
        }
        views = {}
        for name, view in variants.items():
            (_, logits), diag = kd.teacher_forward(view, ids, diagnostic=True)
            probabilities = (logits / 2).softmax(-1).cpu()
            assert torch.isfinite(probabilities).all()
            for i, label in enumerate(labels):
                diag[i].update(correct_class_probability=float(probabilities[i, label]),
                               top_class=int(probabilities[i].argmax()))
            views[name] = diag
        rows.extend(dict(sample_id=sid, label=labels[i], **{name: views[name][i] for name in cases})
                    for i, sid in enumerate(ids))

    def summarize(subset, name):
        return dict(count=len(subset), hits=sum(row[name]["iou"] >= 0.5 for row in subset),
                    class_flips=sum(row[name]["top_class"] != row["clear"]["top_class"] for row in subset),
                    mean_true_class_probability=mean(row[name]["correct_class_probability"] for row in subset),
                    mean_objectness=mean(row[name]["objectness"] for row in subset))

    metrics = {name: summarize(rows, name) for name in cases}
    selected = next((sigma for sigma in (4, 2)
                     if metrics[f"blur{sigma}"]["hits"] / len(rows) >= 0.60), None)
    return dict(count=len(rows), iou_threshold=0.5, minimum_blur_hit_rate=0.60, selected_sigma=selected,
                pooled=metrics, per_class={CLASSES[label]: {
                    name: summarize([row for row in rows if row["label"] == label], name)
                    for name in cases} for label in sorted(by_class)}, indices=indices, rows=rows)


def preflight(runner, kd, val_spec, checkpoint, out):
    from copy import deepcopy
    from types import SimpleNamespace
    import torch
    import torch.nn.functional as F
    from mmengine.dataset import pseudo_collate
    from mmengine.runner import Runner
    from rank_kd_runtime import blur_decision, camera_view, responses, select_confident, select_first
    from scene_baseline_runtime import equal_state

    model = runner.model
    model.init_weights()
    pretrained = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    for part in ("backbone", "neck"):
        assert all(torch.equal(value.cpu(), pretrained[f"{part}.{key}"])
                   for key, value in getattr(model, f"sonar_{part}").state_dict().items())
    dl = runner.train_dataloader
    batches = list(dl.batch_sampler)
    tail = COUNTS["train"] % 8
    assert [len(batch) for batch in batches] == [8] * (STEPS - 1) + [tail or 8]
    assert sorted(i for batch in batches for i in batch) == list(range(COUNTS["train"]))
    a_spec = deepcopy(val_spec)
    a_spec["dataset"]["ann_file"] = runner.cfg.train_dataloader.dataset.ann_file
    a_spec["sampler"]["shuffle"] = True
    a_loader = Runner.build_dataloader(a_spec, seed=0)
    assert batches == list(a_loader.batch_sampler)
    teacher_before = {key: value.detach().cpu().clone() for key, value in kd.teacher.state_dict().items()}
    student_before = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    first_last = {}
    model.train()
    for name, indices in (("first", batches[0]), ("tail", batches[-1])):
        batch = pseudo_collate([dl.dataset[i] for i in indices])
        original_batch = pseudo_collate([a_loader.dataset[i] for i in indices])
        clear = batch.pop("teacher_batch")
        camera_input = clear
        if kd.blur_sigma:
            sigmas = [kd.blur_sigma if blur_decision(sid, 0) else 0 for sid in batch["sample_id"]]
            camera_input = camera_view(clear, sigmas)
            for before, after, sample, sigma in zip(clear["img_camera"], camera_input["img_camera"],
                                                    clear["data_samples_camera"], sigmas):
                h, w = sample.img_shape
                assert (before[:, h:, :] == after[:, h:, :]).all()
                assert (before[:, :, w:] == after[:, :, w:]).all()
                assert bool((before != after).any()) == bool(sigma)
        target, camera = kd.teacher_forward(camera_input, batch["sample_id"], diagnostic=True)
        for key in ("sample_id", "flip_applied"):
            assert batch[key] == original_batch[key]
        actual = model.data_preprocessor(batch, training=True)
        original = model.data_preprocessor(original_batch, training=True)
        assert torch.equal(actual["inputs"]["sonar"], original["inputs"]["sonar"])
        for s, a in zip(actual["data_samples"]["sonar"], original["data_samples"]["sonar"]):
            assert s.metainfo == a.metainfo
            assert torch.equal(s.gt_instances.bboxes, a.gt_instances.bboxes)
            assert torch.equal(s.gt_instances.labels, a.gt_instances.labels)
        with torch.no_grad():
            reference = model.loss(original["inputs"], original["data_samples"])
        model.load_state_dict(student_before, strict=True)
        det, (student, sonar) = kd.kd_detection(model, model.loss, actual["inputs"],
                                                actual["data_samples"], diagnostic=True)
        for key in det:
            torch.testing.assert_close(det[key], reference[key], rtol=0, atol=0)
        response = responses(student, target)
        p = F.softmax(target[1].double() / 2, dim=-1)
        q = F.softmax(student[1].detach().double() / 2, dim=-1)
        expected = ((p * (p.log() - q.log())).sum(-1).sum() / len(indices)) * 2
        torch.testing.assert_close(response["kd/loss_cls"].double(), expected, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(response["kd/loss_obj"],
                                   (student[0].sigmoid() - target[0].sigmoid()).square().sum()
                                   / (2 * len(indices)))
        branches = (("obj", model.uncoupled_sonar_head.multi_level_conv_obj),
                    ("cls", model.uncoupled_sonar_head.multi_level_conv_cls))
        norms = {}
        for key, layers in branches:
            grads = torch.autograd.grad(response[f"kd/loss_{key}"], tuple(layers.parameters()),
                                        retain_graph=True, allow_unused=True)
            norms[key] = sum(float(g.norm()) for g in grads if g is not None)
            assert 0 < norms[key] < float("inf")
        total, _ = model.parse_losses({**det, **response})
        assert torch.isfinite(total)
        total.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        first_last[name] = dict(indices=indices, loss=float(total.detach()), kd_gradient_norms=norms,
                                kd_losses={k: float(v.detach()) for k, v in response.items()},
                                camera=camera, sonar=sonar)
        model.zero_grad(set_to_none=True)
        model.load_state_dict(student_before, strict=True)
    head = model.uncoupled_sonar_head
    logits = [torch.zeros((1, 1, 2, 2), device="cuda"), *[
        torch.full((1, 1, 1, 1), -1., device="cuda") for _ in range(2)]]
    logits[0][0, 0, 1, 1] = 10
    logits[0][0, 0, 0, 1] = 2
    classes = [x.expand(-1, 3, -1, -1) for x in logits]
    left, _ = select_first(head, (classes, None, logits), [SimpleNamespace(img_shape=(8, 8))])
    right, _ = select_first(head, (classes, None, logits), [SimpleNamespace(img_shape=(8, 16))])
    assert left.item() == 0 and right.item() == 2
    assert any((c["level"], c["row"], c["col"]) != (s["level"], s["row"], s["col"])
               for c, s in zip(first_last["first"]["camera"], first_last["first"]["sonar"]))
    multi_checks = {}
    if kd.minimum_objectness is not None:
        batch = pseudo_collate([dl.dataset[i] for i in batches[0]])
        target = kd.teacher_forward(batch.pop("teacher_batch"), batch["sample_id"])
        actual = model.data_preprocessor(batch, training=True)
        samples = actual["data_samples"]["sonar"]
        captured = []
        handle = head.register_forward_hook(lambda module, args, output: captured.append(output))
        try:
            model.loss(actual["inputs"], actual["data_samples"])
        finally:
            handle.remove()
        classes, boxes, objects = captured[0]
        # Verify K=0 and K>1 even when all fresh student objectness is near its COCO prior.
        zero = select_confident(head, (classes, boxes, [v * 0 - 100 for v in objects]),
                                samples, minimum_objectness=kd.minimum_objectness)
        zero_loss = kd.response_fn(zero, target)
        assert all(zero_loss[key].item() == 0 for key in ("kd/loss_obj", "kd/loss_cls", "kd/mean_pairs"))
        initial = kd.response_fn(kd.select(head, captured[0], samples, False), target)
        shifted = select_confident(head, (classes, boxes, [v + 4 for v in objects]),
                                   samples, minimum_objectness=kd.minimum_objectness)
        observed = kd.response_fn(shifted, target)
        expected_obj, expected_cls = [], []
        counts = torch.minimum(shifted[2], target[2]).tolist()
        assert max(counts) > 1 and torch.isfinite(sum(initial.values()))
        for i, count in enumerate(counts):
            if count == 0:
                expected_obj.append(0)
                expected_cls.append(0)
                continue
            so, sc = (v[i, :count].double() for v in shifted[:2])
            to, tc = (v[i, :count].double() for v in target[:2])
            assert torch.all(so[:-1] >= so[1:]) and torch.all(to[:-1] >= to[1:])
            log_p, log_q = (F.log_softmax(v / 2, dim=-1) for v in (tc, sc))
            expected_obj.append(0.5 * (so.sigmoid() - to.sigmoid()).square().mean().item())
            expected_cls.append(2 * (log_p.exp() * (log_p - log_q)).sum(dim=-1).mean().item())
        norms = {}
        for branch, expected, layers in (("obj", expected_obj, head.multi_level_conv_obj),
                                         ("cls", expected_cls, head.multi_level_conv_cls)):
            loss = observed[f"kd/loss_{branch}"]
            torch.testing.assert_close(loss.double(), loss.new_tensor(
                sum(expected) / len(expected), dtype=torch.float64), atol=1e-6, rtol=1e-6)
            grads = torch.autograd.grad(loss, tuple(layers.parameters()), retain_graph=True)
            norms[branch] = sum(float(g.norm()) for g in grads)
            assert 0 < norms[branch] < float("inf")
        model.load_state_dict(student_before, strict=True)
        multi_checks = dict(candidate_counts_with_shift=counts, checked_zero_matches=True,
                            initial_batch={k: float(v.detach()) for k, v in initial.items()},
                            gradient_norms_with_shift=norms)
        dump(out / "cmold-checks.json", multi_checks)
    kd.diagnose(runner, 0)
    assert equal_state(teacher_before, kd.teacher.state_dict())
    assert all(not p.requires_grad and p.grad is None for p in kd.teacher.parameters())
    assert all(not m.training for m in kd.teacher.modules())

    from aodet.cuda_compat import install_nms_cpu_fallback
    install_nms_cpu_fallback()
    valid = Runner.build_dataloader(val_spec, seed=0)
    assert len(valid.dataset) == COUNTS['val']
    batch = pseudo_collate([valid.dataset[i] for i in range(8)])
    assert all(image is None for image in batch["img_camera"])
    model.eval()
    with torch.no_grad():
        predictions = model.test_step(batch)["sonar_uncoupled"]
    assert len(predictions) == 8 and all(torch.isfinite(s.pred_instances.bboxes).all()
                                        and torch.isfinite(s.pred_instances.scores).all() for s in predictions)
    dump(out / "batch-checks.json", first_last)
    return dict(same_a_sampler_order=True, exact_a_detection_losses=True, strict_coco_backbone_neck=True,
                teacher_parameters_and_bn_unchanged=True, sonar_only_inference=True,
                correct_kl_and_batch_mean=True, padding_mask_and_cross_position=True,
                cmold=multi_checks, peak_cuda_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1))


def run(args):
    sys.path.insert(0, str(args.repo))
    import torch
    from copy import deepcopy
    from mmengine.config import Config
    from mmengine.runner import Runner
    from mmengine.utils import import_modules_from_strings
    from mmdet.registry import MODELS
    from mmdet.utils import register_all_modules
    from aodet.torch_load_compat import trusted_torch_load

    torch.set_num_threads(8)
    assert torch.cuda.is_available()
    assert sha(args.checkpoint) == CKPT_SHA
    assert sha(args.teacher) == TEACHER_SHA
    data = verify_data(args.sonar_data, args.camera_data)
    base_cfg = A / "train/resolved_config.py"
    teacher_cfg = M / "5090/train/resolved_config.py"
    cfg = Config.fromfile(str(base_cfg))
    tcfg = Config.fromfile(str(teacher_cfg))
    assert cfg.model.test_cfg == tcfg.model.test_cfg
    assert cfg.model.data_preprocessor == tcfg.model.data_preprocessor
    assert cfg.randomness.seed == 0 and cfg.train_dataloader.batch_size == 8
    assert cfg.train_cfg.max_epochs == EPOCHS and cfg.optim_wrapper.type == "OptimWrapper"
    assert cfg.model.camera_head is None and cfg.model.uncoupled_sonar_head.num_classes == 3
    val_spec = deepcopy(cfg.train_dataloader.to_dict())
    val_spec["dataset"]["ann_file"] = str(args.sonar_data / "sonar-val-dataset.json")
    val_spec["sampler"]["shuffle"] = False
    camera_spec = tcfg.train_dataloader.dataset.to_dict()
    del camera_spec["type"]
    camera_spec["ann_file"] = str(args.camera_data / "camera-train-dataset.json")
    cfg.train_dataloader.dataset.update(type="RankKDTrainDataset", camera_dataset=camera_spec,
                                       ann_file=str(args.sonar_data / "sonar-train-dataset.json"))
    for part in ("sonar_backbone", "sonar_neck"):
        cfg.model[part].init_cfg.checkpoint = str(args.checkpoint)
    monitor = next(h for h in cfg.custom_hooks if h.type == "WeakCoverageSonarValHook")
    monitor.clear()
    monitor.update(type="RankKDSonarValHook", data_root=str(args.sonar_data), val_spec=val_spec)
    cfg.optim_wrapper.clip_grad.error_if_nonfinite = True
    cfg.custom_imports.imports.append("rank_kd_runtime")
    cfg.experiment_name = CMOLD_RUN if args.cmold_topk else BLUR_RUN if args.blur_sigma else "kd-clear"
    cfg.known_deviations.update(distillation="camera YOLOX-M global Top-1, T=2, weights=0.5/0.5",
                                primary_weights="epoch50 actual raw")
    cfg.rank_kd = dict(teacher_sha256=TEACHER_SHA, teacher_checkpoint=str(args.teacher),
                       teacher_config=str(teacher_cfg), teacher_dataset=camera_spec, sample_seed=0)
    if args.cmold_topk:
        cfg.known_deviations.distillation = "CMOLD variable K, T=2, weights=0.5/0.5"
        cfg.rank_kd.update(minimum_objectness=CMOLD_MIN_OBJECTNESS,
                           reduction="mean per pair, then batch mean", empty_pair="zero KD")
    if args.blur_sigma:
        cfg.rank_kd.update(augmentation="camera-only Gaussian blur", blur_sigma=args.blur_sigma,
                           blur_probability=0.5, augmentation_seed=0)
    cfg.work_dir = str(args.output)
    args.output.mkdir(parents=True)
    cfg.dump(str(args.output / "resolved_config.py"))
    implementation = {p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    source = {p.relative_to(args.repo).as_posix(): sha(p)
              for p in sorted((args.repo / "aodet").rglob("*.py"))}
    config = cfg.to_dict()
    del config["work_dir"]
    proof = dict(student_config=sha(base_cfg), teacher_config=sha(teacher_cfg), sonar_camera_data=data,
                 initialization_sha256=CKPT_SHA, teacher_sha256=TEACHER_SHA,
                 torch=torch.__version__, gpu=torch.cuda.get_device_name(0), cfg=config,
                 implementation_sha256=implementation, source_sha256=source)
    digest = hashlib.sha256(json.dumps(proof, sort_keys=True, default=str).encode()).hexdigest()
    dump(args.output / "inputs.json", proof)
    status = dict(status="configured", name=cfg.experiment_name, run_sha256=digest, gpu=proof["gpu"],
                  counts=COUNTS, epochs=EPOCHS, steps_per_epoch=STEPS, total_updates=STEPS * EPOCHS,
                  distillation=True, augmentation=(f"相机高斯模糊 σ={args.blur_sigma}，p=0.5"
                                                  if args.blur_sigma else "无"),
                  initialization_sha256=CKPT_SHA, dataset_sha256=data["sonar"],
                  checkpoint_selection="第 50 轮 actual raw")
    status_path = args.output / "status.json"
    dump(status_path, status)
    try:
        if args.stage == "train":
            ready = read(args.output.parent / "preflight/status.json")
            assert ready["status"] == "preflight_passed" and ready["run_sha256"] == digest
        register_all_modules()
        import_modules_from_strings(**cfg.custom_imports)
        from rank_kd_runtime import RankKDHook, cmold_responses, responses
        from scene_baseline_runtime import identified_state

        with trusted_torch_load():
            runner = Runner.from_cfg(cfg)
            assert len(runner.train_dataloader) == STEPS
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                teacher = MODELS.build(tcfg.model)
                saved = torch.load(args.teacher, map_location="cpu", weights_only=True)
                identity = saved["workflow_weight_identity"]
                assert identity["kind"] == "raw" and identity["epoch"] == 50
                assert identity["verified_against_live_models"]
                assert identity["parent_sha256"] == read(M / "5090/train/status.json")["checkpoint_sha256"]
                teacher.load_state_dict(saved["state_dict"], strict=True)
                teacher.cuda().requires_grad_(False).eval()
                del saved
            kd = RankKDHook(
                teacher, random.Random(0).sample(range(COUNTS["train"]), 32), args.blur_sigma,
                response_fn=cmold_responses if args.cmold_topk else responses,
                minimum_objectness=CMOLD_MIN_OBJECTNESS if args.cmold_topk else None)
            if args.stage == "probe":
                report = probe_blur(runner, kd, args.output)
                dump(args.output / "blur-strengths.json", report)
                status.update(status="probe_passed" if report["selected_sigma"] else "probe_failed",
                              selected_sigma=report["selected_sigma"])
            elif args.stage == "preflight":
                if args.blur_sigma:
                    probe = read(args.output.parent / "probe/blur-strengths.json")
                    assert args.blur_sigma == probe["selected_sigma"]
                status.update(status="preflight_passed",
                              checks=preflight(runner, kd, val_spec, args.checkpoint, args.output))
            else:
                runner.register_hook(kd)
                status.update(status="training", training_started_at=datetime.now(timezone.utc).isoformat())
                dump(status_path, status)
                runner.train()
                final = args.output / "epoch_50.pth"
                saved = torch.load(final, map_location="cpu", weights_only=False)
                assert (saved["meta"]["epoch"], saved["meta"]["iter"]) == (EPOCHS, STEPS * EPOCHS)
                raw = args.output / "raw_epoch_50.pth"
                torch.save(dict(state_dict=identified_state(saved, "raw"), workflow_weight_identity=dict(
                    kind="raw", epoch=50, parent_sha256=sha(final), verified_against_live_models=True)), raw)
                val = read(args.output / "monitor_val_actual_raw_epoch050/metrics.json")
                assert val["counts"]["images"] == 445
                if not args.blur_sigma and not args.cmold_topk:
                    a = read(A / "train/monitor_val_actual_raw_epoch050/metrics.json")
                    delta = {k: (val["pooled"][k] - a["pooled"][k]) * 100
                             for k in ("mAP", "AP50", "AP75", "AR1", "AR100")}
                    dump(args.output / "comparison.json", dict(a=a["pooled"], b=val["pooled"], delta_pp=delta))
                    status["delta_pp"] = delta
                status.update(status="completed", raw_sha256=sha(raw), val_pooled=val["pooled"],
                              completed_at=datetime.now(timezone.utc).isoformat())
    except BaseException as exc:
        status.update(status="failed", error=repr(exc))
        raise
    finally:
        dump(status_path, status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("probe", "preflight", "train"))
    method = parser.add_mutually_exclusive_group()
    method.add_argument("--blur-sigma", type=int, choices=(2, 4), default=0)
    method.add_argument("--cmold-topk", action="store_true")
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sonar-data", type=Path, default=A / "data")
    parser.add_argument("--camera-data", type=Path, default=M / "data")
    parser.add_argument("--teacher", type=Path, default=TEACHER)
    args = parser.parse_args()
    if args.cmold_topk and args.stage == "probe":
        parser.error("probe is for the camera blur experiment")
    for key in ("repo", "checkpoint", "output", "sonar_data", "camera_data", "teacher"):
        setattr(args, key, getattr(args, key).resolve())
    run(args)
