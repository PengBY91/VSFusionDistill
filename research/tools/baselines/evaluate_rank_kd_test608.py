"""Evaluate frozen sonar students on the workflow Test608 package."""

import argparse
from copy import deepcopy
from pathlib import Path
import sys

from prepare_scene_baselines import dump, sha
from run_sonar_s_baseline_4787 import read


ROOT = Path(__file__).resolve().parents[2]
A = ROOT / "runs/sonar_s_baseline_4787"
SPLIT = ROOT / "DataSet/paired_scene_coverage_compact/bomb-val-test-swap-4787"
WEIGHT_FILES = ("epoch_50.pth", "raw_epoch_50.pth", "resolved_config.py")
TOPK = "cmold-topk-4787"
RUNS = {
    "kd-clear": ("kd-clear", "kd-clear", "raw_epoch_50.pth", "raw_sha256"),
    "kd-camera-blur": ("kd-camera-blur", "kd-camera-blur", "raw_epoch_50.pth", "raw_sha256"),
    "cmold-control": (f"{TOPK}/a-sonar", "sonar_s_baseline_4787", "epoch_50.pth", "checkpoint_sha256"),
    "cmold-topk": (f"{TOPK}/b-cmold", TOPK, "raw_epoch_50.pth", "raw_sha256"),
}


def evaluate(group, source):
    import torch
    from mmengine.config import Config
    from mmengine.registry import MODELS, init_default_scope
    from mmengine.runner import Runner
    from mmengine.utils import import_modules_from_strings

    sys.path.insert(0, str(source))
    from aodet.cuda_compat import install_nms_cpu_fallback
    from camera_baseline_runtime import evaluate_val
    from scene_baseline_runtime import equal_state, identified_state

    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    path, name, digest_file, digest_field = RUNS[group]
    train = ROOT / "runs" / path / "train"
    output = train.parent / "test608"
    assert not (output / "completion-verification.json").exists()
    status = read(train / "status.json")
    assert status["status"] == "completed" and status["name"] == name
    hashes = {name: sha(train / name) for name in WEIGHT_FILES}
    assert hashes[digest_file] == status[digest_field]

    cfg = Config.fromfile(str(train / "resolved_config.py"), import_custom_modules=False)
    import_modules_from_strings(**cfg.custom_imports)
    init_default_scope(cfg.default_scope)
    a_cfg = Config.fromfile(str(A / "train/resolved_config.py"), import_custom_modules=False)
    models = [deepcopy(item.model) for item in (cfg, a_cfg)]
    for model_config in models:
        for component in ("sonar_backbone", "sonar_neck"):
            del model_config[component].init_cfg.checkpoint
    assert models[0] == models[1]
    assert cfg.model.camera_head is None
    assert cfg.model.test_cfg.score_thr == .01 and cfg.model.test_cfg.max_per_img == 100
    assert cfg.model.test_cfg.nms.iou_threshold == .65
    val_spec = deepcopy(next((hook.val_spec for hook in cfg.custom_hooks
                             if hook.type == "RankKDSonarValHook"), cfg.train_dataloader))
    val_spec.sampler.shuffle = False
    assert val_spec.dataset.pipeline == a_cfg.train_dataloader.dataset.pipeline
    assert val_spec.dataset.type == a_cfg.train_dataloader.dataset.type

    saved = torch.load(train / "epoch_50.pth", map_location="cpu", weights_only=False)
    exported = torch.load(train / "raw_epoch_50.pth", map_location="cpu", weights_only=True)
    identity = exported["workflow_weight_identity"]
    assert (saved["meta"]["epoch"], saved["meta"]["iter"]) == (50, 29950)
    assert identity["kind"] == "raw" and identity["epoch"] == 50
    assert identity["verified_against_live_models"]
    assert identity["parent_sha256"] == hashes["epoch_50.pth"]
    assert equal_state(exported["state_dict"], identified_state(saved, "raw"))
    model = MODELS.build(cfg.model)
    model.load_state_dict(exported["state_dict"], strict=True)
    model.cuda()
    install_nms_cpu_fallback()

    def score(dataset, gt, count, destination):
        spec = deepcopy(val_spec)
        spec.dataset.ann_file = str(dataset)
        spec.num_workers = 0
        spec.persistent_workers = False
        loader = Runner.build_dataloader(spec, seed=0)
        coco = read(gt)
        expected = {image["id"] for image in coco["images"]}
        assert len(loader.dataset) == len(expected) == len(coco["annotations"]) == count
        seen = set()

        class SonarAdapter:
            def eval(self):
                model.eval()

            def test_step(self, batch):
                samples = model.test_step(batch)["sonar_uncoupled"]
                for sample in samples:
                    image_id = sample.metainfo["coco_image_id"]
                    assert image_id in expected and image_id not in seen
                    seen.add(image_id)
                    pred = sample.pred_instances
                    assert len(pred) <= 100
                    assert torch.isfinite(pred.bboxes).all() and torch.isfinite(pred.scores).all()
                    assert ((0 <= pred.labels) & (pred.labels < 3)).all()
                return {"camera": samples}

        result = evaluate_val(SonarAdapter(), loader, gt, destination)
        assert seen == expected
        return result

    val_data = A / "data"
    val_dataset = val_data / "sonar-val-dataset.json"
    val_gt = val_data / "sonar-val-coco.json"
    ledger_path = val_data / "files-sha256.json"
    ledger = read(ledger_path)
    assert sha(ledger_path) == read(val_data / "dataset-freeze.json")["dataset_sha256"]
    val_images = {row["fp_sonar"] for row in read(val_dataset)}
    for name in val_images | {val_dataset.name, val_gt.name}:
        assert sha(val_data / name) == ledger[name], name
    output.mkdir(exist_ok=True)
    val = score(val_dataset, val_gt, 445, output / "val445-check")
    reference = read(train / "monitor_val_actual_raw_epoch050/metrics.json")["pooled"]
    assert status["val_pooled"] == reference
    deltas = {key: val["pooled"][key] - value for key, value in reference.items()}
    assert max(map(abs, deltas.values())) < .001, deltas

    test = A / "test608"
    freeze_path = test / "freeze.json"
    freeze_hash = sha(freeze_path)
    a_proof = read(test / "completion-verification.json")
    assert freeze_hash == a_proof["freeze_sha256"]
    assert sha(test / "metrics.json") == a_proof["metrics_sha256"]
    freeze = read(freeze_path)
    for name, digest in freeze["split_inputs"].items():
        assert sha(SPLIT / name) == digest, name
    for name, digest in freeze["data_sha256"].items():
        assert sha(test / "data" / name) == digest, name
    dump(output / "freeze.json", dict(weights=hashes, a_test608_freeze_sha256=freeze_hash,
                                      a_metrics_sha256=a_proof["metrics_sha256"],
                                      evaluation=freeze["evaluation"]))
    result = score(test / "data/dataset.json", test / "data/coco.json", 608, output)
    assert result["counts"]["images"] == result["counts"]["gt"] == 608
    dump(output / "completion-verification.json", dict(
        gpu=torch.cuda.get_device_name(), torch=torch.__version__, weight_identity=identity,
        strict_weight_load=True, weights_compared_tensor_by_tensor=True, images_evaluated=608,
        val_pooled_deltas=deltas, freeze_sha256=sha(output / "freeze.json"),
        metrics_sha256=sha(output / "metrics.json"), predictions_sha256=sha(output / "predictions.json"),
        script_sha256=sha(Path(__file__))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=RUNS)
    parser.add_argument("--source", required=True, type=Path)
    args = parser.parse_args()
    evaluate(args.group, args.source)
