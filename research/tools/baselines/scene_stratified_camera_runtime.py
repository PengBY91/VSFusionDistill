"""Learning rate and scene-level summaries for the 1995/249 camera baseline."""

import json
import math
from pathlib import Path

from mmengine.hooks import Hook
from mmengine.registry import HOOKS


@HOOKS.register_module()
class SceneStratifiedLearningRateHook(Hook):
    priority = 5

    def __init__(self, total_updates, completion_updates=None):
        self.total_updates = total_updates
        self.completion_updates = total_updates if completion_updates is None else completion_updates
        assert 0 < self.completion_updates <= self.total_updates

    def value(self, step):
        assert 0 <= step < self.total_updates
        return .0000625 + (.00125 - .0000625) * (
            1 + math.cos(math.pi * step / (self.total_updates - 1))
        ) / 2

    def before_train_iter(self, runner, batch_idx, data_batch=None):
        for group in runner.optim_wrapper.optimizer.param_groups:
            group["lr"] = self.value(runner.iter)

    def after_train(self, runner):
        assert runner.iter == self.completion_updates
        expected_lr = self.value(self.completion_updates - 1)
        assert all(abs(g["lr"] - expected_lr) < 1e-14
                   for g in runner.optim_wrapper.optimizer.param_groups)


def scene_summary(metric_dir, coco_path):
    metrics = json.loads((metric_dir / "metrics.json").read_bytes())
    coco = json.loads(Path(coco_path).read_bytes())
    scene_recordings = {}
    for row in coco["images"]:
        scene = row["scene_id"]
        assert scene_recordings.setdefault(scene, row["recording"]) == row["recording"]
    assert len(scene_recordings) == len(set(scene_recordings.values()))
    by_scene = {
        scene: {"recording": rec, **metrics["per_recording"][rec]}
        for scene, rec in sorted(scene_recordings.items())
    }
    weakest = min(by_scene, key=lambda scene: by_scene[scene]["metrics"]["mAP"])
    result = {"per_scene": by_scene, "lowest_AP_scene": weakest,
              "lowest_AP": by_scene[weakest]["metrics"]["mAP"]}
    (metric_dir / "scene-metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


@HOOKS.register_module()
class SceneStratifiedValSummaryHook(Hook):
    priority = 85

    def __init__(self, data_root, interval=10):
        self.coco = Path(data_root) / "camera-val-coco.json"
        self.interval = interval

    def after_train_epoch(self, runner):
        epoch = runner.epoch + 1
        if epoch % self.interval == 0:
            path = Path(runner.work_dir) / f"monitor_val_actual_raw_epoch{epoch:03d}"
            report = scene_summary(path, self.coco)
            runner.logger.info("Val weakest scene %s AP %.4f",
                               report["lowest_AP_scene"], report["lowest_AP"])
