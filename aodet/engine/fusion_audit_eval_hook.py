"""Training audit + periodic D0/Dinf quick evaluation hook for frozen-backbone
echo-gated fusion runs.

Emits three explicit greppable log lines every epoch:
1. [AUDIT_FREEZE]        -- backbone requires_grad=False verification + param counts
2. [AUDIT_MODALITY_DROP] -- actual sampled D0/D2/D4/Dinf & camera_valid=False ratios
3. [AUDIT_ECHO_GATE]     -- actual echo gate active frame ratio & mean/max gate values

And every ``eval_interval`` epochs (after CheckpointHook writes epoch_{e}.pth),
invokes tools/quick_eval_d0_dinf.py on the saved checkpoint to log 900-frame
full-val D0 & Dinf AP50 directly into the progress CSV.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections import Counter
from typing import List, Optional

from mmengine.hooks import Hook
from mmengine.registry import HOOKS


@HOOKS.register_module()
class FusionAuditEvalHook(Hook):
    priority = 95  # runs after CheckpointHook (VERY_LOW = 90)

    def __init__(
        self,
        eval_interval: int = 30,
        csv_paths: Optional[List[str]] = None,
        config_path: Optional[str] = None,
        levels: Optional[List[str]] = None,
    ):
        self.eval_interval = int(eval_interval)
        self.csv_paths = list(csv_paths or [])
        self.config_path = config_path
        self.levels = list(levels or ["d0", "dinf"])
        self._reset_epoch_counters()

    def _reset_epoch_counters(self):
        self._deg_counts = Counter()
        self._total_samples = 0
        self._cam_invalid_samples = 0
        self._gate_batches = 0
        self._gate_total_frames = 0
        self._gate_active_frames = 0
        self._gate_active_cam_frames = 0
        self._gate_mean_sum = 0.0
        self._gate_max_sum = 0.0

    def _unwrap_model(self, runner):
        model = runner.model
        return model.module if hasattr(model, "module") else model

    def _log_freeze_audit(self, runner, tag_epoch: int):
        model = self._unwrap_model(runner)
        frozen_names = [
            "sonar_backbone",
            "sonar_neck",
            "camera_backbone",
            "camera_neck",
            "uncoupled_sonar_head",
            "camera_head",
        ]
        parts = []
        all_ok = True
        frozen_params = 0
        for name in frozen_names:
            mod = getattr(model, name, None)
            if mod is None:
                continue
            ps = list(mod.parameters())
            any_grad = any(p.requires_grad for p in ps)
            frozen_params += sum(p.numel() for p in ps if not p.requires_grad)
            if any_grad or mod.training:
                all_ok = False
            parts.append(f"{name}.requires_grad={any_grad}(eval={not mod.training})")

        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        trainable_names = sorted({
            n.split(".")[0] for n, p in model.named_parameters() if p.requires_grad
        })
        msg = (
            f"[AUDIT_FREEZE] epoch={tag_epoch} "
            f"backbones_requires_grad={'False' if all_ok else 'TRUE_VIOLATION'} "
            f"trainable_modules={','.join(trainable_names)} "
            f"trainable_params={trainable_params} frozen_params={frozen_params} "
            + " ".join(parts)
        )
        runner.logger.info(msg)

    def before_train(self, runner):
        self._log_freeze_audit(runner, tag_epoch=0)

    def before_train_epoch(self, runner):
        self._reset_epoch_counters()

    def after_train_iter(self, runner, batch_idx: int, data_batch=None, outputs=None):
        if isinstance(data_batch, dict):
            son_samples = data_batch.get("data_samples_sonar")
            if son_samples is None:
                ds_dict = data_batch.get("data_samples")
                if isinstance(ds_dict, dict):
                    son_samples = ds_dict.get("sonar")
            cv_list = data_batch.get("camera_valid")
            if son_samples:
                for idx, ds in enumerate(son_samples):
                    if ds is None:
                        continue
                    meta = getattr(ds, "metainfo", {}) or {}
                    lv = str(meta.get("deg_level", "unknown"))
                    self._deg_counts[lv] += 1
                    self._total_samples += 1
                    if cv_list is not None and idx < len(cv_list):
                        is_valid = bool(cv_list[idx])
                    else:
                        is_valid = bool(meta.get("camera_valid", lv != "dinf"))
                    if not is_valid:
                        self._cam_invalid_samples += 1

        model = self._unwrap_model(runner)
        fusion = getattr(model, "fusion", None)
        stats = getattr(fusion, "_last_gate_stats", None)
        if isinstance(stats, dict):
            self._gate_batches += 1
            self._gate_total_frames += int(stats["batch_size"])
            self._gate_active_frames += int(stats["active_frames"])
            self._gate_active_cam_frames += int(stats["active_with_cam_frames"])
            self._gate_mean_sum += float(stats["mean_gate"])
            self._gate_max_sum += float(stats["max_gate_sum"])

    def after_train_epoch(self, runner):
        epoch = runner.epoch + 1
        # 1) Freeze audit (log at epoch 1 and every 10 epochs & eval_interval)
        if epoch == 1 or epoch % 10 == 0 or (self.eval_interval > 0 and epoch % self.eval_interval == 0):
            self._log_freeze_audit(runner, tag_epoch=epoch)

        # 2) Modality drop actual ratio audit
        tot = max(1, self._total_samples)
        d0_r = self._deg_counts["d0"] / tot
        d2_r = self._deg_counts["d2"] / tot
        d4_r = self._deg_counts["d4"] / tot
        di_r = self._deg_counts["dinf"] / tot
        inv_r = self._cam_invalid_samples / tot
        runner.logger.info(
            f"[AUDIT_MODALITY_DROP] epoch={epoch} total_samples={self._total_samples} "
            f"d0={self._deg_counts['d0']}({d0_r:.3f}) d2={self._deg_counts['d2']}({d2_r:.3f}) "
            f"d4={self._deg_counts['d4']}({d4_r:.3f}) dinf={self._deg_counts['dinf']}({di_r:.3f}) "
            f"camera_valid_false_ratio={inv_r:.4f}"
        )

        # 3) Echo gate active frame ratio audit
        gtot = max(1, self._gate_total_frames)
        act_r = self._gate_active_frames / gtot
        act_cam_r = self._gate_active_cam_frames / gtot
        mean_g = self._gate_mean_sum / max(1, self._gate_batches)
        max_g = self._gate_max_sum / gtot
        runner.logger.info(
            f"[AUDIT_ECHO_GATE] epoch={epoch} active_frames={self._gate_active_frames}/{self._gate_total_frames} "
            f"active_frame_ratio={act_r:.4f} active_with_cam_ratio={act_cam_r:.4f} "
            f"mean_gate={mean_g:.4f} max_gate_mean={max_g:.4f}"
        )

        # 4) Periodic D0 / Dinf quick evaluation every eval_interval epochs
        if self.eval_interval > 0 and (epoch % self.eval_interval == 0 or epoch == runner.max_epochs):
            ckpt = os.path.join(runner.work_dir, f"epoch_{epoch}.pth")
            if not os.path.exists(ckpt):
                runner.logger.warning(f"[AUDIT_EVAL_30EP] checkpoint not found: {ckpt}")
                return
            cfg_p = self.config_path or getattr(runner.cfg, "filename", None)
            if not cfg_p or not os.path.exists(cfg_p):
                runner.logger.warning(f"[AUDIT_EVAL_30EP] config not found: {cfg_p}")
                return
            eval_dir = os.path.join(runner.work_dir, f"quick_eval_ep{epoch}")
            work_csv = os.path.join(runner.work_dir, "quick_eval_every30.csv")
            csv_args = ["--csv", work_csv]
            for cp in self.csv_paths:
                csv_args.extend(["--csv", cp])
            script = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                "tools", "quick_eval_d0_dinf.py",
            )
            cmd = [
                sys.executable, script, cfg_p, ckpt,
                "--epoch", str(epoch),
                "--out-dir", eval_dir,
                "--levels", *self.levels,
                *csv_args,
            ]
            runner.logger.info(f"[AUDIT_EVAL_30EP] launching quick eval for epoch {epoch}...")
            proc = subprocess.run(cmd, capture_output=True, text=True)
            for line in (proc.stdout or "").splitlines():
                if "[AUDIT_EVAL_30EP]" in line:
                    runner.logger.info(line)
            if proc.returncode != 0:
                runner.logger.error(
                    f"[AUDIT_EVAL_30EP] failed (rc={proc.returncode}): {(proc.stderr or '')[-800:]}"
                )
