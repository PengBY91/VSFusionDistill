"""E13 dense ladder, in-repo control: B0 sonar-only on uxo_full_dense.

Reconstruction of the dense-platform E13-0 arm (that config,
``e13_b0_sonar_only_dense_yoloxs.py``, lives only on the training
machine; doc/logs/2026-11-06-baseline-progress-and-issues.md P5).  Same
recipe as e11_b0 (COCO-pretrained YOLOX-S, fixed sonar scale jitter,
blob-only sonar GT); only the data root and the epoch count change:

* data: data/paired/uxo_full_dense -- 27 train recordings / 7,960 frames,
  val/test frame-identical to uxo_full (the dense frames come from an
  out-of-repo converter patch, P5).
* schedule: 63 epochs x 995 iters = 62,685 iters (E11 B0: 62,928).
  Warmup and the constant tail keep E11's ABSOLUTE iteration counts
  (E11: 5 x 207 = 1,035 and 15 x 207 = 3,105 iters) -> 1 and 3 dense
  epochs.

Before any comparison against the training machine's E13-0 numbers,
diff this config against e13_b0_sonar_only_dense_yoloxs.py there; if
they differ, re-run this control (single seed 0, ~3.5 h) and compare
the new arms against it, not against the old E13-0.

Evaluation: val only, explicit --split on every tools/test.py call.
"""

_base_ = "e11_b0_sonar_only_yoloxs.py"

data_root = "data/paired/uxo_full_dense/"

train_dataloader = dict(dataset=dict(data_root=data_root))
test_dataloader = dict(dataset=dict(data_root=data_root, split="val"))

max_epochs = 63
base_lr = 0.01 * 8 / 64

train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=max_epochs,
                 val_interval=10)

param_scheduler = [
    dict(type="QuadraticWarmupLR",
         by_epoch=True,
         begin=0,
         end=1,
         convert_to_iter_based=True),
    dict(type="CosineAnnealingLR",
         eta_min=base_lr * 0.05,
         begin=1,
         T_max=max_epochs - 3,
         end=max_epochs - 3,
         by_epoch=True,
         convert_to_iter_based=True),
    dict(type="ConstantLR",
         by_epoch=True,
         factor=1,
         begin=max_epochs - 3,
         end=max_epochs),
]
