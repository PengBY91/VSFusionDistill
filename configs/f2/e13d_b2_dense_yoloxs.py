"""E13 dense ladder, fusion-side control: B2 two-stream cross-attn on
uxo_full_dense (single seed 0).

Model and fusion = e11_b2a (CrossAttnFusion, gamma starts at 0.1 and is
exempt from weight decay): with gamma = 0 the E11-2 gate decayed shut, so
the zero-init B2 is not a usable control for asking whether the fused
head uses the camera.  Data, epochs and LR schedule = e13d_b0_dense
(the sonar-only control), so the two dense controls differ only by the
camera stream, the fusion and the extra heads.

Sonar scale jitter is ON here.  e11_b2 / b2a / b2b inherited the
s0_b2 pipeline, which never had AOSonarScaleJitter, while e11_b0 and
e11_b3 have it (scale_range 0.6-1.8, prob 1.0) -- so the E11 nominal
two-stream cost Delta_fuse(d0) = -0.075 / -0.090 / -0.100 compares a
jittered B0 against unjittered B2 arms
(doc/logs/2026-11-08-fusion-arms-and-b2-jitter-gap.md).  The pipeline
below is e13_t_b2s_nominal's (= e11_b2 + the e11_b0 jitter step), so the
sonar side matches e13d_b0_dense step for step.

Evaluation: val only, explicit --split on every tools/test.py call;
report the fused head at d0 and D-inf (inertness read) and the
uncoupled head (Delta_s).
"""

_base_ = "e11_b2a_gamma_fix_yoloxs.py"

data_root = "data/paired/uxo_full_dense/"

train_pipeline = [
    dict(type="AOLoadPaired"),
    dict(type="AOPairedResize",
         camera_size=(640, 640), sonar_size=(640, 640), keep_ratio=False),
    dict(type="AOSonarScaleJitter", scale_range=(0.6, 1.8), prob=1.0),
    dict(type="AOPairedSyncFlip", prob=0.0, allow=True),
    dict(type="AOSampleDegLevel",
         probs=dict(d0=1.0, d1=0.0, d2=0.0, d3=0.0, d4=0.0, dinf=0.0)),
    dict(type="AOStudentCameraView", dinf_mode="zero", jitter=0.08),
    dict(type="AOPackPairedInputs"),
]

train_dataloader = dict(dataset=dict(data_root=data_root,
                                     pipeline=train_pipeline))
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
