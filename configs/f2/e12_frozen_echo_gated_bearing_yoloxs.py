"""E12: Frozen strong single-modality backbones + Echo-Gated Bearing-Axial
Fusion head + Modality Dropout (D0:D2:D4:Dinf = 0.35:0.20:0.20:0.25).

Key recipe points:
1. Frozen strong single-modality backbones & single-modality heads:
   - Sonar stream loaded from work_dirs/e11_b0_sonar_only_yoloxs_seed0/epoch_304.pth
   - Camera stream loaded from work_dirs/e11_bcam_camera_only_yoloxs_seed0/epoch_304.pth
   - fused_sonar_head warm-started from sonar-only uncoupled_sonar_head (0.15x lr)
   - Only EchoGatedBearingFusion (1.0x lr) + fused_sonar_head (0.15x lr) train.
2. Modality dropout sampling: D0=0.35, D2=0.20, D4=0.20, Dinf=0.25.
3. Sonar echo gate (driven by frozen sonar objectness + local 3x3 max-pool) +
   bearing-axial column-band cross-attention with output LayerNorm.
4. Schedule: 65 epochs (~20-25 min/seed on RTX 5090 D v2), 3 seeds (0/1/2).
"""

_base_ = "e11_b3_degaug_yoloxs.py"

model = dict(
    sonar_backbone=dict(init_cfg=None),
    sonar_neck=dict(init_cfg=None),
    camera_backbone=dict(init_cfg=None),
    camera_neck=dict(init_cfg=None),
    fusion=dict(
        _delete_=True,
        type="EchoGatedBearingFusion",
        cam_channels=[128, 128, 128],
        sonar_channels=[128, 128, 128],
        embed_dim=128,
        num_heads=4,
        layer_scale_init=0.5,
        echo_tau_init=0.10,
        echo_temp=25.0,
        echo_pool_kernel=3,
        sigma_norm_init=0.22,
    ),
    pretrained_branches=dict(
        sonar_ckpt="work_dirs/e11_b0_sonar_only_yoloxs_seed0/epoch_304.pth",
        camera_ckpt="work_dirs/e11_bcam_camera_only_yoloxs_seed0/epoch_304.pth",
        init_fused_head_from_sonar=True,
        freeze_sonar_backbone=True,
        freeze_camera_backbone=True,
        freeze_uncoupled_sonar_head=True,
        freeze_camera_head=True,
        freeze_fused_sonar_head=False,
    ),
    loss_weights=dict(camera=0.0, uncoupled_sonar=0.0, fused_sonar=1.0),
)

train_pipeline = [
    dict(type="AOLoadPaired"),
    dict(type="AOPairedResize",
         camera_size=(640, 640), sonar_size=(640, 640), keep_ratio=False),
    dict(type="AOSonarScaleJitter", scale_range=(0.6, 1.8), prob=1.0),
    dict(type="AOPairedSyncFlip", prob=0.0, allow=True),
    dict(
        type="AOSampleDegLevel",
        probs=dict(d0=0.35, d1=0.0, d2=0.20, d3=0.0, d4=0.20, dinf=0.25),
    ),
    dict(type="AOStudentCameraView", dinf_mode="zero", jitter=0.08),
    dict(type="AOPackPairedInputs"),
]

train_dataloader = dict(
    dataset=dict(
        data_root="data/paired/uxo_full/",
        pipeline=train_pipeline,
    )
)

test_dataloader = dict(
    dataset=dict(
        data_root="data/paired/uxo_full/",
        split="val",
    )
)

max_epochs = 150
base_lr = 1e-3

train_cfg = dict(
    type="EpochBasedTrainLoop",
    max_epochs=max_epochs,
    val_interval=30,
)

optim_wrapper = dict(
    _delete_=True,
    type="OptimWrapper",
    optimizer=dict(type="AdamW", lr=base_lr, weight_decay=1e-2),
    paramwise_cfg=dict(
        norm_decay_mult=0.0,
        bias_decay_mult=0.0,
        custom_keys=dict(
            fused_sonar_head=dict(lr_mult=0.15),
        ),
    ),
    clip_grad=dict(max_norm=10.0, norm_type=2),
)

param_scheduler = [
    dict(
        type="QuadraticWarmupLR",
        by_epoch=True,
        begin=0,
        end=5,
        convert_to_iter_based=True,
    ),
    dict(
        type="CosineAnnealingLR",
        eta_min=base_lr * 0.05,
        begin=5,
        T_max=max_epochs - 15,
        end=max_epochs - 15,
        by_epoch=True,
        convert_to_iter_based=True,
    ),
    dict(
        type="ConstantLR",
        by_epoch=True,
        factor=1.0,
        begin=max_epochs - 15,
        end=max_epochs,
    ),
]

custom_hooks = [
    dict(
        type="EMAHook",
        ema_type="ExpMomentumEMA",
        momentum=0.002,
        update_buffers=False,
        priority=49,
    ),
    dict(
        type="FusionAuditEvalHook",
        eval_interval=30,
        config_path="configs/f2/e12_frozen_echo_gated_bearing_yoloxs.py",
        csv_paths=[
            "/root/.dsh/bot/workspace/水下声光/03-感知/门控融合头-种子0实测-2026-12-08/阶段读数-每30轮-D0与Dinf.csv",
        ],
        levels=["d0", "dinf"],
    ),
]

default_hooks = dict(
    checkpoint=dict(
        type="CheckpointHook",
        interval=30,
        max_keep_ckpts=6,
        save_last=True,
    ),
)
