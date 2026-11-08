"""E13 dense ladder, arm KD-xp: cross-modal objectness distillation,
camera teacher -> sonar-only student, through the pi correspondence.

Single change against e13d_b0_dense_yoloxs: a frozen camera-only
YOLOX-S teacher (the E13-cam arm) sees the clear camera frame; for every
pi-paired (camera box, sonar box) of a training frame, the teacher's
objectness at the camera box pulls up the student's sonar objectness in
the paired bearing window (``pi_window_mil_loss``, positive evidence
only).  No grid-to-grid KD (``branch_kd=False``): the teacher has no
sonar head, so whatever the student gains comes from the camera.

Why objectness, not class: on this platform the class channel is capped
(class-transplant oracle +0.022, ledger E11-2 criterion 7) and the
sonar bottleneck is cross-recording detection/recall
(doc/logs/2026-11-08-baseline-bottleneck-code-audit.md §0, §3).

Window (fixed before any run, not tuned on val): columns = paired sonar
box +- 16 px (~3 beams at 128 -> 640), rows = paired box +- 64 px (the
projected-box offsets of 2026-11-05-projected-label-alignment.md reach
dx -30..+16 px, dy -58..+30 px per recording); level 0 (stride 8);
soft max = mean of the top-4 cells.

Teacher checkpoint: the E13-cam run on the training machine.  The path
below is the expected one; override with
``--cfg-options model.distillation.teacher_checkpoint=<path>``.  A
missing file fails at build time (FrozenTeacher), never silently.
The teacher dict must match the Bcam/E13-cam model (strict load).
"""

_base_ = "e13d_b0_dense_yoloxs.py"

_yolox_s_ckpt = ("https://download.openmmlab.com/mmdetection/v2.0/yolox/"
                 "yolox_s_8x8_300e_coco/"
                 "yolox_s_8x8_300e_coco_20211121_095711-4592a793.pth")
_backbone_s = dict(type="CSPDarknet", deepen_factor=0.33, widen_factor=0.5,
                   out_indices=(2, 3, 4),
                   init_cfg=dict(type="Pretrained", checkpoint=_yolox_s_ckpt,
                                 prefix="backbone."))
_neck_s = dict(type="YOLOXPAFPN", in_channels=[128, 256, 512],
               out_channels=128, num_csp_blocks=1,
               init_cfg=dict(type="Pretrained", checkpoint=_yolox_s_ckpt,
                             prefix="neck."))
_head_s = dict(type="YOLOXHead", num_classes=3, in_channels=128,
               feat_channels=128)

_camera_teacher = dict(
    type="TwoStreamYOLOX",
    data_preprocessor=dict(type="PairedDataPreprocessor",
                           pad_size_divisor=32),
    sonar_backbone=_backbone_s,
    sonar_neck=_neck_s,
    camera_backbone=_backbone_s,
    camera_neck=_neck_s,
    camera_head=_head_s,
    uncoupled_sonar_head=None,
    fused_sonar_head=None,
    fusion=dict(type="NoneFusion"),
    loss_weights=dict(camera=1.0, fused_sonar=0.0, uncoupled_sonar=0.0),
)

model = dict(
    distillation=dict(
        teacher=_camera_teacher,
        teacher_checkpoint=(
            "work_dirs/e13_cam_camera_only_dense_seed0/epoch_63.pth"),
        teacher_input="clear",
        branch_kd=False,
        xp=dict(
            weight=1.0,
            teacher_branch="camera",
            student_branches=("sonar_uncoupled",),
            level=0,
            col_margin_px=16.0,
            row_margin_px=64.0,
            topk=4,
            only_without_sonar_gt=False,
        ),
    ),
)

train_dataloader = dict(dataset=dict(with_xp_pairs=True))
