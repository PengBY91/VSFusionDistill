"""E13 dense ladder, arm KD-xp+ign: KD-xp together with A-ign.

KD-xp alone pulls the sonar objectness up inside the pi window while the
detection loss still pushes the same cells down on projected-only frames
(they are negatives in the control).  This arm removes that conflict by
also ignoring the projected boxes (AOYOLOXHead, margin 24 px, as in
e13d_b0_ign_dense_yoloxs).  Read against both single-change arms:
KD-xp+ign - A-ign = what the camera adds once the label conflict is gone.
"""

_base_ = "e13d_kd_xp_dense_yoloxs.py"

model = dict(
    uncoupled_sonar_head=dict(type="AOYOLOXHead", ignore_margin_px=24.0),
)

train_dataloader = dict(
    dataset=dict(sonar_ignore_sources=("projected",), with_xp_pairs=True))
