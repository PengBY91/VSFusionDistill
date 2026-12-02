"""E13 dense ladder, fusion arm F-ign: projected-only regions become
objectness ignore regions on BOTH sonar heads.

Single change against e13d_b2_dense_yoloxs: the fused and the uncoupled
sonar heads are ``AOYOLOXHead`` (margin 24 px, as e13d_b0_ign) and the
train dataset emits the projected boxes as ignore regions.  The camera
head and camera GT are untouched.

Question: E11-4 found the fusion gate open but unused.  About 46% of the
dense train frames carry only a projected box -- target present, echo
below the blob gate, the frames where the camera should help most -- and
the control supervises them as "no object", so a fused head that uses
the camera there to report the target is penalised
(doc/logs/2026-11-08-baseline-bottleneck-code-audit.md §2.1).  F-ign
removes that penalty.  Read: fused-head d0 - D-inf (does the camera now
matter), and F-ign - control on the fused head versus
e13d_b0_ign - e13d_b0 (is the gain larger with a camera than without).
"""

_base_ = "e13d_b2_dense_yoloxs.py"

model = dict(
    fused_sonar_head=dict(type="AOYOLOXHead", ignore_margin_px=24.0),
    uncoupled_sonar_head=dict(type="AOYOLOXHead", ignore_margin_px=24.0),
)

train_dataloader = dict(
    dataset=dict(sonar_ignore_sources=("projected",)))
