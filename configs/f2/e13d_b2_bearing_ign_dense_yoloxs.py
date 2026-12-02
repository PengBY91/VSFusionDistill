"""E13 dense ladder, fusion arm F-bearing: F-ign with the fusion module
swapped for bearing-axial cross-attention.

Single change against e13d_b2_ign_dense_yoloxs: ``BearingAxialFusion``
replaces ``CrossAttnFusion``.  Sonar positions attend to camera COLUMNS
(camera features attention-pooled over height), i.e. "camera column ->
sonar bearing, range unknown", instead of every camera pixel.  The gate
recipe is kept: gamma starts at 0.1 and stays exempt from weight decay
(the e11_b2a custom key ``fusion.gamma`` matches this module's gamma
ParameterList too).

Bearing tables are NOT given: UXO calibrates the camera bearing per
recording and the module only takes dataset-level tables, so the
column correspondence is learned through the 1D bearing-axis positional
encodings (same as s0_bearing_attn_yoloxs).  sonar_query_dropout does
not exist in this module and is not inherited (b2a has none).

Built on F-ign, not on the plain control: without the ignore regions the
label conflict that penalises any camera use stays in place, so a
structure comparison there would mostly re-measure that conflict.
Read: F-bearing - F-ign = fusion structure at fixed labels.
"""

_base_ = "e13d_b2_ign_dense_yoloxs.py"

model = dict(fusion=dict(
    _delete_=True,
    type="BearingAxialFusion",
    cam_channels=[128, 128, 128],
    sonar_channels=[128, 128, 128],
    embed_dim=128,
    num_heads=4,
    layer_scale_init=0.1,
))
