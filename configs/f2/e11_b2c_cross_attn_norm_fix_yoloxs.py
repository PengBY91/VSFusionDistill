"""Single-point fusion inertia fix on top of e11_b2_cross_attn_nominal_yoloxs.

Root cause of fusion inertness in e11_b2 / e11_b2a:
1. e11_b2 initializes LayerScale gamma=0.0, zeroing all gradients into
   W_q/W_k/W_v/out_proj/cam_proj at step 0.
2. Even with non-zero gamma (e11_b2a, gamma=0.1), 2D full-grid cross-attention
   averages over 6400/1600/400 camera tokens at initialization, shrinking
   rms(att) by 10-18x and starving fusion-branch gradients by 40x-800x relative
   to sonar_proj under global grad clipping (max_norm=35) and SGD weight decay.

Single-point fix (strictly inherits data, split, 304-epoch schedule, SGD
optimizer, learning rate, loss weights, and D0-only pipeline from e11_b2):
* Apply LayerNorm on the attention output before the residual merge
  (``norm_out=True``) with non-zero initial scale (``layer_scale_init=1.0``),
  preserving exact D-inf equivalence (cam_feats=None or camera_valid=False
  still returns ``qs`` identically) while restoring camera-branch gradient
  step sizes to the same order of magnitude as ``sonar_proj``.
"""

_base_ = "e11_b2_cross_attn_nominal_yoloxs.py"

model = dict(
    fusion=dict(
        norm_out=True,
        layer_scale_init=1.0,
    )
)
