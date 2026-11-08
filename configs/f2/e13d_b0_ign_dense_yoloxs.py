"""E13 dense ladder, arm A-ign: projected-only frames become ignore
regions instead of negatives.

Single change against e13d_b0_dense_yoloxs: the sonar head is
``AOYOLOXHead`` and the train dataset emits the projected boxes as
ignore regions (``sonar_ignore_sources=("projected",)``).  About 46% of
the dense train frames carry only a projected box: the target is
physically present but its echo did not pass the blob gate, and the
control trains them as "no object" over the whole frame
(doc/logs/2026-11-08-baseline-bottleneck-code-audit.md §2.1).  Here the
objectness loss is switched off for priors inside those boxes (expanded
by ``ignore_margin_px``); the rest of the frame stays a negative.

Margin: 24 px, from the projected-box offset statistics
(doc/logs/2026-11-05-projected-label-alignment.md: median centre offset
25.4 px, 63.4% beyond half a box width) -- fixed before any run, not
tuned on val.
"""

_base_ = "e13d_b0_dense_yoloxs.py"

model = dict(
    uncoupled_sonar_head=dict(type="AOYOLOXHead", ignore_margin_px=24.0),
)

train_dataloader = dict(
    dataset=dict(sonar_ignore_sources=("projected",)))
