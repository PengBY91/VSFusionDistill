import os
import torch
import pytest

from mmengine.config import Config
from mmengine.registry import init_default_scope

import aodet.datasets  # noqa: F401
import aodet.models  # noqa: F401
from aodet.models.fusion import EchoGatedBearingFusion, build_fusion
from aodet.runtime.confirm_stabilizer import (
    OutputConfirmStabilizer,
    measure_center_jitter_pct,
)


def _dummy_feats(b=2, c=128):
    return [
        torch.randn(b, c, 20, 20),
        torch.randn(b, c, 10, 10),
        torch.randn(b, c, 5, 5),
    ]


def test_echo_gated_fusion_dinf_identity():
    fusion = build_fusion(
        dict(
            type="EchoGatedBearingFusion",
            cam_channels=[128, 128, 128],
            sonar_channels=[128, 128, 128],
            embed_dim=128,
            num_heads=4,
            layer_scale_init=0.5,
        )
    )
    fusion.eval()
    son = _dummy_feats(2, 128)
    cam = _dummy_feats(2, 128)
    sobj = [torch.full((2, 1, f.shape[-2], f.shape[-1]), 0.9) for f in son]

    out_none = fusion(None, son, camera_valid=None, sonar_obj=sobj)
    out_masked = fusion(
        cam, son, camera_valid=torch.tensor([False, False]), sonar_obj=sobj
    )
    for s, o1, o2 in zip(son, out_none, out_masked):
        assert torch.equal(s, o1)
        assert torch.allclose(s, o2, atol=1e-6)


def test_echo_gate_suppresses_no_echo_background_and_opens_on_echo():
    torch.manual_seed(0)
    fusion = EchoGatedBearingFusion(
        cam_channels=[128, 128, 128],
        sonar_channels=[128, 128, 128],
        embed_dim=128,
        num_heads=4,
        layer_scale_init=0.5,
    )
    fusion.eval()
    son = _dummy_feats(1, 128)
    cam = _dummy_feats(1, 128)

    sobj_bg = [torch.full((1, 1, f.shape[-2], f.shape[-1]), 0.005) for f in son]
    sobj_fg = [torch.full((1, 1, f.shape[-2], f.shape[-1]), 0.85) for f in son]

    out_bg = fusion(cam, son, camera_valid=torch.tensor([True]), sonar_obj=sobj_bg)
    out_fg = fusion(cam, son, camera_valid=torch.tensor([True]), sonar_obj=sobj_fg)

    diff_bg = (out_bg[0] - son[0]).abs().mean().item()
    diff_fg = (out_fg[0] - son[0]).abs().mean().item()
    assert diff_bg < 0.02, f"Background camera leak too high: {diff_bg}"
    assert diff_fg > diff_bg * 20.0, f"Foreground gate did not open cleanly: fg={diff_fg} bg={diff_bg}"


def test_echo_gated_fusion_gradients_flow_cleanly():
    torch.manual_seed(0)
    fusion = EchoGatedBearingFusion(
        cam_channels=[128, 128, 128],
        sonar_channels=[128, 128, 128],
        embed_dim=128,
        num_heads=4,
        layer_scale_init=0.5,
    )
    son = _dummy_feats(2, 128)
    cam = _dummy_feats(2, 128)
    sobj = [torch.full((2, 1, f.shape[-2], f.shape[-1]), 0.7) for f in son]
    out = fusion(cam, son, camera_valid=torch.tensor([True, False]), sonar_obj=sobj)
    loss = sum(o.pow(2).mean() for o in out)
    loss.backward()

    for name in ("cam_proj.0.weight", "sonar_q_proj.0.weight", "gamma.0", "out_proj.0.0.weight", "feat_gate.0.0.weight"):
        param = dict(fusion.named_parameters())[name]
        assert param.grad is not None and param.grad.abs().sum().item() > 0.0, f"Zero grad on {name}"


def test_e12_config_frozen_backbones_and_bn_locked():
    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    b0_ckpt = os.path.join(repo, "work_dirs/e11_b0_sonar_only_yoloxs_seed0/epoch_304.pth")
    bcam_ckpt = os.path.join(repo, "work_dirs/e11_bcam_camera_only_yoloxs_seed0/epoch_304.pth")
    if not (os.path.exists(b0_ckpt) and os.path.exists(bcam_ckpt)):
        pytest.skip("Pretrained single-modality checkpoints not present")

    cfg = Config.fromfile(os.path.join(repo, "configs/f2/e12_frozen_echo_gated_bearing_yoloxs.py"))
    cfg.model.pretrained_branches.sonar_ckpt = b0_ckpt
    cfg.model.pretrained_branches.camera_ckpt = bcam_ckpt
    init_default_scope(cfg.get("default_scope", "mmdet"))
    from mmdet.registry import MODELS as DET_MODELS

    model = DET_MODELS.build(cfg.model)
    model.init_weights()
    model.train()

    # Verify frozen modules stay in eval() with requires_grad=False
    for name in ("sonar_backbone", "sonar_neck", "camera_backbone", "camera_neck", "camera_head", "uncoupled_sonar_head"):
        mod = getattr(model, name)
        assert not mod.training, f"Frozen module {name} switched to train mode!"
        assert all(not p.requires_grad for p in mod.parameters()), f"Frozen module {name} has trainable params!"

    # Verify fusion and fused_sonar_head ARE trainable
    assert any(p.requires_grad for p in model.fusion.parameters())
    assert any(p.requires_grad for p in model.fused_sonar_head.parameters())

    # Capture a frozen BN running_mean before a training forward pass
    bn_before = model.camera_backbone.stem.conv.bn.running_mean.clone()
    son_img = torch.randn(2, 3, 160, 160) * 50.0 + 120.0
    cam_img = torch.randn(2, 3, 160, 160) * 50.0 + 120.0

    with torch.no_grad():
        sf = model.extract_sonar_feat(son_img)
        cf = model.extract_camera_feat(cam_img)
    bn_after = model.camera_backbone.stem.conv.bn.running_mean
    assert torch.equal(bn_before, bn_after), "Frozen camera BN running_mean mutated during training forward!"

    # In eval mode, step-0 D-inf fused output must be bit-identical to uncoupled B0 sonar head!
    model.eval()
    with torch.no_grad():
        sf = model.extract_sonar_feat(son_img)
        cf = model.extract_camera_feat(cam_img)
        u_out = model.uncoupled_sonar_head(sf)
        sobj = [o.sigmoid() for o in u_out[2]]
        fused_dinf = model._fuse(cf, sf, camera_valid=torch.tensor([False, False]), sonar_obj=sobj)
        f_out = model.fused_sonar_head(fused_dinf)
        for a, b in zip(u_out[0], f_out[0]):
            assert torch.allclose(a, b, atol=1e-6)


def test_output_confirm_stabilizer_filters_transients_and_reduces_jitter():
    stab = OutputConfirmStabilizer(min_confirm_frames=3, score_thr=0.30, ema_alpha=0.4)
    # 2-frame transient background false positive -> MUST be completely filtered out
    assert stab.update([{"bbox": [10, 10, 40, 40], "score": 0.65, "category_id": 1}]) == []
    assert stab.update([{"bbox": [11, 11, 40, 40], "score": 0.62, "category_id": 1}]) == []
    assert stab.update([]) == []

    # Real target with +-6% box-width jitter over 20 frames -> confirmed from frame 3, jitter <= 5%
    raw_boxes = []
    out_boxes = []
    for t in range(20):
        jx = 6.0 if (t % 2 == 0) else -6.0  # 12px peak-to-peak on 100px width = 12% raw jitter!
        b = [200.0 + jx, 300.0, 100.0, 80.0]
        raw_boxes.append(b)
        emitted = stab.update([{"bbox": b, "score": 0.85, "category_id": 2}])
        if t < 2:
            assert emitted == []
        else:
            assert len(emitted) == 1
            out_boxes.append(emitted[0]["bbox"])

    raw_j = measure_center_jitter_pct(raw_boxes)
    stab_j = measure_center_jitter_pct(out_boxes)
    assert raw_j["median_pct"] > 10.0
    assert stab_j["median_pct"] <= 5.0
