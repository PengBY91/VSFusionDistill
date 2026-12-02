"""Fusion-side e13d arms: dense B2 control, F-ign, F-bearing.

Covers (doc/logs/2026-11-08-fusion-arms-and-b2-jitter-gap.md):
* the E11 B2 family has no sonar scale jitter while B0 / B3 do (the
  recipe gap the dense control closes) -- pinned so it is not lost;
* e13d_b2_dense = e11_b2a model + e13d_b0_dense data / schedule /
  sonar pipeline steps; F-ign differs only in the two sonar heads and
  the ignore source; F-bearing differs from F-ign only in the fusion;
* both sonar heads honour the ignore regions under either fusion
  module, the camera head does not see them, and every head trains.
"""

import copy

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mmdet")

import aodet.models  # noqa: F401
from mmengine.config import Config
from mmengine.registry import init_default_scope

init_default_scope("mmdet")

from mmdet.registry import MODELS
from mmengine.structures import InstanceData

from tests.test_two_stream_model import IMG, _batch, _model, _prep

D = "configs/f2/"
CTL = "e13d_b2_dense_yoloxs.py"
IGN = "e13d_b2_ign_dense_yoloxs.py"
BRG = "e13d_b2_bearing_ign_dense_yoloxs.py"


def _types(cfg):
    return [t["type"] for t in cfg.train_dataloader.dataset.pipeline]


def test_e11_b2_family_lacks_the_b0_scale_jitter():
    """Historical fact behind the dense control (do not 'fix' E11)."""
    for f in ("e11_b0_sonar_only_yoloxs.py", "e11_b3_degaug_yoloxs.py"):
        assert "AOSonarScaleJitter" in _types(Config.fromfile(D + f)), f
    for f in ("e11_b2_cross_attn_nominal_yoloxs.py",
              "e11_b2a_gamma_fix_yoloxs.py",
              "e11_b2b_sonar_qdrop_yoloxs.py"):
        assert "AOSonarScaleJitter" not in _types(Config.fromfile(D + f)), f


def test_dense_b2_control_matches_its_two_sources():
    c = Config.fromfile(D + CTL)
    b2a = Config.fromfile(D + "e11_b2a_gamma_fix_yoloxs.py")
    b0d = Config.fromfile(D + "e13d_b0_dense_yoloxs.py")
    assert c.model == b2a.model
    assert c.model.fusion.layer_scale_init == 0.1
    assert c.optim_wrapper == b2a.optim_wrapper
    assert c.optim_wrapper.paramwise_cfg.custom_keys["fusion.gamma"] == \
        dict(decay_mult=0.0)
    assert c.param_scheduler == b0d.param_scheduler
    assert c.train_cfg == b0d.train_cfg
    ds, ds0 = c.train_dataloader.dataset, b0d.train_dataloader.dataset
    assert ds.data_root == ds0.data_root == "data/paired/uxo_full_dense/"
    assert ds.sonar_gt_sources == ("blob",)
    assert c.test_dataloader.dataset.split == "val"
    # sonar-side steps identical to the sonar-only dense control
    son = [t for t in ds.pipeline if t["type"] in (
        "AOLoadPaired", "AOPairedResize", "AOSonarScaleJitter",
        "AOPairedSyncFlip", "AOPackPairedInputs")]
    son0 = [t for t in ds0.pipeline if t["type"] in (
        "AOLoadPaired", "AOPairedResize", "AOSonarScaleJitter",
        "AOPairedSyncFlip", "AOPackPairedInputs")]
    assert son == son0
    # camera side = nominal D0 only, as e11_b2
    deg = [t for t in ds.pipeline if t["type"] == "AOSampleDegLevel"][0]
    assert deg["probs"]["d0"] == 1.0
    # and the whole pipeline equals the existing jittered B2 recipe
    t = Config.fromfile(D + "e13_t_b2s_nominal_yoloxs.py")
    assert ds.pipeline == t.train_dataloader.dataset.pipeline


def _strip_heads(model):
    m = copy.deepcopy(model.to_dict())
    for k in ("fused_sonar_head", "uncoupled_sonar_head"):
        m[k].pop("ignore_margin_px", None)
        m[k]["type"] = "YOLOXHead"
    return m


def test_f_ign_differs_from_control_only_in_sonar_heads_and_ignores():
    ctl, c = Config.fromfile(D + CTL), Config.fromfile(D + IGN)
    assert _strip_heads(c.model) == ctl.model.to_dict()
    for k in ("fused_sonar_head", "uncoupled_sonar_head"):
        assert c.model[k].type == "AOYOLOXHead"
        assert c.model[k].ignore_margin_px == 24.0
    assert c.model.camera_head.type == "YOLOXHead"
    ds, ds0 = c.train_dataloader.dataset, ctl.train_dataloader.dataset
    assert tuple(ds.sonar_ignore_sources) == ("projected",)
    assert "sonar_ignore_sources" not in ds0
    d = ds.to_dict()
    d.pop("sonar_ignore_sources")
    assert d == ds0.to_dict()
    for k in ("param_scheduler", "train_cfg", "optim_wrapper",
              "test_dataloader"):
        assert c[k] == ctl[k], k


def test_f_bearing_differs_from_f_ign_only_in_fusion():
    ign, c = Config.fromfile(D + IGN), Config.fromfile(D + BRG)
    a, b = ign.model.to_dict(), c.model.to_dict()
    fa, fb = a.pop("fusion"), b.pop("fusion")
    assert a == b
    assert fa["type"] == "CrossAttnFusion"
    assert fb == dict(type="BearingAxialFusion",
                      cam_channels=[128, 128, 128],
                      sonar_channels=[128, 128, 128], embed_dim=128,
                      num_heads=4, layer_scale_init=0.1)
    assert c.train_dataloader == ign.train_dataloader
    for k in ("param_scheduler", "train_cfg", "optim_wrapper",
              "test_dataloader"):
        assert c[k] == ign[k], k


@pytest.mark.parametrize("arm", [CTL, IGN, BRG])
def test_e13d_fusion_models_build_and_gamma_is_decay_exempt(arm):
    c = Config.fromfile(D + arm)
    m = MODELS.build(c.model)
    names = [n for n, _ in m.named_parameters() if "fusion.gamma" in n]
    assert len(names) == 3
    for n, p in m.named_parameters():
        if "fusion.gamma" in n:
            assert torch.allclose(p, torch.full_like(p, 0.1))


# -- detector: ignores reach both sonar heads under either fusion -------

_FUSIONS = {
    "cross": dict(type="CrossAttnFusion", cam_channels=[64, 64, 64],
                  sonar_channels=[64, 64, 64], embed_dim=64, num_heads=4,
                  layer_scale_init=0.1),
    "bearing": dict(type="BearingAxialFusion", cam_channels=[64, 64, 64],
                    sonar_channels=[64, 64, 64], embed_dim=64, num_heads=4,
                    layer_scale_init=0.1),
}


def _fused_ign_model(fusion):
    torch.manual_seed(0)
    m = _model(fusion=copy.deepcopy(_FUSIONS[fusion]))
    # swap both sonar heads for AOYOLOXHead with identical weights
    for attr in ("fused_sonar_head", "uncoupled_sonar_head"):
        head = getattr(m, attr)
        cfg = dict(type="AOYOLOXHead", ignore_margin_px=0.0,
                   num_classes=head.num_classes, in_channels=64,
                   feat_channels=64, stacked_convs=2, strides=(8, 16, 32),
                   norm_cfg=dict(type="BN", momentum=0.03, eps=0.001),
                   act_cfg=dict(type="Swish"),
                   loss_cls=dict(type="CrossEntropyLoss", use_sigmoid=True,
                                 reduction="sum", loss_weight=1.0),
                   loss_bbox=dict(type="IoULoss", mode="square", eps=1e-16,
                                  reduction="sum", loss_weight=5.0),
                   loss_obj=dict(type="CrossEntropyLoss", use_sigmoid=True,
                                 reduction="sum", loss_weight=1.0),
                   loss_l1=dict(type="L1Loss", reduction="sum",
                                loss_weight=1.0),
                   train_cfg=dict(assigner=dict(type="SimOTAAssigner",
                                                center_radius=2.5)),
                   test_cfg=head.test_cfg)
        new = MODELS.build(cfg)
        new.load_state_dict(head.state_dict())
        setattr(m, attr, new)
    return m


def _with_ignores(data, box):
    for ds in data["data_samples_sonar"]:
        ign = InstanceData()
        ign.bboxes = torch.tensor([box], dtype=torch.float32)
        ign.labels = torch.zeros((1,), dtype=torch.int64)
        ds.ignored_instances = ign
    return data


@pytest.mark.parametrize("fusion", ["cross", "bearing"])
def test_ignores_lower_obj_loss_on_both_sonar_heads_only(fusion):
    model = _fused_ign_model(fusion)
    model.train()
    h, w = IMG
    big = [0.0, 0.0, float(w), float(h)]   # covers everything; positives kept

    torch.manual_seed(1)
    inputs, samples = _prep(model, _batch(b=2, n_obj=1), training=True)
    plain = model.loss(inputs, samples)
    torch.manual_seed(1)
    inputs, samples = _prep(model, _with_ignores(_batch(b=2, n_obj=1), big),
                            training=True)
    ign = model.loss(inputs, samples)

    for wkey in ("fused_sonar", "uncoupled_sonar"):
        k = f"{wkey}/loss_obj"
        assert float(ign[k]) < float(plain[k]), k
        assert float(ign[k]) > 0, k          # positives never ignored
    # the camera head never sees the sonar ignore regions
    assert torch.equal(ign["camera/loss_obj"], plain["camera/loss_obj"])

    # with a partial ignore region the fusion still trains at every level
    # (a whole-image ignore leaves levels without positives loss-free)
    torch.manual_seed(1)
    inputs, samples = _prep(
        model, _with_ignores(_batch(b=2, n_obj=1), [0.0, 0.0, 30.0, 30.0]),
        training=True)
    part = model.loss(inputs, samples)
    total = sum(v for k, v in part.items() if "loss" in k)
    model.zero_grad()
    total.backward()
    g = [p.grad for n, p in model.named_parameters()
         if n.startswith("fusion.") and "gamma" in n]
    assert g and all(x is not None and x.abs().sum() > 0 for x in g)
