"""pi-window cross-modal objectness KD and objectness ignore regions.

Covers (doc/logs/2026-11-08-baseline-bottleneck-code-audit.md):
* AOYOLOXHead: bit-identical to YOLOXHead without ignore boxes; inside an
  ignore box the objectness loss gives no gradient, outside it does;
  positives are never ignored.
* pi_window_mil_loss / teacher_box_objectness: known answers, gradient
  only inside the window, positive-only, skip and p_T = 0 paths.
* dataset + transforms + pack: ignore boxes and pi pairs survive resize,
  flip and scale jitter index-aligned and land in the packed sample;
  defaults leave the packed sample unchanged; flips now actually fire.
* detector: B0 student + camera-only teacher with branch_kd off and xp
  on -- the xp loss reaches the student and nothing else; loud errors
  for missing pairs / missing teacher branch.
* configs: the e13d arms differ from their control only where stated.
"""

import copy
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mmdet")

import aodet.models  # noqa: F401
import aodet.datasets.transforms  # noqa: F401
from mmengine.registry import init_default_scope

init_default_scope("mmdet")

from mmdet.registry import MODELS
from mmengine.config import Config
from mmengine.structures import InstanceData

from aodet.datasets import PairedSonarCameraDataset
from aodet.datasets.transforms.pack_paired import AOPackPairedInputs
from aodet.datasets.transforms.paired_geometric import (AOPairedResize,
                                                        AOPairedSyncFlip,
                                                        AOSonarScaleJitter)
from aodet.models.losses.cross_plane_mil import (pi_window_mil_loss,
                                                 teacher_box_objectness)
from tests.test_paired_pipeline import _make_toy_paired
from tests.test_two_stream_model import (IMG, _batch, _model, _prep,
                                         _stream_cfg)


# -- AOYOLOXHead --------------------------------------------------------

def _heads():
    _, _, hcfg = _stream_cfg()
    torch.manual_seed(0)
    a = MODELS.build(dict(hcfg, train_cfg=dict(
        assigner=dict(type="SimOTAAssigner", center_radius=2.5))))
    b_cfg = dict(hcfg, type="AOYOLOXHead", ignore_margin_px=0.0,
                 train_cfg=dict(assigner=dict(type="SimOTAAssigner",
                                              center_radius=2.5)))
    b = MODELS.build(b_cfg)
    b.load_state_dict(a.state_dict())
    return a, b


def _feats(b=2, requires_grad=False):
    torch.manual_seed(1)
    h, w = IMG
    return [torch.randn(b, 64, h // s, w // s, requires_grad=requires_grad)
            for s in (8, 16, 32)]


def _gts(boxes_per_img):
    out = []
    for boxes in boxes_per_img:
        g = InstanceData()
        g.bboxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        g.labels = torch.zeros(len(g.bboxes), dtype=torch.long)
        out.append(g)
    return out


def _metas(b):
    return [dict(img_shape=IMG, batch_input_shape=IMG, pad_shape=IMG)
            for _ in range(b)]


def test_ao_head_without_ignores_is_bit_identical():
    a, b = _heads()
    feats = _feats()
    gts = _gts([[[40, 40, 90, 80]], []])
    la = a.loss_by_feat(*a(feats), gts, _metas(2), None)
    lb = b.loss_by_feat(*b(feats), gts, _metas(2), None)
    for k in la:
        assert torch.equal(la[k], lb[k]), k
    # an all-empty ignore list is the same as None
    empty = _gts([[], []])
    lc = b.loss_by_feat(*b(feats), gts, _metas(2), empty)
    for k in la:
        assert torch.equal(la[k], lc[k]), k


def test_ao_head_ignore_region_has_no_objectness_gradient():
    _, b = _heads()
    torch.manual_seed(2)
    h, w = IMG
    objs = [torch.randn(1, 1, h // s, w // s, requires_grad=True)
            for s in (8, 16, 32)]
    cls = [torch.randn(1, 3, h // s, w // s) for s in (8, 16, 32)]
    bbox = [torch.randn(1, 4, h // s, w // s) for s in (8, 16, 32)]
    ign = _gts([[[80, 64, 160, 128]]])          # frame without GT
    loss = b.loss_by_feat(cls, bbox, objs, _gts([[]]), _metas(1), ign)
    loss["loss_obj"].backward()
    g = objs[0].grad[0, 0]                       # stride 8, cell j at 8j
    inside = g[8:17, 10:21]                      # rows 64..128, cols 80..160
    assert torch.all(inside == 0)
    assert g[0:4, 0:4].abs().sum() > 0           # far corner still negative
    # the same frame without ignores: the region does get gradient
    objs2 = [o.detach().clone().requires_grad_(True) for o in objs]
    b.loss_by_feat(cls, bbox, objs2, _gts([[]]), _metas(1),
                   None)["loss_obj"].backward()
    assert objs2[0].grad[0, 0][8:17, 10:21].abs().sum() > 0


def test_ao_head_never_ignores_positives():
    _, b = _heads()
    feats = _feats(b=1)
    gts = _gts([[[40, 40, 90, 80]]])
    # ignore box covering the whole image: positives must keep weight 1,
    # so the obj loss cannot drop to zero
    ign = _gts([[[0, 0, IMG[1], IMG[0]]]])
    lo = b.loss_by_feat(*b(feats), gts, _metas(1), ign)["loss_obj"]
    assert lo > 0


# -- pi-window loss -----------------------------------------------------

def _obj_map(h=32, w=40, fill=-4.0):
    return torch.full((1, 1, h, w), fill, requires_grad=True)


def test_pi_window_gradient_only_inside_window_and_positive_only():
    m = _obj_map()                       # stride 8 on a 256x320 input
    box = torch.tensor([[80.0, 64.0, 120.0, 96.0]])
    loss, n = pi_window_mil_loss([m], IMG, [box], [[0.9]], level=0,
                                 col_margin_px=0.0, row_margin_px=0.0,
                                 topk=4)
    assert float(n) == 1.0
    loss.backward()
    g = m.grad[0, 0]
    nz = torch.nonzero(g)
    # cells with centres 8j inside [80,120] x [64,96]: cols 10..15, rows 8..12
    assert nz[:, 1].min() >= 10 and nz[:, 1].max() <= 15
    assert nz[:, 0].min() >= 8 and nz[:, 0].max() <= 12
    assert torch.all(g <= 0)             # only ever pulls objectness up
    # a confident echo is not pulled down: loss -> ~0, gradient ~0
    m2 = torch.full((1, 1, 32, 40), 12.0, requires_grad=True)
    l2, _ = pi_window_mil_loss([m2], IMG, [box], [[0.9]])
    assert float(l2) < 1e-4


def test_pi_window_full_range_axis_and_skip_and_zero_teacher():
    m = _obj_map()
    box = torch.tensor([[80.0, 64.0, 120.0, 96.0]])
    loss, _ = pi_window_mil_loss([m], IMG, [box], [[1.0]],
                                 col_margin_px=0.0, row_margin_px=None,
                                 topk=64)
    loss.backward()
    rows = torch.nonzero(m.grad[0, 0])[:, 0]
    assert rows.min() < 8 or rows.max() > 12   # whole column strip used
    for skip, p in (([True], [1.0]), ([False], [0.0])):
        m3 = _obj_map()
        l3, n3 = pi_window_mil_loss([m3], IMG, [box], [p], skip=skip)
        assert float(n3) == 0.0 and float(l3) == 0.0
        l3.backward()                           # graph kept, zero grad
        assert float(m3.grad.abs().sum()) == 0.0


def test_teacher_box_objectness_max_inside_box():
    lv0 = torch.full((1, 1, 32, 40), -6.0)
    lv0[0, 0, 10, 12] = 3.0                     # centre (96, 80): inside
    lv0[0, 0, 0, 0] = 9.0                       # outside the box
    lv1 = torch.full((1, 1, 16, 20), -6.0)
    p = teacher_box_objectness([lv0, lv1], 0, [80, 64, 120, 96], IMG)
    assert p == pytest.approx(float(torch.sigmoid(torch.tensor(3.0))))
    # a box smaller than a cell still reads the nearest cell
    p_small = teacher_box_objectness([lv0], 0, [95, 79, 97, 81], IMG)
    assert p_small == pytest.approx(float(torch.sigmoid(torch.tensor(3.0))))


# -- dataset / transforms / pack -----------------------------------------

def _toy_with_sources(root):
    import json
    _make_toy_paired(root, n=4)
    p = os.path.join(root, "sonar.json")
    with open(p) as f:
        sonar = json.load(f)
    for i, a in enumerate(sonar["annotations"]):
        a["source"] = "blob" if i % 2 == 0 else "projected"
    with open(p, "w") as f:
        json.dump(sonar, f)


def test_dataset_emits_ignore_boxes_and_pi_pairs(tmp_path):
    root = str(tmp_path / "paired")
    _toy_with_sources(root)
    ds = PairedSonarCameraDataset(
        data_root=root, split="train", sonar_gt_sources=("blob",),
        sonar_ignore_sources=("projected", "blob"), with_xp_pairs=True,
        pipeline=[])
    rows = ds.load_data_list()
    for i, d in enumerate(rows):
        # a source already used as GT is never also an ignore source
        assert len(d["boxes_sonar"]) == (1 if i % 2 == 0 else 0)
        assert len(d["boxes_sonar_ignore"]) == (0 if i % 2 == 0 else 1)
        # pi pairs regardless of source
        assert d["xp_camera_boxes"] == [[50, 60, 40, 30]]
        assert d["xp_sonar_boxes"] == [[140, 120, 30, 20]]
        assert d["sonar_zero_centred"] is True
    plain = PairedSonarCameraDataset(data_root=root, split="train",
                                     sonar_gt_sources=("blob",),
                                     pipeline=[]).load_data_list()
    assert all("boxes_sonar_ignore" not in d and "xp_sonar_boxes" not in d
               for d in plain)


def _results():
    rng = np.random.default_rng(0)
    return dict(
        sample_id="s0", sonar_zero_centred=True,
        img_camera=rng.integers(0, 255, (240, 320, 3), dtype=np.uint8),
        img_sonar=rng.integers(0, 255, (120, 64, 3), dtype=np.uint8),
        boxes_camera=[[50, 60, 40, 30]], labels_camera=[0],
        boxes_sonar=[], labels_sonar=[],
        boxes_sonar_ignore=[[10, 20, 8, 10]],
        xp_camera_boxes=[[50, 60, 40, 30]],
        xp_sonar_boxes=[[10, 20, 8, 10]],
    )


def test_resize_flip_scale_extras_with_their_side():
    r = AOPairedResize(camera_size=(640, 480), sonar_size=(320, 240))(
        _results())
    assert r["xp_camera_boxes"] == [[100.0, 120.0, 80.0, 60.0]]
    assert r["xp_sonar_boxes"] == [[50.0, 40.0, 40.0, 20.0]]
    assert r["boxes_sonar_ignore"] == r["xp_sonar_boxes"]
    f = AOPairedSyncFlip(prob=1.0)(copy.deepcopy(r))
    assert f["flip_applied"]
    assert f["xp_camera_boxes"] == [[640 - 100 - 80, 120.0, 80.0, 60.0]]
    assert f["xp_sonar_boxes"] == [[320 - 50 - 40, 40.0, 40.0, 20.0]]
    assert f["boxes_camera"] == f["xp_camera_boxes"]


def test_scale_jitter_moves_extras_and_never_drops_them():
    np.random.seed(0)
    r = AOPairedResize(camera_size=(320, 240), sonar_size=(320, 240))(
        _results())
    j = AOSonarScaleJitter(scale_range=(1.8, 1.8))(copy.deepcopy(r))
    f = j["sonar_scale_jitter"]
    assert f == pytest.approx(1.8)
    assert len(j["xp_sonar_boxes"]) == len(j["xp_camera_boxes"]) == 1
    b0, b1 = r["xp_sonar_boxes"][0], j["xp_sonar_boxes"][0]
    assert b1[0] == b0[0] and b1[2] == b0[2]        # columns untouched
    assert 0.0 <= b1[1] and b1[1] + b1[3] <= 240.0  # clipped to canvas
    assert j["xp_camera_boxes"] == r["xp_camera_boxes"]


def test_pack_puts_extras_on_the_sonar_sample_only_when_present():
    r = AOPairedResize(camera_size=(320, 240), sonar_size=(320, 240))(
        _results())
    out = AOPackPairedInputs()(copy.deepcopy(r))
    ds = out["data_samples_sonar"]
    assert ds.ignored_instances.bboxes.shape == (1, 4)
    xs = ds.metainfo["xp_sonar_boxes"]
    xc = ds.metainfo["xp_camera_boxes"]
    assert xs.shape == xc.shape == (1, 4)
    assert torch.allclose(xs[0, 2:] - xs[0, :2],
                          torch.tensor(r["xp_sonar_boxes"][0][2:]))
    plain = {k: v for k, v in r.items()
             if k not in ("boxes_sonar_ignore", "xp_camera_boxes",
                          "xp_sonar_boxes")}
    ds2 = AOPackPairedInputs()(plain)["data_samples_sonar"]
    assert "ignored_instances" not in ds2
    assert "xp_sonar_boxes" not in ds2


# -- detector -----------------------------------------------------------

def _camera_teacher_cfg():
    sbb, snc, _ = _stream_cfg()
    cbb, cnc, chd = _stream_cfg()
    return dict(type="TwoStreamYOLOX", sonar_backbone=sbb, sonar_neck=snc,
                camera_backbone=cbb, camera_neck=cnc, camera_head=chd,
                uncoupled_sonar_head=None, fused_sonar_head=None)


def _xp_student(**xp):
    xcfg = dict(weight=1.0, col_margin_px=8.0, row_margin_px=32.0)
    xcfg.update(xp)
    return _model(with_camera=False, distillation=dict(
        teacher=_camera_teacher_cfg(), allow_random_teacher=True,
        teacher_input="clear", branch_kd=False, xp=xcfg))


def _xp_batch(with_pairs=True):
    data = _batch(b=2, with_clear=True, n_obj=1)
    if with_pairs:
        for ds in data["data_samples_sonar"]:
            ds.set_metainfo(dict(
                xp_sonar_boxes=torch.tensor([[150.0, 120.0, 220.0, 190.0]]),
                xp_camera_boxes=torch.tensor([[40.0, 40.0, 90.0, 80.0]])))
    return data


def test_xp_kd_reaches_student_only():
    student = _xp_student()
    inputs, samples = _prep(student, _xp_batch(), training=True)
    student.train()
    losses = student.loss(inputs, samples)
    assert "kd/loss_xp_sonar_uncoupled" in losses
    assert float(losses["kd/xp_pairs_sonar_uncoupled"]) == 2.0
    assert not any(k.endswith("_obj") and k.startswith("kd/loss_")
                   and "xp" not in k for k in losses)   # branch_kd off
    _, log_vars = student.parse_losses(losses)
    assert "kd/xp_pairs_sonar_uncoupled" in log_vars
    student.zero_grad()
    losses["kd/loss_xp_sonar_uncoupled"].backward()
    g = sum(float(p.grad.abs().sum()) for n, p in student.named_parameters()
            if p.grad is not None and not n.startswith("teacher."))
    assert g > 0
    assert all(p.grad is None for p in student.teacher.parameters())


def test_xp_kd_fails_loudly():
    student = _xp_student()
    student.train()
    inputs, samples = _prep(student, _xp_batch(with_pairs=False),
                            training=True)
    with pytest.raises(RuntimeError, match="with_xp_pairs"):
        student.loss(inputs, samples)
    bad = _xp_student(teacher_branch="sonar")
    bad.train()
    inputs, samples = _prep(bad, _xp_batch(), training=True)
    with pytest.raises(RuntimeError, match="teacher branch"):
        bad.loss(inputs, samples)


def test_camera_only_teacher_skips_sonar_stream():
    from aodet.models.teachers.frozen_teacher import FrozenTeacher
    t = FrozenTeacher(dict(teacher=_camera_teacher_cfg(),
                           allow_random_teacher=True))
    calls = []
    t.model.sonar_backbone.register_forward_hook(
        lambda *a: calls.append(1))
    h, w = IMG
    out = t.forward_head_outputs(camera=torch.zeros(1, 3, h, w),
                                 sonar=torch.zeros(1, 3, h, w))
    assert list(out) == ["camera"] and not calls


# -- configs ------------------------------------------------------------

D = "configs/f2/"


def test_e13d_control_schedule_and_data():
    c = Config.fromfile(D + "e13d_b0_dense_yoloxs.py")
    assert c.train_dataloader.dataset.data_root == \
        "data/paired/uxo_full_dense/"
    assert c.test_dataloader.dataset.split == "val"
    assert c.train_cfg.max_epochs == 63
    warm, cos, tail = c.param_scheduler
    assert (warm.end, cos.begin, cos.end, tail.begin) == (1, 1, 60, 60)
    e11 = Config.fromfile(D + "e11_b0_sonar_only_yoloxs.py")
    assert c.model == e11.model
    assert c.train_dataloader.dataset.pipeline == \
        e11.train_dataloader.dataset.pipeline


def _strip(model):
    m = copy.deepcopy(model.to_dict() if hasattr(model, "to_dict")
                      else dict(model))
    m.pop("distillation", None)
    h = m["uncoupled_sonar_head"]
    h.pop("ignore_margin_px", None)
    h["type"] = "YOLOXHead"
    return m


@pytest.mark.parametrize("arm,ign,xp", [
    ("e13d_b0_ign_dense_yoloxs.py", True, False),
    ("e13d_kd_xp_dense_yoloxs.py", False, True),
    ("e13d_kd_xp_ign_dense_yoloxs.py", True, True),
])
def test_e13d_arms_differ_from_control_only_as_stated(arm, ign, xp):
    ctl = Config.fromfile(D + "e13d_b0_dense_yoloxs.py")
    c = Config.fromfile(D + arm)
    assert _strip(c.model) == _strip(ctl.model)
    assert c.param_scheduler == ctl.param_scheduler
    assert c.train_cfg == ctl.train_cfg
    ds, ds0 = c.train_dataloader.dataset, ctl.train_dataloader.dataset
    assert ds.pipeline == ds0.pipeline
    assert ds.sonar_gt_sources == ("blob",)
    head = c.model.uncoupled_sonar_head
    if ign:
        assert head.type == "AOYOLOXHead" and head.ignore_margin_px == 24.0
        assert tuple(ds.sonar_ignore_sources) == ("projected",)
    else:
        assert head.type == "YOLOXHead"
        assert "sonar_ignore_sources" not in ds
    if xp:
        d = c.model.distillation
        assert ds.with_xp_pairs is True
        assert d.branch_kd is False and d.teacher_input == "clear"
        assert d.xp.teacher_branch == "camera"
        assert tuple(d.xp.student_branches) == ("sonar_uncoupled",)
        # the teacher is the Bcam / E13-cam model (strict-load contract)
        bcam = Config.fromfile(D + "e11_bcam_camera_only_yoloxs.py").model
        for k in ("camera_backbone", "camera_neck", "camera_head",
                  "sonar_backbone", "sonar_neck"):
            assert d.teacher[k] == bcam[k], k
        assert d.teacher.uncoupled_sonar_head is None
        assert d.teacher.fused_sonar_head is None
    else:
        assert "distillation" not in c.model or not c.model.distillation


@pytest.mark.parametrize("arm", ["e13d_b0_dense_yoloxs.py",
                                 "e13d_b0_ign_dense_yoloxs.py",
                                 "e13d_kd_xp_dense_yoloxs.py",
                                 "e13d_kd_xp_ign_dense_yoloxs.py"])
def test_e13d_models_build(arm):
    c = Config.fromfile(D + arm)
    m = c.model
    if m.get("distillation"):
        m.distillation.pop("teacher_checkpoint")
        m.distillation.allow_random_teacher = True
    assert MODELS.build(m) is not None
