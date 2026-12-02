"""Label-scarce cross-modal KD (research/tools/baselines/semi_kd_runtime.py, sonar_label_split_2655.py)."""

import json
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'research/tools/baselines'))

from mmdet.models.dense_heads import YOLOXHead  # noqa: E402
from mmdet.structures import DetDataSample  # noqa: E402
from mmengine.structures import InstanceData  # noqa: E402

from mmdet.utils import register_all_modules  # noqa: E402

import semi_kd_runtime as sk  # noqa: E402

register_all_modules()
import sonar_label_split_2655 as split  # noqa: E402

PAIRS = ROOT / 'research/DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2/pairs.jsonl'


class TinyStudent(nn.Module):
    """Stand-in for TwoStreamYOLOX: the attributes semi_kd_runtime touches, a real YOLOXHead."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.stem = nn.Conv2d(3, 16, 3, padding=1)
        self.uncoupled_sonar_head = YOLOXHead(num_classes=3, in_channels=16, feat_channels=16,
                                              stacked_convs=1, strides=(8, 16, 32),
                                              train_cfg=dict(assigner=dict(type='SimOTAAssigner',
                                                                           center_radius=2.5)))
        self.loss_weights = {'uncoupled_sonar': 1.0}

    def extract_sonar_feat(self, image):
        x = self.stem(image)
        return [nn.functional.avg_pool2d(x, s) for s in (8, 16, 32)]


def samples(n, size=64):
    out = []
    for i in range(n):
        s = DetDataSample(metainfo=dict(img_shape=(size, size), sample_id=f's{i}'))
        s.gt_instances = InstanceData(bboxes=torch.tensor([[8. + i, 10., 30. + i, 28.]]),
                                      labels=torch.tensor([i % 3]))
        out.append(s)
    return out


def batch(n=4):
    image = torch.rand(n, 3, 64, 64, requires_grad=True)
    return image, {'sonar': image}, {'sonar': samples(n)}


def test_hard_loss_never_reads_unlabeled_boxes():
    model = TinyStudent()
    _, inputs, data = batch()
    labeled = torch.tensor([True, False, True, False])
    losses, _ = sk.masked_hard_loss(model, inputs, data, labeled)
    assert set(losses) == {'uncoupled_sonar/loss_cls', 'uncoupled_sonar/loss_bbox', 'uncoupled_sonar/loss_obj'}
    for i in (1, 3):     # move and relabel the unlabeled boxes: the loss must not change
        data['sonar'][i].gt_instances = InstanceData(bboxes=torch.tensor([[40., 40., 60., 60.]]),
                                                     labels=torch.tensor([(i + 1) % 3]))
    moved, _ = sk.masked_hard_loss(model, inputs, data, labeled)
    for k in losses:
        torch.testing.assert_close(losses[k], moved[k])


def test_hard_loss_gradient_skips_unlabeled_rows_without_bn_coupling():
    # in train mode BatchNorm batch statistics couple rows (same in every arm, no labels involved);
    # with BN frozen the hard loss must give the unlabeled images exactly zero gradient
    model = TinyStudent().eval()
    image, inputs, data = batch()
    losses, _ = sk.masked_hard_loss(model, inputs, data, torch.tensor([True, False, True, False]))
    sum(losses.values()).backward()
    per_row = image.grad.abs().flatten(1).sum(1)
    assert per_row[0] > 0 and per_row[2] > 0
    assert per_row[1] == 0 and per_row[3] == 0


def test_hard_loss_matches_labeled_only_subbatch():
    model = TinyStudent().eval()      # BN frozen so the sub-batch sees identical features
    _, inputs, data = batch()
    labeled = torch.tensor([True, False, True, False])
    masked, _ = sk.masked_hard_loss(model, inputs, data, labeled)
    sub_inputs = {'sonar': inputs['sonar'][[0, 2]]}
    sub_data = {'sonar': [data['sonar'][0], data['sonar'][2]]}
    direct, _ = sk.masked_hard_loss(model, sub_inputs, sub_data, torch.tensor([True, True]))
    for k in masked:
        torch.testing.assert_close(masked[k], direct[k], rtol=1e-4, atol=1e-4)


def test_all_unlabeled_batch_has_zero_hard_loss_and_backprops():
    model = TinyStudent()
    _, inputs, data = batch()
    losses, _ = sk.masked_hard_loss(model, inputs, data, torch.zeros(4, dtype=torch.bool))
    total = sum(losses.values())
    assert float(total) == 0
    total.backward()


def test_rank_responses_use_only_masked_rows():
    torch.manual_seed(1)
    so, sc = torch.randn(3, 5, requires_grad=True), torch.randn(3, 5, 3, requires_grad=True)
    to, tc = torch.randn(3, 5), torch.randn(3, 5, 3)
    counts = torch.tensor([5, 3, 4])
    mask = torch.tensor([False, True, True])
    base = sk.masked_rank_responses((so, sc, counts), (to, tc, counts), mask)
    to2, tc2 = to.clone(), tc.clone()
    to2[0], tc2[0] = 10, 10      # a labeled row's teacher must not matter
    other = sk.masked_rank_responses((so, sc, counts), (to2, tc2, counts), mask)
    torch.testing.assert_close(base['obj'], other['obj'])
    torch.testing.assert_close(base['cls'], other['cls'])
    (base['obj'] + base['cls']).backward()
    assert so.grad[0].abs().sum() == 0 and sc.grad[0].abs().sum() == 0
    assert so.grad[1].abs().sum() > 0 and sc.grad[2].abs().sum() > 0
    assert so.grad[1, 3:].abs().sum() == 0      # beyond K=min(counts) for row 1


def test_kd_weight_warmup():
    assert [sk.kd_weight(e, 5) for e in range(7)] == [0, 0, 0, 0, 0, 1, 1]
    assert sk.kd_weight(0, 0) == 1


class FakeTeacherHook(sk.SemiKDHook):
    def __init__(self, targets, **kw):
        super().__init__(object(), **kw)
        self._fixed = targets

    def teacher_forward(self, camera, ids):
        return self._fixed


def run_compute(hook, labeled, epoch):
    model = TinyStudent()
    _, inputs, data = batch()
    hook.labeled = torch.tensor(labeled)
    hook.epoch = epoch
    if hook.teacher is not None:
        n = 4
        hook.targets = ([s.sample_id for s in data['sonar']], hook._fixed)
    return hook.compute(model, inputs, data)


def teacher_targets(n=4, width=9):
    torch.manual_seed(2)
    return torch.full((n, width), 3.0), torch.randn(n, width, 3) * 3, torch.full((n,), width)


def test_none_arm_has_no_kd_terms():
    hook = sk.SemiKDHook(None, warmup_epochs=5)
    losses = run_compute(hook, [True, False, True, False], 10)
    assert not any(k.startswith('kd/') for k in losses)


def test_kd_is_zero_during_warmup_and_live_after():
    hook = FakeTeacherHook(teacher_targets(), warmup_epochs=5)
    early = run_compute(hook, [True, False, True, False], 4)
    assert float(early['kd/weight']) == 0 and float(early['kd/loss_obj']) == 0
    late = run_compute(hook, [True, False, True, False], 5)
    assert float(late['kd/weight']) == 1
    assert late['kd/loss_obj'].requires_grad and late['kd/loss_cls'].requires_grad


def test_obj_branch_keeps_cls_as_diagnostic_only():
    hook = FakeTeacherHook(teacher_targets(), warmup_epochs=0, branch='obj')
    losses = run_compute(hook, [False, False, True, False], 0)
    assert 'kd/loss_cls' not in losses and not losses['kd/diagnostic_cls'].requires_grad
    assert 'kd/loss_obj' in losses


@pytest.fixture(scope='module')
def pairs():
    with PAIRS.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def test_split_is_recording_level_stratified_and_frozen(pairs):
    s = split.build(pairs)
    assert s == split.build(pairs)
    train = {p['sample']: p for p in pairs if p['role'] == 'train'}
    assert len(s['labeled']) + len(s['unlabeled']) == len(train) == 2655
    assert not set(s['labeled']) & set(s['unlabeled'])
    lab_recs = {train[x]['recording'] for x in s['labeled']}
    unl_recs = {train[x]['recording'] for x in s['unlabeled']}
    assert lab_recs == set(s['labeled_recordings']) and not lab_recs & unl_recs
    for cls in (1, 2, 3):
        assert len({r for r in lab_recs if any(p['recording'] == r and p['category_id'] == cls
                                               for p in train.values())}) == split.PER_CLASS
    assert all(p['role'] == 'train' for p in (train[x] for x in s['labeled'] + s['unlabeled']))


def test_shuffled_camera_is_cross_recording_derangement(pairs):
    s = split.build(pairs)
    train = {p['sample']: p for p in pairs if p['role'] == 'train'}
    m = s['shuffled_camera']
    assert set(m) == set(m.values()) == set(s['unlabeled'])
    assert all(train[a]['recording'] != train[b]['recording'] for a, b in m.items())


# --- decision rules (run_sonar_semi_kd_2655.gate / summarize) -------------------------------------

def write_metrics(path, mAP, per_rec):
    path.mkdir(parents=True, exist_ok=True)
    pooled = {'mAP': mAP, 'AP50': mAP + .3, 'AP75': mAP, 'AR1': mAP}
    (path / 'metrics.json').write_text(json.dumps(dict(
        pooled=pooled, per_recording={r: {'metrics': {'mAP': v}} for r, v in per_rec.items()})))


def fake_root(tmp_path, paired_gain, shuffled_gain):
    import run_sonar_semi_kd_2655 as runner

    (tmp_path / 'protocol.md').write_text('plan')
    for seed in runner.SEEDS:
        for arm, gain in (('none', 0), ('paired', paired_gain[seed]), ('shuffled', shuffled_gain[seed])):
            base = 0.50
            write_metrics(tmp_path / f'seed-{seed}/{arm}/train/monitor_val_actual_raw_epoch050',
                          base + gain, {'r1': 0.4 + gain, 'r2': 0.6 + gain, 'r3': 0.5 + gain})
    return runner


def test_summarize_accepts_stable_paired_gain(tmp_path):
    runner = fake_root(tmp_path, {0: .03, 1: .025, 2: .02}, {0: 0., 1: -.01, 2: .005})
    report = runner.summarize(tmp_path)
    assert report['complete'] and report['verdict']['stable_cross_modal_gain']
    assert report['deltas_vs_none'][0]['paired']['recordings_up'] == 3


@pytest.mark.parametrize('paired,shuffled,failing', [
    ({0: .05, 1: .03, 2: -.001}, {0: 0, 1: 0, 2: 0}, 'paired_all_positive'),
    ({0: .015, 1: .015, 2: .015}, {0: 0, 1: 0, 2: 0}, 'paired_mean_at_least_2'),
    ({0: .03, 1: .03, 2: .03}, {0: .03, 1: .02, 2: .01}, 'shuffled_mean_not_above_half'),
])
def test_summarize_rejects(tmp_path, paired, shuffled, failing):
    runner = fake_root(tmp_path, paired, shuffled)
    verdict = runner.summarize(tmp_path)['verdict']
    assert not verdict[failing] and not verdict['stable_cross_modal_gain']


def test_gate_requires_room_between_scarce_and_full_labels(tmp_path):
    import run_sonar_semi_kd_2655 as runner

    write_metrics(tmp_path / 'seed-0/none/train/monitor_val_actual_raw_epoch050', 0.60, {})
    write_metrics(tmp_path / 'oracle', 0.651, {})
    assert runner.gate(tmp_path, tmp_path / 'oracle/metrics.json')['passed']
    write_metrics(tmp_path / 'oracle', 0.62, {})
    assert not runner.gate(tmp_path, tmp_path / 'oracle/metrics.json')['passed']
