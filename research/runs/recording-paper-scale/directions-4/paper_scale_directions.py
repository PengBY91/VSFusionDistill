"""Matched Train1800 continuation and CMHD loss pilots on one 5090."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F
from mmcv.transforms import BaseTransform
from mmengine.config import Config
from mmengine.hooks import EMAHook, Hook
from mmengine.registry import MODELS, TRANSFORMS
from mmengine.runner import Runner
from mmengine.utils import import_modules_from_strings

from prepare_scene_baselines import sha
from rank_kd_runtime import RankKDHook, RankKDSonarValHook
from recording_repartition_runtime import read, verify_trainval
from run_recording_repartition_student import CKPT_SHA, configure_a, configure_b
from scene_baseline_runtime import equal_state, identified_state
from scene_stratified_camera_runtime import SceneStratifiedLearningRateHook

ARMS = ('continued', 'bbox-weight', 'lateral-flip', 'cmhd-grid', 'normalized-cmhd-grid', 'normalized-gt-cmhd-grid', 'supervised-repeat')
STEPS = 225
HORIZON = 11250


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def digest_state(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@TRANSFORMS.register_module()
class PilotSonarLateralFlip(BaseTransform):
    """Apply a deterministic random lateral mirror in unpadded sonar pixels."""

    def __init__(self):
        self.rng = np.random.default_rng(0)
        self.visits = self.flips = 0

    def transform(self, results):
        self.visits += 1
        sonar = results['img_sonar']
        assert sonar.ndim == 3 and sonar.shape[2] == 3 and results.get('img_camera') is None
        if self.rng.random() < .5:
            self.flips += 1
            width = sonar.shape[1]
            results['img_sonar'] = sonar[:, ::-1].copy()
            results['boxes_sonar'] = [[width - x - w, y, w, h]
                                      for x, y, w, h in results['boxes_sonar']]
        height, width = sonar.shape[:2]
        assert all(0 <= x < x + w <= width and 0 <= y < y + h <= height
                   for x, y, w, h in results['boxes_sonar'])
        return results


class CMHDGridHook(RankKDHook):
    """Compare corresponding FPN locations with a frozen confidence mask."""

    def __init__(self, teacher, *, normalized=False, gt_only=False):
        super().__init__(teacher, [])
        self.normalized = normalized
        self.gt_only = gt_only
        self.counts = torch.zeros(4, device='cuda', dtype=torch.int64)
        self.pairs = 0

    @torch.no_grad()
    def teacher_forward(self, batch, sample_ids, diagnostic=False):
        packed = self.teacher.data_preprocessor(batch, training=False)
        samples = packed['data_samples']['camera']
        assert [sample.sample_id for sample in samples] == list(sample_ids)
        teacher = self.teacher.camera_head(self.teacher.extract_camera_feat(packed['inputs']['camera']))
        return teacher, samples

    def before_train(self, runner):
        model = runner.model
        original = model.loss
        head = model.uncoupled_sonar_head
        strides = head.prior_generator.strides
        assert strides == [(8, 8), (16, 16), (32, 32)]

        def loss(inputs, samples):
            captured = []
            handle = head.register_forward_hook(lambda module, args, output: captured.append(output))
            try:
                losses = original(inputs, samples)
            finally:
                handle.remove()
            ids, (teacher, camera) = self.targets
            sonar = samples['sonar']
            assert list(ids) == [sample.sample_id for sample in sonar] and inputs['camera'] is None
            assert len(captured) == 1
            student = captured[0]
            ref = student[2][0]
            obj_total = ref.new_zeros(())
            cls_total = ref.new_zeros(())
            counts = self.counts.new_zeros(4)
            camera_hw = ref.new_tensor([s.img_shape for s in camera])[:, :, None, None]
            sonar_hw = ref.new_tensor([s.img_shape for s in sonar])[:, :, None, None]
            bounds = torch.cat([s.gt_instances.bboxes for s in sonar]).view(-1, 4, 1, 1)
            assert len(bounds) == len(sonar)
            for i, (sx, sy) in enumerate(strides):
                sc, so = student[0][i], student[2][i]
                tc, to = teacher[0][i], teacher[2][i]
                assert sc.shape == tc.shape and so.shape == to.shape
                h, w = so.shape[-2:]
                x = (torch.arange(w, device=so.device) + .5)[None, None, :] * sx
                y = (torch.arange(h, device=so.device) + .5)[None, :, None] * sy
                score = to.sigmoid().squeeze(1) * tc.sigmoid().amax(dim=1)
                confident = (score > .5) & (x < camera_hw[:, 1]) & (y < camera_hw[:, 0])
                sonar_valid = (x < sonar_hw[:, 1]) & (y < sonar_hw[:, 0])
                if self.normalized:
                    gx = (x / sonar_hw[:, 1]) * (2 * camera_hw[:, 1] / (w * sx)) - 1
                    gy = (y / sonar_hw[:, 0]) * (2 * camera_hw[:, 0] / (h * sy)) - 1
                    coord = torch.stack(torch.broadcast_tensors(gx, gy), dim=-1)
                    class_count = tc.shape[1]
                    mapped = F.grid_sample(torch.cat([tc, to], dim=1), coord, mode='bilinear',
                                           align_corners=False, padding_mode='border')
                    tc, to = mapped.split([class_count, 1], dim=1)
                    score = to.sigmoid().squeeze(1) * tc.sigmoid().amax(dim=1)
                    valid = (score > .5) & sonar_valid
                else:
                    valid = confident & sonar_valid
                in_box = valid & (x >= bounds[:, 0]) & (x < bounds[:, 2]) & (
                    y >= bounds[:, 1]) & (y < bounds[:, 3])
                active = in_box if self.gt_only else valid
                counts += torch.stack([confident.sum(), valid.sum(), in_box.sum(), active.sum()])
                obj_total += (F.binary_cross_entropy_with_logits(
                    so.squeeze(1), to.sigmoid().squeeze(1), reduction='none') * active).sum()
                cls_total += (F.kl_div(sc.log_softmax(1), tc.softmax(1),
                                       reduction='none').sum(1) * active).sum()
            self.counts += counts
            self.pairs += len(ids)
            denom = counts[3].to(dtype=ref.dtype) + 1e-6
            losses.update({'kd/loss_obj': .5 * obj_total / denom, 'kd/loss_cls': .1 * cls_total / denom})
            if not torch.isfinite(sum(losses.values())):
                raise FloatingPointError("Nonfinite supervised or KD loss")
            return losses

        model.loss = loss

    def after_train_epoch(self, runner):
        location_count = dict(zip(('camera_confident', 'both_valid', 'inside_sonar_gt', 'loss_locations'),
                                  self.counts.tolist()))
        write(Path(runner.work_dir) / f'grid-epoch-{runner.epoch + 1:02}.json',
              dict(pairs=self.pairs, **location_count))
        self.pairs = 0
        self.counts.zero_()


def run(args):
    sys.path.insert(0, str(args.repo))
    import aodet.datasets, aodet.models, aodet.engine
    from aodet.torch_load_compat import trusted_torch_load

    sys.modules['paper_scale_directions'] = sys.modules[__name__]
    assert torch.cuda.get_device_name(0) == 'NVIDIA GeForce RTX 5090 D v2'
    torch.set_num_threads(8)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    frozen = verify_trainval(args.data, require_test=False)
    selection = read(args.manifest)
    prior = read(args.reference / 'status.json')
    contract = read(args.reference / 'training-contract.json')
    assert prior['status'] == 'completed' and prior['updates'] == 4500 and prior['completed_epochs'] == 20
    assert prior['manifest_sha256'] == sha(args.manifest)
    assert prior['source_freeze_sha256'] == selection['source_freeze_sha256'] == frozen['source_freeze_sha256']
    assert prior['dataset_sha256'] == frozen['dataset_sha256']
    assert prior['gpu'] == torch.cuda.get_device_name(0)
    assert prior['torch'] == torch.__version__ and prior['cuda'] == torch.version.cuda
    assert prior['schedule_updates'] == HORIZON and sha(args.checkpoint) == CKPT_SHA
    assert all(sha(args.data / file) == value for file, value in selection['files'].items())
    assert sha(args.plan) == args.plan_sha256

    gt_only = args.arm == 'normalized-gt-cmhd-grid'
    normalized = gt_only or args.arm == 'normalized-cmhd-grid'
    dense = normalized or args.arm == 'cmhd-grid'
    fresh = dense or args.arm == 'supervised-repeat'
    start, end = (0, 20) if fresh else (20, 25)
    cfg, _ = configure_a(args)
    val = deepcopy(cfg.train_dataloader.to_dict())
    val['dataset']['ann_file'] = str(args.data / 'sonar-val-dataset.json')
    val['sampler']['shuffle'] = False
    teacher = kd = None
    if dense:
        teacher_status = read(args.teacher.parent / 'status.json')
        assert teacher_status['status'] == 'completed' and teacher_status['completed_epochs'] == 50
        assert sha(args.teacher) == teacher_status['raw_sha256']
        assert teacher_status['manifest_sha256'] == selection['candidate_manifest_sha256']
        assert teacher_status['source_freeze_sha256'] == frozen['source_freeze_sha256']
        assert teacher_status['identity']['candidate'] == 'uniform'
        teacher_cfg = Config.fromfile(str(args.teacher.parent / 'resolved_config.py'), import_custom_modules=False)
        cfg, val = configure_b(args, cfg, teacher_cfg)
        assert cfg.model.data_preprocessor == teacher_cfg.model.data_preprocessor
    for loader in (cfg.train_dataloader, val):
        loader.update(num_workers=0, persistent_workers=False)
    ids = set(selection['sample_ids'])
    rows = read(args.data / 'sonar-train-dataset.json')
    indices = [i for i, row in enumerate(rows) if row['sample_id'] in ids]
    assert [rows[i]['sample_id'] for i in indices] == selection['sample_ids']
    assert len(indices) == len(ids) == 1800
    cfg.train_dataloader.dataset.indices = indices
    if dense:
        camera = read(args.data / 'camera-train-dataset.json')
        cfg.train_dataloader.dataset.camera_dataset.indices = [
            i for i, row in enumerate(camera) if row['sample_id'] in ids]
    cfg.experiment_name = 'paper-scale-directions-' + args.arm
    cfg.max_epochs = cfg.train_cfg.max_epochs = end
    cfg.default_hooks.checkpoint.update(interval=5 if start else 10, max_keep_ckpts=1)
    cfg.custom_hooks = [h for h in cfg.custom_hooks if h['type'] not in (
        'WeakCoverageSonarValHook', 'RankKDSonarValHook', 'SceneStratifiedLearningRateHook')]
    assert cfg.test_dataloader is cfg.test_evaluator is cfg.test_cfg is None
    if start:
        parent = args.reference / 'epoch_20.pth'
        assert sha(parent) == prior['checkpoint_sha256']
        cfg.load_from, cfg.resume = str(parent), True
    if args.arm == 'lateral-flip':
        cfg.custom_imports.imports.append('paper_scale_directions')
        cfg.train_dataloader.dataset.pipeline.insert(1, dict(type='PilotSonarLateralFlip'))
    args.output.mkdir(parents=True)
    cfg.dump(str(args.output / 'resolved_config.py'))
    status = dict(status='preparing', arm=args.arm, start_epoch=start, end_epoch=end,
                  planned_updates=(end-start)*STEPS, schedule_updates=HORIZON,
                  manifest_sha256=sha(args.manifest), plan_sha256=args.plan_sha256,
                  dataset_sha256=frozen['dataset_sha256'], test_content_read=False,
                  reference_checkpoint_sha256=prior['checkpoint_sha256'])
    status_path = args.output / 'status.json'
    write(status_path, status)

    class Schedule(SceneStratifiedLearningRateHook):
        def after_train(self, runner):
            assert runner.iter == end * STEPS
            assert all(abs(g['lr'] - self.value(runner.iter - 1)) < 1e-14
                       for g in runner.optim_wrapper.optimizer.param_groups)

    schedule = Schedule(HORIZON)

    def ema(runner):
        hook, = (h for h in runner.hooks if isinstance(h, EMAHook))
        return hook.ema_model

    class Measure(Hook):
        priority = 85

        def before_train(self, runner):
            assert runner.epoch == start and runner.iter == start * STEPS and runner.seed == 0
            if start:
                saved = torch.load(parent, map_location='cpu', weights_only=False)
                assert equal_state(runner.model.state_dict(), identified_state(saved, 'raw'))
                assert ema(runner).steps.item() == runner.iter
                assert equal_state(ema(runner).module.state_dict(), identified_state(saved, 'ema'))
                actual = runner.optim_wrapper.state_dict()
                expected = saved['optimizer']
                assert actual['param_groups'] == expected['param_groups']
                assert actual['state'] and actual['state'].keys() == expected['state'].keys()
                assert all(equal_state(actual['state'][k], v) for k, v in expected['state'].items())
                assert abs(actual['param_groups'][0]['lr'] - schedule.value(runner.iter - 1)) < 1e-14
                status.update(restored_raw=True, restored_ema=True, restored_optimizer=True)
            else:
                assert digest_state(runner.model.state_dict()) == contract['initial_student_sha256']
            assert runner.model.uncoupled_sonar_head.loss_bbox.loss_weight == 5.
            if args.arm == 'bbox-weight':
                runner.model.uncoupled_sonar_head.loss_bbox.loss_weight = 10.
            status.update(status='training', completed_epoch=start,
                          bbox_weight=runner.model.uncoupled_sonar_head.loss_bbox.loss_weight)
            write(status_path, status)

        def before_train_epoch(self, runner):
            assert runner.iter == runner.epoch * STEPS
            signature = hashlib.sha256(json.dumps(list(runner.train_dataloader.batch_sampler)).encode()).hexdigest()
            assert signature == sampler[runner.epoch]

        def after_train_epoch(self, runner):
            epoch = runner.epoch + 1
            if epoch == end or (fresh and epoch == 10):
                hook = RankKDSonarValHook(args.data, val, 1045, interval=1)
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    hook.after_train_epoch(runner)
                    if start and epoch == end:
                        path = args.output / 'ema'
                        path.mkdir()
                        hook.after_train_epoch(SimpleNamespace(epoch=runner.epoch, model=ema(runner).module,
                                                              work_dir=str(path)))
                assert read(args.output / f'monitor_val_actual_raw_epoch{epoch:03}/metrics.json')[
                    'counts']['images'] == 1045
            status['completed_epoch'] = epoch
            write(status_path, status)

    try:
        import_modules_from_strings(**cfg.custom_imports)
        with trusted_torch_load():
            runner = Runner.from_cfg(cfg)
            dl = runner.train_dataloader
            dataset = dl.dataset
            assert len(dl) == STEPS and len(dataset) == 1800
            assert [r['sample_id'] for r in dataset.data_list] == selection['sample_ids']
            sampler = []
            for epoch in range(end):
                dl.sampler.set_epoch(epoch)
                batches = list(dl.batch_sampler)
                assert len(batches) == STEPS and all(len(batch) == 8 for batch in batches)
                assert sorted(i for batch in batches for i in batch) == list(range(1800))
                sampler.append(hashlib.sha256(json.dumps(batches).encode()).hexdigest())
            assert sampler[:20] == contract['sampler_sha256_by_epoch']
            write(args.output / 'sampler.json', sampler)
            dl.sampler.set_epoch(start)
            if dense:
                assert set(dataset.camera_indices) == ids
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    teacher = MODELS.build(teacher_cfg.model)
                    saved = torch.load(args.teacher, map_location='cpu', weights_only=True)
                    identity = saved['workflow_weight_identity']
                    assert identity['kind'] == 'raw' and identity['parent_sha256'] == teacher_status['checkpoint_sha256']
                    teacher.load_state_dict(saved['state_dict'], strict=True)
                    teacher.cuda().eval().requires_grad_(False)
                kd = CMHDGridHook(teacher, normalized=normalized, gt_only=gt_only)
                teacher_digest = digest_state(teacher.state_dict())
                status['teacher_sha256'] = teacher_status['raw_sha256']
                runner.register_hook(kd)
            runner.register_hook(schedule)
            runner.register_hook(Measure())
            runner.train()
            assert teacher is None or digest_state(teacher.state_dict()) == teacher_digest
            final = args.output / f'epoch_{end}.pth'
            saved = torch.load(final, map_location='cpu', weights_only=False)
            assert saved['meta']['epoch'] == end and saved['meta']['iter'] == end * STEPS
            assert saved['ema_state_dict']['steps'].item() == end * STEPS
            assert equal_state(runner.model.state_dict(), identified_state(saved, 'raw'))
            assert equal_state(ema(runner).module.state_dict(), identified_state(saved, 'ema'))
            status.update(status='completed', updates=(end-start)*STEPS, global_updates=end*STEPS,
                          checkpoint_sha256=sha(final), raw_tensor_sha256=digest_state(identified_state(saved, 'raw')),
                          first_lr=schedule.value(start*STEPS), last_lr=schedule.value(end*STEPS-1))
            if args.arm == 'lateral-flip':
                transform = next(t for t in dataset.pipeline.transforms if isinstance(t, PilotSonarLateralFlip))
                assert transform.visits == (end-start) * 1800
                status.update(lateral_flip_visits=transform.visits, lateral_flips=transform.flips)
    except BaseException as error:
        status.update(status='failed', error=repr(error))
        raise
    finally:
        write(status_path, status)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('arm', choices=ARMS)
    for name in ('repo', 'data', 'output', 'checkpoint', 'reference', 'manifest', 'teacher', 'plan'):
        p.add_argument('--' + name, required=True, type=lambda value: Path(value).resolve())
    p.add_argument('--plan-sha256', required=True)
    args = p.parse_args()
    args.teacher_config = args.teacher.parent / 'resolved_config.py'
    run(args)
