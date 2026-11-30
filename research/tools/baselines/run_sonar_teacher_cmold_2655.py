"""Stage the acoustic release and run the Train2655 sonar YOLOX models."""

from argparse import ArgumentParser
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import random
from shutil import copyfile
import sys

from prepare_scene_baselines import CLASSES, dump, sha
from recording_repartition_runtime import M_SHA, read
from run_camera_teacher_6_2_2 import BATCH, COUNTS, EPOCHS, GPU, RECORDINGS, STEPS
from run_compact_sonar_s_student import CKPT_SHA


def stage(source, output, *, test=False):
    from PIL import Image

    freeze_path = source / 'freeze.json'
    frozen = read(freeze_path)
    assert frozen['split_pair_targets'] == {**COUNTS, 'test': 885}
    expected = frozen['manifest_sha256']
    counts = {'test': 885} if test else COUNTS
    recording_counts = {'test': 13} if test else RECORDINGS
    checked_roles = frozen['split_pair_targets'] if test else counts
    for name in ('pairs.jsonl', *(name for role in checked_roles for name in (f'{role}.txt', f'sonar_{role}_coco.json'))):
        assert sha(source / name) == expected[name], name
    with (source / 'pairs.jsonl').open(encoding='utf-8') as file:
        indexed = [row for row in map(json.loads, file) if row['role'] in checked_roles]
    assert len(indexed) == len({row['sample'] for row in indexed}) == sum(checked_roles.values())
    if test:
        test_rows = [row for row in indexed if row['role'] == 'test']
        development = [row for row in indexed if row['role'] != 'test']
        # COCO image IDs are local to each split. Sample IDs are checked above.
        for identity in (lambda row: row['recording'],
                         lambda row: row['sonar']['file_sha256'], lambda row: row['sonar']['pixel_sha256']):
            assert {identity(row) for row in test_rows}.isdisjoint(map(identity, development))
    pairs = {row['sample']: row for row in indexed if row['role'] in counts}
    assert len(pairs) == sum(counts.values())
    (output / 'sonar').mkdir(parents=True)
    members, ledger = {}, {}
    seen_recordings, seen_bytes, seen_pixels = set(), set(), set()
    for role, count in counts.items():
        coco = read(source / f'sonar_{role}_coco.json')
        members[role] = (source / f'{role}.txt').read_text(encoding='utf-8').splitlines()
        assert [im['sample'] for im in coco['images']] == members[role]
        assert [c['name'] for c in coco['categories']] == CLASSES
        anns = {a['image_id']: a for a in coco['annotations']}
        assert len(anns) == len(coco['annotations']) == len(coco['images']) == count
        recordings = {im['recording'] for im in coco['images']}
        assert len(recordings) == recording_counts[role] and not seen_recordings.intersection(recordings)
        seen_recordings.update(recordings)
        role_bytes, role_pixels, rows = set(), set(), []
        for im in coco['images']:
            sample = im['sample']
            pair = pairs[sample]
            sonar = pair['sonar']
            ann = anns[im['id']]
            assert (pair['role'], pair['recording'], pair['image_id']) == (role, im['recording'], im['id'])
            assert im['file_name'] == sonar['file_name']
            assert ann['category_id'] == pair['category_id'] in (1, 2, 3)
            relative = Path(sonar['file_name'])
            assert relative.parent.as_posix() == f'images/sonar/{role}' and relative.stem == sample
            original = source / relative
            assert sha(original) == sonar['file_sha256'], sample
            with Image.open(original) as image:
                assert image.size == (im['width'], im['height'])
                assert sha256(image.tobytes()).hexdigest() == sonar['pixel_sha256'], sample
            x, y, w, h = ann['bbox']
            assert 0 <= x < x + w <= im['width'] and 0 <= y < y + h <= im['height']
            name = f'sonar/{relative.name}'
            assert name not in ledger
            copyfile(original, output / name)
            ledger[name] = sonar['file_sha256']
            role_bytes.add(sonar['file_sha256'])
            role_pixels.add(sonar['pixel_sha256'])
            im['file_name'] = name
            rows.append(dict(sample_id=sample, recording=im['recording'], role=role, scene_id=im['scene'],
                             width=im['width'], height=im['height'], fp_camera=None, fp_sonar=name,
                             boxes_camera=[], labels_camera=[], boxes_sonar=[ann['bbox']],
                             labels_sonar=[ann['category_id'] - 1], coco_sonar_image_id=im['id'],
                             source_image_sha256=sonar['file_sha256'], deg_level='d0', deg_seed=0))
        assert not seen_bytes.intersection(role_bytes) and not seen_pixels.intersection(role_pixels)
        seen_bytes.update(role_bytes)
        seen_pixels.update(role_pixels)
        for kind, value in (('coco', coco), ('dataset', rows)):
            name = f'sonar-{role}-{kind}.json'
            dump(output / name, value)
            ledger[name] = sha(output / name)
    dump(output / 'files-sha256.json', ledger)
    dump(output / 'dataset-freeze.json', dict(counts=counts, membership=members, only_sonar_trainval=not test,
         source_freeze_sha256=sha(freeze_path), dataset_sha256=sha(output / 'files-sha256.json')))


def configure(args, camera_cfg, student, baseline, *, counts, steps):
    student.DATA, student.COUNTS, baseline.COUNTS = args.data, counts, counts
    args.modality = 'sonar'
    cfg, loader = student.configure(args)
    cfg.experiment_name = {'t': 'sonar-m-teacher-2655', 'c': 'camera-sonar-cmold-2655',
                           'a': 'sonar-only-student-2655', 'b': 'sonar-yolox-kd-2655'}[args.group]
    cfg.max_epochs = cfg.train_cfg.max_epochs = EPOCHS
    cfg.warmup_epochs = cfg.num_last_epochs = 0
    cfg.param_scheduler = []
    cfg.train_dataloader.update(num_workers=0, persistent_workers=False)
    cfg.optim_wrapper.clip_grad.error_if_nonfinite = True
    cfg.custom_imports.imports.append('scene_stratified_camera_runtime')
    cfg.custom_hooks.append(dict(type='SceneStratifiedLearningRateHook', total_updates=steps * EPOCHS))
    cfg.known_deviations.update(data=f"frozen 6:2:2 acoustic Train{counts['train']} Val{counts['val']}",
                                primary_weights='epoch50 actual raw')
    monitor = next(h for h in cfg.custom_hooks if h['type'] == 'WeakCoverageSonarValHook')
    monitor['expected_count'] = counts['val']
    val_spec = None
    if args.group == 't':
        for part in ('backbone', 'neck'):
            cfg.model[f'sonar_{part}'] = deepcopy(camera_cfg.model[f'camera_{part}'])
            cfg.model[f'sonar_{part}'].init_cfg.checkpoint = str(args.checkpoint)
        cfg.model.uncoupled_sonar_head = deepcopy(camera_cfg.model.camera_head)
        cfg.known_deviations.initialization = 'COCO-M backbone/neck, random acoustic head'
    elif args.group == 'c':
        assert cfg.model.data_preprocessor == camera_cfg.model.data_preprocessor
        assert cfg.model.test_cfg == camera_cfg.model.test_cfg
        val_spec = deepcopy(cfg.train_dataloader.to_dict())
        val_spec['dataset']['ann_file'] = str(args.data / 'sonar-val-dataset.json')
        val_spec['sampler']['shuffle'] = False
        camera_spec = deepcopy(camera_cfg.train_dataloader.dataset.to_dict())
        del camera_spec['type']
        camera_spec['ann_file'] = str(args.camera / 'data/camera-train-dataset.json')
        cfg.train_dataloader.dataset.update(type='RankKDTrainDataset', camera_dataset=camera_spec)
        cfg.custom_imports.imports.append('rank_kd_runtime')
        monitor.clear()
        monitor.update(type='RankKDSonarValHook', data_root=str(args.data), val_spec=val_spec,
                       expected_count=counts['val'], interval=10)
        cfg.known_deviations.distillation = 'CMOLD variable K, threshold 0.10, T=2, weights 0.5/0.5'
    elif args.group == 'b':
        cfg.known_deviations.distillation = 'same-grid MSE bbox, BCE objectness, class-axis KL, each weight 0.5'
    return cfg, loader, val_spec


def run(args, *, counts=COUNTS, a_preflight_reference=None):
    sys.path.insert(0, str(args.repo))
    import torch
    from mmengine.config import Config
    from mmengine.dataset import pseudo_collate
    from mmengine.hooks import Hook
    from mmengine.runner import Runner
    from mmengine.utils import import_modules_from_strings
    from mmdet.registry import MODELS
    from mmdet.utils import register_all_modules
    from aodet.torch_load_compat import trusted_torch_load
    from scene_baseline_runtime import equal_state, identified_state
    import run_compact_sonar_s_student as student
    import run_rank_kd_4787 as prior_cmold
    import run_scene_baseline as baseline

    assert torch.cuda.is_available() and torch.cuda.get_device_name(0) == GPU
    torch.set_num_threads(4)
    steps = ceil(counts['train'] / BATCH)
    tail = counts['train'] - (steps - 1) * BATCH
    assert sha(args.checkpoint) == (M_SHA if args.group == 't' else CKPT_SHA)
    frozen = read(args.data / 'dataset-freeze.json')
    ledger_path = args.data / 'files-sha256.json'
    assert frozen['counts'] == counts and frozen['only_sonar_trainval']
    assert sha(ledger_path) == frozen['dataset_sha256']
    ledger = read(ledger_path)
    assert len(ledger) == sum(counts.values()) + 4
    for name, digest in ledger.items():
        path = (args.data / name).resolve()
        assert path.is_relative_to(args.data) and sha(path) == digest, name

    camera_train = args.camera / 'train'
    camera_status = read(camera_train / 'status.json')
    assert camera_status['status'] == 'completed'
    assert camera_status['identity']['source_freeze_sha256'] == frozen['source_freeze_sha256']
    config_path = camera_train / 'resolved_config.py'
    camera_cfg = Config.fromfile(str(config_path), import_custom_modules=False)
    cfg, loader, val_spec = configure(args, camera_cfg, student, baseline, counts=counts, steps=steps)
    combination = args.experiment is not None
    if combination:
        from sonar_2655_combinations_runtime import CombinationKD, FusionHead, SonarMirror, preflight_combination

        cfg.experiment_name = args.experiment
        cfg.known_deviations.update(sonar_mirror=args.mirror_sonar, camera_multiview=args.camera_multiview,
                                    fusion_teacher=bool(args.fusion_weights))
        if args.audit_kd_targets:
            cfg.known_deviations.update(kd_branch=args.kd_branch, acoustic_rank_teacher=args.acoustic_rank_teacher,
                                        audit_actual_kd_targets=True)
    evidence = dict(name=cfg.experiment_name, gpu=GPU, counts=counts, steps_per_epoch=steps,
                    total_updates=EPOCHS * steps, dataset_sha256=frozen['dataset_sha256'],
                    source_freeze_sha256=frozen['source_freeze_sha256'], checkpoint_sha256=sha(args.checkpoint),
                    camera_config_sha256=sha(config_path), torch=str(torch.__version__), cuda=torch.version.cuda,
                    precision='FP32', seed=args.seed, batch=BATCH, epochs=EPOCHS)
    if args.group == 'c':
        camera_data = args.camera / 'data'
        camera_ledger = read(camera_data / 'files-sha256.json')
        assert sha(camera_data / 'files-sha256.json') == camera_status['identity']['camera_data_sha256']
        camera_index = camera_data / 'camera-train-dataset.json'
        assert sha(camera_index) == camera_ledger[camera_index.name]
        camera_rows = read(camera_index)
        sonar_rows = read(args.data / 'sonar-train-dataset.json')
        assert len(camera_rows) == len(sonar_rows) == counts['train']
        for camera_row, sonar_row in zip(camera_rows, sonar_rows, strict=True):
            assert (camera_row['sample_id'], camera_row['recording'], camera_row['labels_camera']) == (
                sonar_row['sample_id'], sonar_row['recording'], sonar_row['labels_sonar'])
            name = camera_row['fp_camera']
            assert sha(camera_data / name) == camera_ledger[name]
        raw_teacher = camera_train / 'raw_epoch_50.pth'
        assert sha(raw_teacher) == camera_status['raw_sha256']
        evidence.update(teacher_sha256=sha(raw_teacher), camera_data_sha256=camera_status['identity']['camera_data_sha256'])
    if args.group in ('a', 'b'):
        c_train = a_preflight_reference or args.reference / 'c/train'
        c_status = read(c_train / 'status.json')
        if a_preflight_reference:
            assert args.group == 'a' and c_status['status'] == 'preflight_passed'
            assert c_status['seed'] == args.seed and c_status['source_freeze_sha256'] == evidence['source_freeze_sha256']
            cfg.randomness.seed = args.seed
        else:
            assert c_status['status'] == 'completed'
        assert c_status['dataset_sha256'] == evidence['dataset_sha256']
        assert read(c_train / 'inputs.json')['evidence']['checkpoint_sha256'] == evidence['checkpoint_sha256']
        c_cfg = Config.fromfile(str(c_train / 'resolved_config.py'), import_custom_modules=False)
        for key in ('model', 'optim_wrapper', 'train_cfg', 'randomness'):
            assert cfg.to_dict()[key] == c_cfg.to_dict()[key], key
        c_val = next(h.val_spec for h in c_cfg.custom_hooks if h.type == 'RankKDSonarValHook')
        reference_loader = deepcopy(c_val.to_dict())
        reference_loader['dataset']['ann_file'] = str(args.data / 'sonar-train-dataset.json')
        reference_loader['sampler']['shuffle'] = True
        assert cfg.train_dataloader.to_dict() == reference_loader
        evidence.update(c_reference_run_sha256=c_status['run_sha256'])
    if args.group == 'b':
        t_train = args.reference / 't/train'
        t_status = read(t_train / 'status.json')
        assert (t_status['status'], t_status['completed_epochs'], t_status['updates']) == ('completed', EPOCHS, EPOCHS * steps)
        assert t_status['dataset_sha256'] == frozen['dataset_sha256']
        raw_teacher = t_train / 'raw_epoch_50.pth'
        assert sha(raw_teacher) == t_status['raw_sha256'] == args.teacher_sha
        teacher_cfg = Config.fromfile(str(t_train / 'resolved_config.py'), import_custom_modules=False)
        assert teacher_cfg.model.camera_head is None and teacher_cfg.model.fused_sonar_head is None
        assert teacher_cfg.model.data_preprocessor == cfg.model.data_preprocessor
        evidence.update(teacher_sha256=args.teacher_sha, teacher_config_sha256=sha(t_train / 'resolved_config.py'))
    if args.fusion_weights or args.acoustic_rank_teacher:
        assert args.group == 'c'
        t_train = args.reference / 't/train'
        t_status = read(t_train / 'status.json')
        sonar_raw_teacher = t_train / 'raw_epoch_50.pth'
        assert t_status['status'] == 'completed' and t_status['dataset_sha256'] == frozen['dataset_sha256']
        assert sha(sonar_raw_teacher) == t_status['raw_sha256'] == args.teacher_sha
        sonar_teacher_cfg = Config.fromfile(str(t_train / 'resolved_config.py'), import_custom_modules=False)
        evidence.update(acoustic_teacher_sha256=t_status['raw_sha256'])
        if args.fusion_weights:
            fusion_checkpoint = torch.load(args.fusion_weights, map_location='cpu', weights_only=True)
            assert fusion_checkpoint['acoustic_sha256'] == t_status['raw_sha256']
            assert fusion_checkpoint['optical_sha256'] == camera_status['raw_sha256']
            assert fusion_checkpoint['source_freeze_sha256'] == frozen['source_freeze_sha256']
            assert fusion_checkpoint['plan_sha256'] == sha(args.plan)
            assert fusion_checkpoint.get('acoustic_only', False) == args.acoustic_rank_teacher
            evidence.update(fusion_sha256=sha(args.fusion_weights))
    cfg.randomness.seed = args.seed
    semantic = cfg.to_dict()
    semantic.pop('work_dir')
    implementation = {path.name: sha(path) for path in sorted(Path(__file__).parent.glob('*.py'))}
    identity = dict(evidence=evidence, config=semantic, protocol_sha256=sha(args.plan), implementation=implementation)
    digest = sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()
    args.work_dir.mkdir(parents=True)
    cfg.dump(str(args.work_dir / 'resolved_config.py'))
    dump(args.work_dir / 'inputs.json', identity)
    destination = args.work_dir / 'status.json'
    status = dict(status='preparing', **evidence, run_sha256=digest, updates=0, completed_epochs=0)

    def save():
        temp = destination.with_suffix('.tmp')
        dump(temp, status)
        temp.replace(destination)

    class Progress(Hook):
        def after_train_iter(self, runner, batch_idx, **kwargs):
            step = runner.iter + 1
            if step == 1 or step % 20 == 0:
                status.update(updates=step, current_epoch=runner.epoch + 1)
                save()

        def after_train_epoch(self, runner):
            status.update(updates=runner.iter, completed_epochs=runner.epoch + 1)
            save()

    save()
    try:
        if args.mode == 'train':
            ready = read(args.work_dir.parent / 'preflight/status.json')
            assert ready['status'] == 'preflight_passed' and ready['run_sha256'] == digest
        register_all_modules()
        import_modules_from_strings(**cfg.custom_imports)
        with trusted_torch_load():
            runner = Runner.from_cfg(cfg)
            dl = runner.train_dataloader
            batches = list(dl.batch_sampler)
            assert len(dl.dataset) == counts['train'] and len(dl) == steps
            assert [len(batch) for batch in batches] == [BATCH] * (steps - 1) + [tail]
            assert sorted(i for batch in batches for i in batch) == list(range(counts['train']))
            kd = None
            mirror = SonarMirror(args.seed) if args.mirror_sonar else None
            if args.group == 'c':
                from rank_kd_runtime import RankKDHook, cmold_responses

                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    teacher = MODELS.build(camera_cfg.model)
                    saved = torch.load(raw_teacher, map_location='cpu', weights_only=True)
                    meta = saved['workflow_weight_identity']
                    assert meta['kind'] == 'raw' and meta['epoch'] == EPOCHS
                    assert meta['verified_against_live_models'] and meta['parent_sha256'] == camera_status['checkpoint_sha256']
                    teacher.load_state_dict(saved['state_dict'], strict=True)
                    teacher.cuda().requires_grad_(False).eval()
                diagnostic_indices = random.Random(0).sample(range(counts['train']), 32)
                if combination:
                    fusion = None
                    if args.fusion_weights or args.acoustic_rank_teacher:
                        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                            acoustic = MODELS.build(sonar_teacher_cfg.model)
                            source = torch.load(sonar_raw_teacher, map_location='cpu', weights_only=True)
                            identity = source['workflow_weight_identity']
                            assert (identity['kind'], identity['epoch'], identity['parent_sha256']) == (
                                'raw', EPOCHS, t_status['checkpoint_sha256'])
                            acoustic.load_state_dict(source['state_dict'], strict=True)
                            acoustic.cuda().requires_grad_(False).eval()
                            fusion_head = None
                            if args.fusion_weights:
                                fusion_head = FusionHead()
                                fusion_head.load_state_dict(fusion_checkpoint['head'], strict=True)
                                fusion_head.cuda().requires_grad_(False).eval()
                        fusion = (acoustic, fusion_head)
                    kd = CombinationKD(teacher, diagnostic_indices, args.camera_multiview, fusion,
                                       branch=args.kd_branch, acoustic_only=args.acoustic_rank_teacher,
                                       audit_targets=args.audit_kd_targets)
                else:
                    kd = RankKDHook(teacher, diagnostic_indices, response_fn=cmold_responses,
                                    minimum_objectness=prior_cmold.CMOLD_MIN_OBJECTNESS)
            if args.group == 'b':
                from sonar_response_kd_runtime import SonarResponseKDHook

                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    teacher = MODELS.build(teacher_cfg.model)
                    saved = torch.load(raw_teacher, map_location='cpu', weights_only=True)
                    meta = saved['workflow_weight_identity']
                    assert (meta['kind'], meta['epoch'], meta['parent_sha256']) == ('raw', EPOCHS, t_status['checkpoint_sha256'])
                    assert meta['verified_against_live_models']
                    teacher.load_state_dict(saved['state_dict'], strict=True)
                    teacher.cuda().requires_grad_(False).eval()
                teacher_head = teacher.uncoupled_sonar_head
                student_head = runner.model.uncoupled_sonar_head
                assert type(teacher_head) is type(student_head)
                assert teacher_head.prior_generator.strides == student_head.prior_generator.strides
                kd = SonarResponseKDHook(teacher)
            if args.mode == 'preflight':
                if args.group == 'c' and not combination:
                    prior_cmold.COUNTS, prior_cmold.STEPS = counts, steps
                    checks = prior_cmold.preflight(runner, kd, val_spec, args.checkpoint, args.work_dir)
                else:
                    checks = baseline.preflight(runner, loader, args, args.checkpoint, args.work_dir)
                    checks['first_epoch_sampler_sha256'] = sha256(json.dumps(batches).encode()).hexdigest()
                    for label, indices in (('full', batches[0]), ('tail', batches[-1])):
                        model = runner.model
                        model.train()
                        model.zero_grad(set_to_none=True)
                        batch = pseudo_collate([dl.dataset[i] for i in indices])
                        if mirror is not None:
                            original = deepcopy(batch)
                            flags = mirror.apply(batch, 0)
                            assert mirror.apply(batch, 0) == flags
                            for i, (image, sample) in enumerate(zip(batch['img_sonar'], batch['data_samples_sonar'], strict=True)):
                                import numpy as np

                                assert np.array_equal(image, original['img_sonar'][i])
                                torch.testing.assert_close(sample.gt_instances.bboxes, original['data_samples_sonar'][i].gt_instances.bboxes)
                            mirror.apply(batch, 0)
                            checks[f'{label}_mirrors'] = sum(flags)
                        targets = kd.targets_for_batch(batch) if args.group == 'c' else None
                        packed = model.data_preprocessor(batch, training=True)
                        assert packed['inputs']['camera'] is None
                        assert tuple(packed['inputs']['sonar'].shape) == (len(indices), 3, 640, 640)
                        inputs, samples = packed['inputs'], packed['data_samples']
                        if args.group == 'c':
                            assert len(targets) == (3 if args.camera_multiview else 1)
                            detection, soft = preflight_combination(model, kd, inputs, samples, targets)
                        elif kd is None:
                            detection, soft = model.loss(inputs, samples), {}
                        else:
                            detection, soft = kd.detection_with_kd(model, model.loss, inputs, samples)
                            head = tuple(model.uncoupled_sonar_head.parameters())
                            for value in soft.values():
                                gradients = torch.autograd.grad(value, head, retain_graph=True, allow_unused=True)
                                assert any(g is not None and torch.count_nonzero(g) for g in gradients)
                                assert all(g is None or torch.isfinite(g).all() for g in gradients)
                        loss, _ = model.parse_losses({**detection, **soft})
                        assert torch.isfinite(loss)
                        loss.backward()
                        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
                        if kd is not None:
                            assert all(p.grad is None and not p.requires_grad for p in kd.teacher.parameters())
                        checks[f'{label}_loss'] = float(loss.detach())
                        checks[f'{label}_hard_losses'] = {k: float(v.detach()) for k, v in detection.items()}
                        checks[f'{label}_kd_losses'] = {k: float(v.detach()) for k, v in soft.items()
                                                        if k.startswith('kd/loss_')}
                        checks[f'{label}_kd_diagnostics'] = {k: float(v.detach()) for k, v in soft.items()
                                                            if not k.startswith('kd/loss_')}
                checks.update(peak_cuda_mib=round(torch.cuda.max_memory_allocated() / 2**20),
                              reserved_cuda_mib=round(torch.cuda.max_memory_reserved() / 2**20), tail_batch=tail)
                status.update(status='preflight_passed', checks=checks)
            else:
                if mirror is not None:
                    runner.register_hook(mirror)
                if kd is not None:
                    runner.register_hook(kd)
                runner.register_hook(Progress(), priority='LOWEST')
                status.update(status='training', started_at=datetime.now(timezone.utc).isoformat())
                save()
                runner.train()
                final = args.work_dir / 'epoch_50.pth'
                saved = torch.load(final, map_location='cpu', weights_only=False)
                assert (saved['meta']['epoch'], saved['meta']['iter']) == (EPOCHS, EPOCHS * steps)
                weights = [identified_state(saved, kind) for kind in ('raw', 'ema')]
                assert not equal_state(*weights)
                checksum = sha(final)
                for kind, weights_for_kind in zip(('raw', 'ema'), weights, strict=True):
                    torch.save(dict(state_dict=weights_for_kind, workflow_weight_identity=dict(kind=kind, epoch=EPOCHS,
                               parent_sha256=checksum, verified_against_live_models=True)), args.work_dir / f'{kind}_epoch_50.pth')
                val = read(args.work_dir / 'monitor_val_actual_raw_epoch050/metrics.json')
                assert val['counts']['images'] == val['counts']['gt'] == counts['val']
                status.update(status='completed', checkpoint_sha256=checksum,
                              raw_sha256=sha(args.work_dir / 'raw_epoch_50.pth'), val_pooled=val['pooled'])
    except BaseException as exc:
        status.update(status='failed', error=repr(exc))
        raise
    finally:
        save()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('stage', 'stage-test', 'preflight', 'train'))
    parser.add_argument('--group', choices=('t', 'c', 'a', 'b'))
    parser.add_argument('--teacher-sha')
    parser.add_argument('--experiment')
    parser.add_argument('--seed', type=int, choices=(0, 1), default=0)
    parser.add_argument('--mirror-sonar', action='store_true')
    parser.add_argument('--camera-multiview', action='store_true')
    parser.add_argument('--kd-branch', choices=('both', 'obj', 'cls'), default='both')
    parser.add_argument('--acoustic-rank-teacher', action='store_true')
    parser.add_argument('--audit-kd-targets', action='store_true')
    for name in ('data', 'source', 'repo', 'checkpoint', 'camera', 'plan', 'work-dir', 'reference', 'fusion-weights'):
        parser.add_argument(f'--{name}', type=lambda p: Path(p).resolve())
    args = parser.parse_args()
    if args.kd_branch != 'both' or args.acoustic_rank_teacher or args.audit_kd_targets:
        assert args.group == 'c' and args.experiment and args.mirror_sonar and not args.camera_multiview
    if args.mode in ('stage', 'stage-test'):
        stage(args.source, args.data, test=args.mode == 'stage-test')
    else:
        run(args)


if __name__ == '__main__':
    main()
