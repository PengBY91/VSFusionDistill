"""Train matched COCO-initialized camera-M candidates, with a fixed Val protocol."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter

from prepare_scene_baselines import CLASSES, dump, sha
from recording_repartition_runtime import M_SHA


TRAIN_COUNT = 1800
VAL_COUNT = 1045
SUBSET_COUNT = 600
BATCH_SIZE = 8
STEPS = TRAIN_COUNT // BATCH_SIZE
SCHEDULE_EPOCHS = 50
PILOT_EPOCHS = 20
VAL_EPOCHS = (10, 20, 30, 40, 50)
GPUS = {'5090': 'NVIDIA GeForce RTX 5090 D v2', '5060': 'NVIDIA GeForce RTX 5060 Ti'}
CANDIDATES = ('uniform', 'optical-quality', 'quality-coverage')
LIMITED_FILTER = 'limited-filter'
METADATA = ('camera-train-dataset.json', 'camera-val-dataset.json', 'camera-val-coco.json')
SOURCE_FREEZE_SHA = '82753b117cbc0b32f34f95d8696467005188fa0b4ddd159fb9c11afd43568599'
TRAINVAL_LEDGER_SHA = '11c51198662901ea62af9b35cb1284c2b860d57e84f9d83414ed5f6c4ff9e4a9'


def read(path):
    return json.loads(path.read_bytes())


def write(path, payload):
    temporary = path.with_suffix('.tmp')
    dump(temporary, payload)
    temporary.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


def inputs(data, manifest):
    spec = read(manifest)
    frozen = read(data / 'dataset-freeze.json')
    assert spec['source_freeze_sha256'] == frozen['source_freeze_sha256'] == SOURCE_FREEZE_SHA
    ledger = data / 'files-sha256.json'
    assert sha(ledger) == frozen['dataset_sha256'] == TRAINVAL_LEDGER_SHA
    ledger = read(ledger)
    assert set(spec['files']) == set(METADATA)
    for path in METADATA:
        assert sha(data / path) == spec['files'][path] == ledger[path], path
    train, val, coco = (read(data / path) for path in METADATA)
    train_ids = {row['sample_id'] for row in train}
    val_by_sample = {row['sample_id']: row for row in val}
    assert len(train_ids) == len(train) == frozen['counts']['train'] == 3872
    assert len(val_by_sample) == len(val) == frozen['counts']['val'] == VAL_COUNT
    assert train_ids.isdisjoint(val_by_sample)
    assert {row['recording'] for row in train}.isdisjoint(row['recording'] for row in val)
    for role, rows in [('train', train), ('val', val)]:
        for row in rows:
            camera = Path(row['fp_camera'])
            assert row['role'] == role and row['fp_sonar'] is None
            assert camera.parent == Path('camera') and camera.stem == row['sample_id']
            assert ledger[camera.as_posix()] == row['source_image_sha256']
            assert len(row['labels_camera']) == len(row['boxes_camera']) == 1
    assert len(coco['images']) == len(coco['annotations']) == VAL_COUNT
    assert [category['name'] for category in coco['categories']] == CLASSES
    annotations = {row['image_id']: row for row in coco['annotations']}
    for image in coco['images']:
        row = val_by_sample[image['sample']]
        annotation = annotations[image['id']]
        assert image['id'] == row['coco_camera_image_id'] and image['file_name'] == row['fp_camera']
        assert [annotation['category_id'] - 1] == row['labels_camera']
        assert [annotation['bbox']] == row['boxes_camera']
    subset = spec['val600_sample_ids']
    assert len(subset) == len(set(subset)) == SUBSET_COUNT
    subset_rows = [val_by_sample[sample] for sample in subset]
    assert Counter(row['labels_camera'][0] for row in subset_rows) == {0: 200, 1: 200, 2: 200}
    assert {row['recording'] for row in subset_rows} == {row['recording'] for row in val}
    candidate_names = set(spec['candidates'])
    assert candidate_names in (set(CANDIDATES), {LIMITED_FILTER})
    train_indices = {}
    for candidate, selection in spec['candidates'].items():
        selected = set(selection['sample_ids'])
        assert len(selected) == len(selection['sample_ids']) == TRAIN_COUNT
        assert selected <= train_ids
        indices = [i for i, row in enumerate(train) if row['sample_id'] in selected]
        assert Counter(train[i]['labels_camera'][0] for i in indices) == {0: 600, 1: 600, 2: 600}
        train_indices[candidate] = indices
    assert len({tuple(ids) for ids in train_indices.values()}) == len(candidate_names)
    return train, val, train_indices, [row['coco_camera_image_id'] for row in subset_rows]


def stage(args):
    """Build a separate alias with only verified Train/Val camera data."""
    train, val, _, _ = inputs(args.data, args.manifest)
    args.output.mkdir(parents=True)
    (args.output / 'camera').mkdir()
    for name in (*METADATA, 'dataset-freeze.json', 'files-sha256.json'):
        shutil.copyfile(args.data / name, args.output / name)
    for row in train + val:
        name = row['fp_camera']
        source = args.data / name
        assert sha(source) == row['source_image_sha256'], name
        target = args.output / name
        if args.copy_images:
            shutil.copyfile(source, target)
            assert sha(target) == row['source_image_sha256'], name
        else:
            os.link(source, target)
    dump(args.output / 'camera-trainval-only.json', dict(
        train_count=len(train), val_count=len(val), manifest_sha256=sha(args.manifest),
        source_freeze_sha256=SOURCE_FREEZE_SHA, test_content_read=False,
    ))


def score_subset(data, metric_dir, image_ids, modality='camera'):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'analysis'))
    from recording_repartition_report import load_scope, metrics

    gt, detections, predictions = load_scope(data, 'val', modality, metric_dir)
    ids = set(image_ids)
    categories = gt.dataset['categories']
    by_recording = {}
    for image in gt.dataset['images']:
        if image['id'] in ids:
            by_recording.setdefault(image['recording'], set()).add(image['id'])
    by_class = {cat['name']: metrics(gt, detections, ids=ids, cats=[cat['id']]) for cat in categories}
    per_recording = {}
    for recording, rec_ids in sorted(by_recording.items()):
        cats = {a['category_id'] for a in gt.dataset['annotations'] if a['image_id'] in rec_ids}
        per_recording[recording] = dict(images=len(rec_ids), metrics=metrics(gt, detections, ids=rec_ids, cats=cats))
    return dict(pooled=metrics(gt, detections, ids=ids), per_class=by_class, per_recording=per_recording,
                counts=dict(images=len(ids), gt=sum(a['image_id'] in ids for a in gt.dataset['annotations']),
                            predictions=sum(p['image_id'] in ids for p in predictions)),
                source_predictions_sha256=sha(metric_dir / 'predictions.json'))


def run(args, training_indices, subset_ids):
    assert sha(args.checkpoint) == M_SHA
    isolated = read(args.data / 'camera-trainval-only.json')
    assert isolated['test_content_read'] is False and isolated['manifest_sha256'] == sha(args.manifest)
    sys.path.insert(0, str(args.repo))
    import torch
    from mmengine.hooks import EMAHook, Hook
    from mmengine.runner import Runner
    from mmengine.utils import import_modules_from_strings
    from aodet.torch_load_compat import trusted_torch_load
    import run_cmhd50_camera_m_teacher_lrfix as recipe
    import run_scene_baseline as baseline
    from scene_baseline_runtime import equal_state, identified_state
    from scene_stratified_camera_runtime import SceneStratifiedLearningRateHook

    assert torch.cuda.is_available() and torch.cuda.get_device_name(0) == GPUS[args.gpu]
    torch.set_num_threads(4)
    args.work_dir, args.modality = args.output, 'camera'
    recipe.DATA, recipe.COUNTS = args.data, {'train': TRAIN_COUNT, 'val': VAL_COUNT}
    baseline.COUNTS = recipe.COUNTS
    cfg, loader = recipe.configure(args)
    training = args.stage in ('train', 'benchmark')
    benchmarking = args.stage == 'benchmark'
    resumed = args.resume_from is not None
    epochs = SCHEDULE_EPOCHS if resumed else PILOT_EPOCHS
    cfg.experiment_name = f'recording_paper_scale_camera_m_{args.candidate}'
    cfg.max_epochs = cfg.train_cfg.max_epochs = epochs
    cfg.default_hooks.checkpoint.update(interval=10, max_keep_ckpts=-1, save_last=True)
    cfg.custom_hooks = [hook for hook in cfg.custom_hooks
                        if hook['type'] not in ('CMHD50LearningRateHook', 'WeakCoverageTeacherValHook')]
    cfg.custom_imports.imports.remove('cmhd50_runtime')
    cfg.train_dataloader.dataset.indices = training_indices
    cfg.train_dataloader.update(num_workers=0, persistent_workers=False)
    cfg.known_deviations.update(data='1800 camera pairs; fixed Val1045 and nested Val600; no Test loader',
                                learning_rate='prefix of 11250-update cosine',
                                primary_weights='fixed milestones, actual raw verified against live weights')
    assert cfg.test_dataloader is cfg.test_evaluator is cfg.test_cfg is None
    assert cfg.model.test_cfg.score_thr == .01 and cfg.model.test_cfg.nms.iou_threshold == .65
    assert cfg.model.test_cfg.max_per_img == 100

    identity = dict(name=cfg.experiment_name, candidate=args.candidate, manifest_sha256=sha(args.manifest),
                    plan_sha256=sha(args.plan), source_freeze_sha256=SOURCE_FREEZE_SHA,
                    initialization_sha256=M_SHA, torch=torch.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(0), seed=0, batch=BATCH_SIZE, steps_per_epoch=STEPS,
                    schedule_updates=STEPS * SCHEDULE_EPOCHS, test_content_read=False,
                    implementation_sha256={p.name: sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))},
                    source_sha256={p.relative_to(args.repo).as_posix(): sha(p)
                                   for name in ('aodet', 'configs') for p in sorted((args.repo / name).rglob('*.py'))})
    if args.gpu == '5060':
        identity['cuda_allocator'] = os.environ.get('PYTORCH_CUDA_ALLOC_CONF', 'default')
    if args.reference_status:
        reference = read(args.reference_status)
        assert reference['status'] == 'completed' and reference['completed_epochs'] == PILOT_EPOCHS
        primary = reference['identity']
        assert primary['candidate'] == 'uniform'
        assert primary['manifest_sha256'] == read(args.manifest)['primary_manifest_sha256']
        for field in ('gpu', 'torch', 'cuda', 'seed', 'batch', 'steps_per_epoch', 'schedule_updates',
                      'source_freeze_sha256', 'initialization_sha256', 'source_sha256'):
            assert identity[field] == primary[field], field
        identity['reference_initial_model_sha256'] = reference['initial_model_sha256']
    if training:
        preflight = read(args.preflight / 'status.json')
        assert preflight['status'] == 'preflight_passed' and preflight['identity'] == identity
    if resumed:
        previous = read(args.resume_from.parent / 'status.json')
        assert previous['status'] == 'completed' and previous['identity'] == identity
        assert previous['completed_epochs'] == PILOT_EPOCHS and previous['updates'] == PILOT_EPOCHS * STEPS
        assert sha(args.resume_from) == previous['checkpoint_sha256']
        cfg.load_from, cfg.resume = str(args.resume_from), True

    class PrefixSchedule(SceneStratifiedLearningRateHook):
        def after_train(self, runner):
            assert runner.iter == STEPS * epochs
            assert all(abs(g['lr'] - self.value(runner.iter - 1)) < 1e-14
                       for g in runner.optim_wrapper.optimizer.param_groups)

    schedule = PrefixSchedule(STEPS * SCHEDULE_EPOCHS)
    args.output.mkdir(parents=True)
    cfg.dump(str(args.output / 'resolved_config.py'))
    status_path = args.output / 'status.json'
    progress = dict(status='preparing', identity=identity, stage=args.stage, epochs=epochs,
                    train_images=TRAIN_COUNT, val_images=VAL_COUNT, val600_images=SUBSET_COUNT,
                    completed_epochs=0, started_at=now(), manifest_sha256=identity['manifest_sha256'],
                    source_freeze_sha256=SOURCE_FREEZE_SHA, test_content_read=False)
    write(status_path, progress)

    def val_loader():
        spec = loader('val', False)
        spec.update(num_workers=0, persistent_workers=False)
        built = Runner.build_dataloader(spec, seed=0)
        assert len(built.dataset) == VAL_COUNT
        return built

    class Measure(Hook):
        priority = 80

        def before_train(self, runner):
            if resumed:
                saved = torch.load(args.resume_from, map_location='cpu', weights_only=False)
                assert runner.epoch == saved['meta']['epoch'] == PILOT_EPOCHS
                assert runner.iter == saved['meta']['iter'] == PILOT_EPOCHS * STEPS
                assert runner.seed == saved['meta']['seed'] == 0
                assert equal_state(runner.model.state_dict(), identified_state(saved, 'raw'))
                ema = next(hook for hook in runner.hooks if isinstance(hook, EMAHook)).ema_model
                assert ema.steps.item() == runner.iter and equal_state(ema.module.state_dict(), identified_state(saved, 'ema'))
                state = runner.optim_wrapper.state_dict()
                assert state['param_groups'] == saved['optimizer']['param_groups']
                assert state['state'] and state['state'].keys() == saved['optimizer']['state'].keys()
                assert all(equal_state(state['state'][i], expected) for i, expected in saved['optimizer']['state'].items())
                progress.update(completed_epochs=PILOT_EPOCHS, resumed_updates=runner.iter,
                                parent_checkpoint_sha256=previous['checkpoint_sha256'])
            else:
                expected = torch.load(args.checkpoint, map_location='cpu', weights_only=True)['state_dict']
                for part in ('backbone', 'neck'):
                    actual = getattr(runner.model, f'camera_{part}').state_dict()
                    assert all(torch.equal(value.cpu(), expected[f'{part}.{name}']) for name, value in actual.items())
                digest = hashlib.sha256()
                for key, value in sorted(runner.model.state_dict().items()):
                    digest.update(key.encode())
                    digest.update(value.detach().cpu().contiguous().numpy().tobytes())
                initial_model = digest.hexdigest()
                if args.reference_status:
                    assert identity['reference_initial_model_sha256'] == initial_model
                progress['initial_model_sha256'] = initial_model
            progress['status'] = 'training'
            write(status_path, progress)

        def after_train_epoch(self, runner):
            epoch = runner.epoch + 1
            if epoch in VAL_EPOCHS:
                from aodet.cuda_compat import install_nms_cpu_fallback
                from camera_baseline_runtime import evaluate_val

                model = runner.model
                was_training = model.training
                metric_dir = args.output / f'monitor_val_actual_raw_epoch{epoch:03d}'
                install_nms_cpu_fallback()
                try:
                    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                        full = evaluate_val(model, val_loader(), args.data / METADATA[2], metric_dir)
                finally:
                    model.train(was_training)
                assert full['counts']['images'] == full['counts']['gt'] == VAL_COUNT
                subset = score_subset(args.data, metric_dir, subset_ids)
                assert subset['counts']['images'] == subset['counts']['gt'] == SUBSET_COUNT
                write(metric_dir / 'val600-metrics.json', subset)
                progress.setdefault('val', {})[str(epoch)] = dict(val1045=full['pooled'], val600=subset['pooled'])
            progress['completed_epochs'] = epoch
            write(status_path, progress)

    class BenchmarkComplete(Exception):
        pass

    class Benchmark(Hook):
        priority = 85

        def before_train(self, runner):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            self.previous = perf_counter()

        def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
            updates = runner.iter + 1
            if updates % 20:
                return
            torch.cuda.synchronize()
            current = perf_counter()
            measurements = progress.setdefault('benchmark', [])
            measurements.append(dict(updates=updates, seconds=current - self.previous,
                                     seconds_per_update=(current - self.previous) / 20,
                                     peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
                                     peak_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20, 1)))
            self.previous = current
            write(status_path, progress)
            if updates == 60:
                progress.update(status='benchmark_completed', updates=updates, weights_saved=False,
                                val_evaluated=False)
                raise BenchmarkComplete

    try:
        import_modules_from_strings(**cfg.custom_imports)
        with trusted_torch_load():
            runner = Runner.from_cfg(cfg)
            dl = runner.train_dataloader
            assert len(dl.dataset) == TRAIN_COUNT and len(dl) == STEPS
            batches = list(dl.batch_sampler)
            assert all(len(batch) == BATCH_SIZE for batch in batches)
            assert sorted(i for batch in batches for i in batch) == list(range(TRAIN_COUNT))
            runner.register_hook(schedule)
            if training:
                runner.register_hook(Measure())
                if benchmarking:
                    runner.register_hook(Benchmark())
                runner.train()
                final = args.output / f'epoch_{epochs}.pth'
                saved = torch.load(final, map_location='cpu', weights_only=False)
                assert saved['meta']['epoch'] == epochs and saved['meta']['iter'] == steps_done(epochs)
                assert saved['ema_state_dict']['steps'].item() == steps_done(epochs)
                raw = args.output / f'raw_epoch_{epochs}.pth'
                checksum = sha(final)
                torch.save(dict(state_dict=identified_state(saved, 'raw'), workflow_weight_identity=dict(
                    kind='raw', epoch=epochs, parent_sha256=checksum, verified_against_live_models=True)), raw)
                progress.update(status='completed', raw_sha256=sha(raw), checkpoint_sha256=checksum,
                                updates=steps_done(epochs), last_lr=schedule.value(steps_done(epochs) - 1))
            else:
                def selected_loader(role, shuffle):
                    spec = loader(role, shuffle)
                    if role == 'train':
                        spec['dataset']['indices'] = training_indices
                    return spec

                checks = baseline.preflight(runner, selected_loader, args, args.checkpoint, args.output)
                checks.update(schedule_first_lr=schedule.value(0), schedule_last_lr=schedule.value(steps_done(SCHEDULE_EPOCHS) - 1),
                              pilot_last_lr=schedule.value(steps_done(PILOT_EPOCHS) - 1),
                              peak_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1))
                progress.update(status='preflight_passed', checks=checks)
    except BenchmarkComplete:
        assert benchmarking and progress['updates'] == 60
    except BaseException as exc:
        progress.update(status='failed', error=repr(exc))
        raise
    finally:
        progress['finished_at'] = now()
        write(status_path, progress)


def steps_done(epochs):
    return STEPS * epochs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('verify', 'stage', 'preflight', 'benchmark', 'train'))
    parser.add_argument('--candidate', choices=(*CANDIDATES, LIMITED_FILTER))
    parser.add_argument('--gpu', choices=GPUS, default='5090')
    parser.add_argument('--copy-images', action='store_true')
    for name in ('data', 'manifest', 'output', 'repo', 'checkpoint', 'plan', 'resume-from', 'preflight', 'reference-status'):
        parser.add_argument(f'--{name}', type=lambda value: Path(value).resolve(), required=name in ('data', 'manifest'))
    args = parser.parse_args()
    if args.stage == 'stage':
        stage(args)
        return
    _, _, indices, subset_ids = inputs(args.data, args.manifest)
    if args.stage == 'verify':
        print(json.dumps(dict(train={k: len(v) for k, v in indices.items()}, val=VAL_COUNT, val600=len(subset_ids))))
        return
    assert all(getattr(args, name) is not None for name in ('candidate', 'output', 'repo', 'checkpoint', 'plan'))
    assert (args.stage in ('train', 'benchmark')) == (args.preflight is not None)
    assert args.stage == 'train' or args.resume_from is None
    assert (args.candidate == LIMITED_FILTER) == (args.reference_status is not None)
    run(args, indices[args.candidate], subset_ids)


if __name__ == '__main__':
    main()
