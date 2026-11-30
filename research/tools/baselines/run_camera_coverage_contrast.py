"""Coverage-vs-frames control: train camera teacher on 1,800/600 packages."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import sys

from prepare_scene_baselines import dump, sha
from recording_repartition_runtime import M_SHA, read


COUNTS = {'train': 1800, 'val': 600}  # replaced from manifest['counts'] in main
EPOCHS = 50
STEPS = 225
MILESTONES = (10, 20, 50)


def verify(data, source, manifest, stage):
    source_freeze = read(source / 'dataset-freeze.json')
    assert source_freeze['source_freeze_sha256'] == manifest['source_freeze_sha256']
    ledger_path = source / 'files-sha256.json'
    assert sha(ledger_path) == source_freeze['dataset_sha256']
    ledger = read(ledger_path)
    extra = manifest.get('extra_camera_files', {})
    seen_extra = set()
    recording_sets, hashes = {}, {}
    for role, count in COUNTS.items():
        for stem in (f'camera-{role}-coco.json', f'camera-{role}-dataset.json'):
            assert sha(data / stem) == manifest['files'][stem]
        images = read(data / f'camera-{role}-dataset.json')
        coco = read(data / f'camera-{role}-coco.json')
        ann = {row['image_id']: row for row in coco['annotations']}
        assert len(images) == len(coco['images']) == len(ann) == count
        assert [row['sample_id'] for row in images] == manifest['membership'][role]
        if manifest.get('protocol') == 'recording_frame_expansion':
            assert len(images) == count
        else:
            assert Counter(r['labels_camera'][0] for r in images) == {i: count//3 for i in range(3)}
        recording_sets[role] = {r['recording'] for r in images}
        hashes[role] = {r['source_image_sha256'] for r in images}
        for row in images:
            rel = Path(row['fp_camera'])
            assert rel.parent == Path('camera') and rel.stem == row['sample_id']
            assert row['role'] == role and row['fp_sonar'] is None
            a = ann[row['coco_camera_image_id']]
            assert [a['category_id']-1] == row['labels_camera'] and [a['bbox']] == row['boxes_camera']
            name = rel.as_posix()
            if name in extra:
                assert role == 'train' and rel.suffix == '.png' and name not in ledger
                expected = extra[name]
                source_file = data.parent / 'extra' / rel
                seen_extra.add(name)
            else:
                expected = ledger[name]
                source_file = source / rel
            assert expected == row['source_image_sha256']
            target = data / rel
            if stage:
                assert sha(source_file) == expected
                os.link(source_file, target)
            assert sha(target) == expected
    assert seen_extra == set(extra)
    assert not hashes['train'] & hashes['val']
    shared_recordings = recording_sets['train'] & recording_sets['val']
    if manifest.get('protocol') == 'within_recording_temporal':
        assert shared_recordings == set(manifest['temporal_gap_verification'])
        for gap in manifest['temporal_gap_verification'].values():
            assert gap['aris_gap_us'] >= 2_000_000 and gap['go_pro_sd_gap_frames'] >= 60
    else:
        assert not shared_recordings


def high_iou(coco_file, prediction_file):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with redirect_stdout(StringIO()):
        gt = COCO(str(coco_file))
        dt = gt.loadRes(str(prediction_file))
        ev = COCOeval(gt, dt, 'bbox')
        ev.evaluate()
        ev.accumulate()
    out = {}
    for index, t in ((8, 90), (9, 95)):
        p = ev.eval['precision'][index, :, :, 0, -1]
        out[f'AP{t}'] = float(p[p >= 0].mean())
    return out


def train(args, manifest_path):
    import torch
    from mmengine.dataset import pseudo_collate
    from mmengine.hooks import Hook
    from mmengine.runner import Runner
    from mmengine.utils import import_modules_from_strings
    from aodet.torch_load_compat import trusted_torch_load
    import run_cmhd50_camera_m_teacher_lrfix as recipe
    import run_scene_baseline as baseline
    from scene_baseline_runtime import identified_state
    from scene_stratified_camera_runtime import SceneStratifiedLearningRateHook
    from weak_coverage_teacher_runtime import WeakCoverageTeacherValHook

    assert torch.cuda.get_device_name(0) == args.expected_gpu
    assert sha(args.checkpoint) == M_SHA
    args.modality = 'camera'
    args.work_dir = args.root / args.mode
    recipe.DATA, recipe.COUNTS, baseline.COUNTS = args.data, COUNTS, COUNTS
    steps = (COUNTS['train'] + 7) // 8
    cfg, loader = recipe.configure(args)
    cfg.train_dataloader.update(num_workers=0, persistent_workers=False)
    cfg.custom_hooks = [hook for hook in cfg.custom_hooks if hook['type'] not in
                        ('CMHD50LearningRateHook', 'WeakCoverageTeacherValHook')]
    cfg.custom_imports.imports.remove('cmhd50_runtime')
    cfg.experiment_name = 'camera_first_paired_1800'
    cfg.max_epochs = cfg.train_cfg.max_epochs = EPOCHS
    cfg.known_deviations.update(
        data='paired camera-first Train1800 and six held-out recordings Val600',
        development_history='new recording holdout within original Train3872; same capture sources can span roles')
    manifest = read(manifest_path)
    protocol = manifest.get('protocol')
    temporal = protocol == 'within_recording_temporal'
    if temporal:
        cfg.experiment_name = 'camera_first_paired_temporal'
        cfg.known_deviations.update(
            data='paired Train1800 and within-recording temporal Val600',
            development_history='time-separated blocks of shared recordings within original Train3872')
    elif protocol == 'maximum_pose_support_recording_holdout':
        cfg.experiment_name = 'camera_first_paired_matched'
        cfg.known_deviations.update(
            data='paired Train1800 and six maximum-pose-support recording holdouts Val600',
            development_history='alternative development split from original Train3872 and Val1045')
    elif protocol == 'reextracted_frames_recording_holdout':
        cfg.experiment_name = 'camera_first_paired_reextracted'
        cfg.known_deviations.update(
            data=f"paired Train1800 with {len(manifest['extra_camera_files'])} re-extracted frames and matched Val600",
            development_history='same per-recording train quotas and validation members as matched holdout')
    elif protocol == 'recording_frame_expansion':
        cfg.experiment_name = 'camera_first_frames'
        cfg.known_deviations.update(
            data='matched 20 recordings with all available frames (2501 pairs); same Val600 members',
            development_history='frame-count contrast; dev D622 is the residual 7 Val1045 recordings')
    elif protocol == 'recording_coverage_expansion':
        cfg.experiment_name = 'camera_first_coverage'
        cfg.known_deviations.update(
            data='paired Train1800 drawn across 28 recordings of original Train3872; same Val600 members',
            development_history='recording coverage contrast; dev D622 is the residual 7 Val1045 recordings')
    assert cfg.test_dataloader is cfg.test_evaluator is None
    assert cfg.model.test_cfg.score_thr == .01 and cfg.model.test_cfg.nms.iou_threshold == .65
    assert cfg.model.test_cfg.max_per_img == 100
    identity = dict(manifest_sha256=sha(manifest_path), source_sha256=sha(Path(__file__)),
        initialization_sha256=M_SHA, gpu=torch.cuda.get_device_name(0), seed=0,
        torch=str(torch.__version__), cuda=torch.version.cuda, test_content_read=False)
    status = dict(status='preparing', mode=args.mode, identity=identity, completed_epochs=0)
    destination = args.work_dir
    destination.mkdir(exist_ok=False)
    cfg.dump(str(destination / 'resolved_config.py'))
    status_path = destination / 'status.json'

    def save():
        temp = status_path.with_suffix('.tmp')
        dump(temp, status)
        temp.replace(status_path)

    class Monitor(Hook):
        priority = 80

        def __init__(self):
            self.val = WeakCoverageTeacherValHook(args.data, expected_count=600, interval=1, use_test_pipeline=True)

        def before_train(self, runner):
            assert len(runner.train_dataloader) == steps
            status.update(status='training')
            save()

        def after_train_epoch(self, runner):
            epoch = runner.epoch+1
            if epoch in MILESTONES:
                self.val.after_train_epoch(runner)
                metric_dir = destination / f'monitor_val_actual_raw_epoch{epoch:03d}'
                metrics = read(metric_dir / 'metrics.json')
                assert metrics['counts']['images'] == metrics['counts']['gt'] == 600
                strict = high_iou(args.data / 'camera-val-coco.json', metric_dir / 'predictions.json')
                dump(metric_dir / 'high-iou.json', strict)
                status.setdefault('val', {})[str(epoch)] = dict(pooled={**metrics['pooled'], **strict},
                    per_class={name: row['mAP'] for name, row in metrics['per_class'].items()})
            status['completed_epochs'] = epoch
            save()

    save()
    try:
        import_modules_from_strings(**cfg.custom_imports)
        with trusted_torch_load():
            runner = Runner.from_cfg(cfg)
            if args.mode == 'preflight':
                proof = baseline.preflight(runner, loader, args, args.checkpoint, destination)
                status.update(status='preflight_passed', proof=proof)
            else:
                preflight = read(args.root / 'preflight/status.json')
                assert preflight['status'] == 'preflight_passed' and preflight['identity'] == identity
                runner.register_hook(SceneStratifiedLearningRateHook(steps*EPOCHS))
                runner.register_hook(Monitor())
                runner.train()
                assert runner.iter == steps*EPOCHS
                checkpoint = destination / f'epoch_{EPOCHS}.pth'
                saved = torch.load(checkpoint, weights_only=False, map_location='cpu')
                assert saved['meta']['iter'] == runner.iter
                raw = destination / f'raw_epoch_{EPOCHS}.pth'
                checkpoint_sha256 = sha(checkpoint)
                torch.save(dict(state_dict=identified_state(saved, 'raw'), workflow_weight_identity=dict(
                    kind='raw', epoch=EPOCHS, parent_sha256=checkpoint_sha256, verified_against_live_models=True)), raw)
                final = status['val'][str(EPOCHS)]
                passed = final['pooled']['mAP'] >= .958 and min(final['per_class'].values()) >= .90
                status.update(status='completed', updates=runner.iter, checkpoint_sha256=checkpoint_sha256,
                              raw_sha256=sha(raw), diagnostic_target_met=passed if temporal else None,
                              camera_gate_passed=passed and not temporal)
    except BaseException as exc:
        status.update(status='failed', error=repr(exc))
        raise
    finally:
        save()


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('stage', 'preflight', 'train'))
    parser.add_argument('--expected-gpu', default='NVIDIA GeForce RTX 5090 D v2')
    for name in ('root', 'source', 'repo', 'checkpoint'):
        parser.add_argument(f'--{name}', required=True, type=lambda p: Path(p).resolve())
    args = parser.parse_args()
    args.data = args.root / 'data'
    manifest_path = args.data / 'manifest.json'
    manifest = read(manifest_path)
    COUNTS.update(manifest['counts'])
    assert not manifest['test_content_read']
    if args.mode == 'stage':
        (args.data / 'camera').mkdir(exist_ok=False)
        verify(args.data, args.source, manifest, stage=True)
    else:
        sys.path.insert(0, str(args.repo))
        verify(args.data, args.source, manifest, stage=False)
        train(args, manifest_path)
