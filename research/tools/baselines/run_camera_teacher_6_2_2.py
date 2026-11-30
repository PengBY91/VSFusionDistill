"""Stage and train the frozen Train2655/Val885 camera-only teacher."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
import math
import sys

from prepare_scene_baselines import CLASSES, dump, sha
from recording_repartition_runtime import M_SHA, read


COUNTS = {'train': 2655, 'val': 885}
RECORDINGS = {'train': 32, 'val': 11}
EPOCHS = 50
BATCH = 8
STEPS = math.ceil(COUNTS['train'] / BATCH)
GPU = 'NVIDIA GeForce RTX 5090 D v2'
NAME = 'uxo_camera_teacher_train2655_val885'
DEPENDENCIES = ('run_cmhd50_camera_m_teacher_lrfix.py', 'run_scene_baseline.py',
                'camera_baseline_runtime.py', 'weak_coverage_teacher_runtime.py',
                'scene_baseline_runtime.py', 'scene_stratified_camera_runtime.py',
                'run_camera_coverage_contrast.py', 'prepare_scene_baselines.py',
                'recording_repartition_runtime.py')


def stage(source, target):
    from PIL import Image

    freeze_path = source / 'freeze.json'
    freeze = read(freeze_path)
    assert freeze['split_pair_targets'] == {'train': 2655, 'val': 885, 'test': 885}
    manifests = {role: (f'{role}.txt', f'camera_{role}_coco.json') for role in COUNTS}
    for name in ('pairs.jsonl', *(n for pair in manifests.values() for n in pair)):
        assert sha(source / name) == freeze['manifest_sha256'][name], name
    pair_by_id = {}
    with (source / 'pairs.jsonl').open(encoding='utf-8') as handle:
        import json
        for line in handle:
            pair = json.loads(line)
            if pair['role'] in COUNTS:
                assert pair['sample'] not in pair_by_id
                pair_by_id[pair['sample']] = pair
    (target / 'camera').mkdir(parents=True)
    ledger, members, group_counts = {}, {}, {}
    for role, count in COUNTS.items():
        members[role] = (source / manifests[role][0]).read_text().splitlines()
        coco = read(source / manifests[role][1])
        assert [c['name'] for c in coco['categories']] == CLASSES
        ann = {a['image_id']: a for a in coco['annotations']}
        assert len(ann) == len(coco['annotations']) == len(coco['images']) == count
        assert [im['sample'] for im in coco['images']] == members[role]
        rows = []
        for im in coco['images']:
            sample = im['sample']
            pair = pair_by_id[sample]
            image = pair['camera']
            assert (pair['role'], pair['recording'], pair['image_id']) == (role, im['recording'], im['id'])
            assert image['file_name'] == im['file_name']
            relative = Path(image['file_name'])
            assert relative.parent.as_posix() == f'images/camera/{role}' and relative.stem == sample
            original = source / relative
            assert sha(original) == image['file_sha256'], sample
            with Image.open(original) as pixels:
                assert pixels.size == (im['width'], im['height']) == (640, 360)
                assert sha256(pixels.tobytes()).hexdigest() == image['pixel_sha256'], sample
            a = ann[im['id']]
            x, y, w, h = a['bbox']
            assert 0 <= x < x + w <= 640 and 0 <= y < y + h <= 360
            assert a['category_id'] == pair['category_id'] in (1, 2, 3)
            name = (Path('camera') / relative.name).as_posix()
            assert name not in ledger
            copyfile(original, target / name)
            ledger[name] = image['file_sha256']
            im['file_name'] = name
            rows.append(dict(sample_id=sample, recording=im['recording'], role=role, scene_id=im['scene'],
                             width=im['width'], height=im['height'], fp_camera=name, fp_sonar=None,
                             boxes_camera=[a['bbox']], labels_camera=[a['category_id']-1], boxes_sonar=[],
                             labels_sonar=[], deg_level='d0', deg_seed=0, coco_camera_image_id=im['id'],
                             source_image_sha256=image['file_sha256']))
        assert len({row['recording'] for row in rows}) == RECORDINGS[role]
        group_counts[role] = dict(Counter(CLASSES[row['labels_camera'][0]] for row in rows))
        for kind, value in (('coco', coco), ('dataset', rows)):
            name = f'camera-{role}-{kind}.json'
            dump(target / name, value)
            ledger[name] = sha(target / name)
    dump(target / 'files-sha256.json', ledger)
    dump(target / 'dataset-freeze.json', dict(counts=COUNTS, classes=group_counts, recordings=RECORDINGS,
         source_freeze_sha256=sha(freeze_path), source_files={name: freeze['manifest_sha256'][name]
             for files in manifests.values() for name in files}, dataset_sha256=sha(target / 'files-sha256.json'),
         membership=members, test_content_read=False, modalities=['camera']))
    return verify_data(target)


def verify_data(data, *, counts=COUNTS, recording_counts=RECORDINGS):
    frozen = read(data / 'dataset-freeze.json')
    assert frozen['counts'] == counts and frozen['recordings'] == recording_counts
    assert frozen['test_content_read'] is False and frozen['modalities'] == ['camera']
    assert frozen['dataset_sha256'] == sha(data / 'files-sha256.json')
    ledger = read(data / 'files-sha256.json')
    seen, recordings, cameras = set(), set(), set()
    for role, count in counts.items():
        dataset, coco = (read(data / f'camera-{role}-{kind}.json') for kind in ('dataset', 'coco'))
        annotations = {a['image_id']: a for a in coco['annotations']}
        assert len(dataset) == len(annotations) == len(coco['images']) == count
        assert [c['name'] for c in coco['categories']] == CLASSES
        assert [r['sample_id'] for r in dataset] == frozen['membership'][role]
        assert len(set(frozen['membership'][role])) == count and not seen.intersection(frozen['membership'][role])
        seen.update(frozen['membership'][role])
        group = {r['recording'] for r in dataset}
        assert len(group) == recording_counts[role] and not recordings.intersection(group)
        recordings.update(group)
        role_hashes = set()
        for row, image in zip(dataset, coco['images'], strict=True):
            rel = Path(row['fp_camera'])
            assert row['role'] == role and row['fp_sonar'] is None and not row['boxes_sonar'] and not row['labels_sonar']
            assert rel.parent == Path('camera') and rel.stem == row['sample_id'] == image['sample']
            assert row['coco_camera_image_id'] == image['id'] and image['file_name'] == rel.as_posix()
            a = annotations[image['id']]
            assert [a['bbox']] == row['boxes_camera'] and [a['category_id']-1] == row['labels_camera']
            assert ledger[rel.as_posix()] == row['source_image_sha256']
            role_hashes.add(row['source_image_sha256'])
        assert not cameras.intersection(role_hashes)
        cameras.update(role_hashes)
    assert len(ledger) == sum(counts.values()) + 4
    for name, checksum in ledger.items():
        path = (data / name).resolve()
        assert path.is_relative_to(data.resolve()) and sha(path) == checksum, name
    return frozen


def run(args, *, counts=COUNTS, recording_counts=RECORDINGS, name=NAME):
    import torch
    from mmengine.runner import Runner
    from mmengine.hooks import Hook
    from mmengine.utils import import_modules_from_strings
    from aodet.torch_load_compat import trusted_torch_load
    import run_cmhd50_camera_m_teacher_lrfix as recipe
    import run_scene_baseline as baseline
    from run_camera_coverage_contrast import high_iou
    from scene_baseline_runtime import identified_state, equal_state
    from scene_stratified_camera_runtime import SceneStratifiedLearningRateHook
    from weak_coverage_teacher_runtime import WeakCoverageTeacherValHook

    assert torch.cuda.is_available() and torch.cuda.get_device_name(0) == GPU
    assert sha(args.checkpoint) == M_SHA
    torch.set_num_threads(4)
    frozen = verify_data(args.data, counts=counts, recording_counts=recording_counts)
    steps = math.ceil(counts['train'] / BATCH)
    tail = counts['train'] - (steps - 1) * BATCH
    recipe.DATA, recipe.COUNTS, baseline.COUNTS = args.data, counts, counts
    args.modality = 'camera'
    cfg, loader = recipe.configure(args)
    cfg.experiment_name = name
    cfg.known_deviations.update(data=f"frozen 6:2:2 paired release, camera Train{counts['train']} Val{counts['val']}",
                                development_history='recording holdout within shared GoPro sources')
    cfg.train_dataloader.update(num_workers=0, persistent_workers=False)
    cfg.custom_hooks = [h for h in cfg.custom_hooks if h['type'] not in
                        ('CMHD50LearningRateHook', 'WeakCoverageTeacherValHook')]
    cfg.custom_imports.imports.remove('cmhd50_runtime')
    assert cfg.test_dataloader is cfg.test_evaluator is cfg.test_cfg is None
    assert not cfg.resume and not cfg.load_from and cfg.train_cfg.max_epochs == EPOCHS
    assert cfg.model.test_cfg.score_thr == .01 and cfg.model.test_cfg.nms.iou_threshold == .65
    assert cfg.model.test_cfg.max_per_img == 100 and cfg.train_dataloader.batch_size == BATCH
    semantic = cfg.to_dict()
    semantic.pop('work_dir')
    import json
    import importlib.util
    identity = dict(name=name, source_freeze_sha256=frozen['source_freeze_sha256'],
                    camera_data_sha256=frozen['dataset_sha256'], initialization_sha256=M_SHA,
                    config_sha256=sha256(json.dumps(semantic, sort_keys=True, default=str).encode()).hexdigest(),
                    runner_sha256=sha(Path(__file__)), plan_sha256=sha(args.plan),
                    dependency_sha256={module: sha(Path(importlib.util.find_spec(Path(module).stem).origin))
                                       for module in DEPENDENCIES},
                    repo_sha256={p.relative_to(args.repo).as_posix(): sha(p) for folder in ('configs', 'aodet')
                                 for p in sorted((args.repo / folder).rglob('*.py'))},
                    gpu=GPU, torch=str(torch.__version__), cuda=torch.version.cuda, seed=0,
                    counts=counts, batch=BATCH, steps_per_epoch=steps, total_updates=steps*EPOCHS,
                    sonar_input=False, test_content_read=False)
    args.work_dir.mkdir()
    cfg.dump(str(args.work_dir / 'resolved_config.py'))
    status_path = args.work_dir / 'status.json'
    status = dict(status='preparing', identity=identity, completed_epochs=0, updates=0, val={})

    def save():
        temp = status_path.with_suffix('.tmp')
        dump(temp, status)
        temp.replace(status_path)

    class Monitor(Hook):
        priority = 80
        val = WeakCoverageTeacherValHook(args.data, expected_count=counts['val'], interval=1, use_test_pipeline=True)

        def before_train(self, runner):
            assert len(runner.train_dataloader.dataset) == counts['train'] and len(runner.train_dataloader) == steps
            weights = torch.load(args.checkpoint, weights_only=True, map_location='cpu')['state_dict']
            for part in ('backbone', 'neck'):
                actual = getattr(runner.model, f'camera_{part}').state_dict()
                assert all(torch.equal(value.cpu(), weights[f'{part}.{name}']) for name, value in actual.items())
            status['status'] = 'training'
            save()

        def after_train_epoch(self, runner):
            epoch = runner.epoch + 1
            if epoch % 10 == 0:
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    self.val.after_train_epoch(runner)
                metric_dir = args.work_dir / f'monitor_val_actual_raw_epoch{epoch:03d}'
                metrics = read(metric_dir / 'metrics.json')
                assert metrics['counts']['images'] == metrics['counts']['gt'] == counts['val']
                strict = high_iou(args.data / 'camera-val-coco.json', metric_dir / 'predictions.json')
                dump(metric_dir / 'high-iou.json', strict)
                status['val'][str(epoch)] = {'pooled': {**metrics['pooled'], **strict},
                    'per_class': {label: entry['mAP'] for label, entry in metrics['per_class'].items()}}
            status.update(completed_epochs=epoch, updates=runner.iter)
            save()

    save()
    try:
        import_modules_from_strings(**cfg.custom_imports)
        with trusted_torch_load():
            runner = Runner.from_cfg(cfg)
            if args.mode == 'preflight':
                batches = list(runner.train_dataloader.batch_sampler)
                assert [len(batch) for batch in batches] == [BATCH]*(steps-1) + [tail]
                assert sorted(i for batch in batches for i in batch) == list(range(counts['train']))
                proof = baseline.preflight(runner, loader, args, args.checkpoint, args.work_dir)
                status.update(status='preflight_passed', proof=proof, tail_batch=tail)
            else:
                previous = read(args.work_dir.parent / 'preflight/status.json')
                assert previous['status'] == 'preflight_passed' and previous['identity'] == identity
                runner.register_hook(SceneStratifiedLearningRateHook(steps*EPOCHS))
                runner.register_hook(Monitor())
                runner.train()
                assert runner.iter == steps*EPOCHS and status['completed_epochs'] == EPOCHS
                checkpoint = args.work_dir / f'epoch_{EPOCHS}.pth'
                saved = torch.load(checkpoint, weights_only=False, map_location='cpu')
                assert saved['meta']['epoch'] == EPOCHS and saved['meta']['iter'] == runner.iter
                raw_state = identified_state(saved, 'raw')
                assert not equal_state(raw_state, identified_state(saved, 'ema'))
                raw = args.work_dir / f'raw_epoch_{EPOCHS}.pth'
                checkpoint_hash = sha(checkpoint)
                torch.save(dict(state_dict=raw_state, workflow_weight_identity=dict(kind='raw', epoch=EPOCHS,
                           parent_sha256=checkpoint_hash, verified_against_live_models=True)), raw)
                status.update(status='completed', checkpoint_sha256=checkpoint_hash, raw_sha256=sha(raw),
                              raw_checkpoint=raw.name, full_checkpoint=checkpoint.name)
    except BaseException as exc:
        status.update(status='failed', error=repr(exc))
        raise
    finally:
        save()


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('stage', 'preflight', 'train'))
    parser.add_argument('--data', required=True, type=lambda p: Path(p).resolve())
    for name in ('source', 'repo', 'checkpoint', 'plan', 'work-dir'):
        parser.add_argument(f'--{name}', type=lambda p: Path(p).resolve())
    args = parser.parse_args()
    if args.mode == 'stage':
        print(stage(args.source, args.data)['dataset_sha256'])
    else:
        sys.path.insert(0, str(args.repo))
        run(args)
