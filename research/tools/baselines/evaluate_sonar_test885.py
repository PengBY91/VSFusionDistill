"""Score a completed Train2655 sonar model with frozen Test885 and Val885 replay."""

from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path
import sys

from prepare_scene_baselines import dump, sha
from recording_repartition_runtime import read
from run_camera_teacher_6_2_2 import COUNTS, EPOCHS, GPU, STEPS


def checked_split(root, role, count, source_freeze):
    release = read(root / 'dataset-freeze.json')
    ledger_path = root / 'files-sha256.json'
    assert release['counts'][role] == count and release['source_freeze_sha256'] == source_freeze
    assert sha(ledger_path) == release['dataset_sha256']
    index = root / f'sonar-{role}-dataset.json'
    gt = root / f'sonar-{role}-coco.json'
    rows = read(index)
    assert len(rows) == count and [r['sample_id'] for r in rows] == release['membership'][role]
    ledger = read(ledger_path)
    names = {r['fp_sonar'] for r in rows} | {index.name, gt.name}
    assert len(names) == count + 2
    for name in names:
        path = (root / name).resolve()
        assert path.is_relative_to(root) and sha(path) == ledger[name], name
    return index, gt, sha(ledger_path)


def evaluate(train, val_root, test_root, repo, output, protocol):
    sys.path.insert(0, str(repo))
    import torch
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmengine.runner import Runner
    from mmengine.utils import import_modules_from_strings
    from mmdet.registry import MODELS
    from mmdet.utils import register_all_modules

    from aodet.cuda_compat import install_nms_cpu_fallback
    from camera_baseline_runtime import evaluate_val
    from scene_baseline_runtime import equal_state, identified_state

    assert torch.cuda.get_device_name() == GPU
    torch.set_num_threads(4)
    status = read(train / 'status.json')
    assert (status['status'], status['completed_epochs'], status['updates']) == ('completed', EPOCHS, EPOCHS * STEPS)
    source_freeze = status['source_freeze_sha256']
    val_index, val_gt, val_ledger = checked_split(val_root, 'val', COUNTS['val'], source_freeze)
    test_index, test_gt, test_ledger = checked_split(test_root, 'test', 885, source_freeze)
    assert val_ledger == status['dataset_sha256']

    weights = train / 'raw_epoch_50.pth'
    parent = train / 'epoch_50.pth'
    config = train / 'resolved_config.py'
    hashes = {path.name: sha(path) for path in (weights, parent, config)}
    assert hashes[weights.name] == status['raw_sha256'] and hashes[parent.name] == status['checkpoint_sha256']
    identity = read(train / 'inputs.json')['config']
    cfg = Config.fromfile(str(config), import_custom_modules=False)
    cfg_data = json.loads(json.dumps(cfg.to_dict(), default=str))
    assert cfg_data['model'] == identity['model'] and cfg_data['train_dataloader'] == identity['train_dataloader']
    assert cfg.model.camera_head is None and cfg.model.fused_sonar_head is None
    settings = cfg.model.test_cfg
    assert (settings.score_thr, settings.nms.iou_threshold, settings.max_per_img) == (.01, .65, 100)
    spec = deepcopy(next((h.val_spec for h in cfg.custom_hooks if h.type == 'RankKDSonarValHook'),
                         cfg.train_dataloader))
    assert spec.dataset.type == 'SceneSingleModalDataset'
    assert tuple(spec.dataset.pipeline[1].sonar_size) == (640, 640) and spec.dataset.pipeline[1].keep_ratio
    assert spec.dataset.pipeline[-1].type == 'SceneFixedCanvas'
    spec.sampler.shuffle = False
    spec.num_workers = 0
    spec.persistent_workers = False

    register_all_modules()
    import_modules_from_strings(**cfg.custom_imports)
    init_default_scope(cfg.default_scope)
    saved = torch.load(parent, map_location='cpu', weights_only=False)
    raw = torch.load(weights, map_location='cpu', weights_only=True)
    meta = raw['workflow_weight_identity']
    assert (saved['meta']['epoch'], saved['meta']['iter']) == (EPOCHS, EPOCHS * STEPS)
    assert (meta['kind'], meta['epoch'], meta['parent_sha256']) == ('raw', EPOCHS, hashes[parent.name])
    assert meta['verified_against_live_models'] and equal_state(raw['state_dict'], identified_state(saved, 'raw'))
    model = MODELS.build(cfg.model)
    model.load_state_dict(raw['state_dict'], strict=True)
    model.cuda()
    install_nms_cpu_fallback()

    def score(index, gt, count, destination):
        loader_spec = deepcopy(spec)
        loader_spec.dataset.ann_file = str(index)
        loader = Runner.build_dataloader(loader_spec, seed=0)
        coco = read(gt)
        expected = {row['id'] for row in coco['images']}
        assert len(loader.dataset) == len(coco['images']) == len(expected) == len(coco['annotations']) == count
        seen = set()

        class SonarAdapter:
            def eval(self):
                model.eval()

            def test_step(self, batch):
                samples = model.test_step(batch)['sonar_uncoupled']
                for sample in samples:
                    image_id = sample.coco_image_id
                    assert image_id in expected and image_id not in seen
                    seen.add(image_id)
                    pred = sample.pred_instances
                    assert len(pred) <= 100
                    assert torch.isfinite(pred.bboxes).all() and torch.isfinite(pred.scores).all()
                    assert ((0 <= pred.labels) & (pred.labels < 3)).all()
                return {'camera': samples}

        result = evaluate_val(SonarAdapter(), loader, gt, destination)
        assert seen == expected and result['counts']['images'] == result['counts']['gt'] == count
        return result

    output.mkdir(parents=True)
    val = score(val_index, val_gt, COUNTS['val'], output / 'val885-check')
    reference = read(train / 'monitor_val_actual_raw_epoch050/metrics.json')['pooled']
    assert reference == status['val_pooled']
    deltas = {key: val['pooled'][key] - value for key, value in reference.items()}
    assert max(map(abs, deltas.values())) < .001, deltas
    result = score(test_index, test_gt, 885, output)
    dump(output / 'completion.json', dict(gpu=GPU, train=str(train), weights=hashes, weight_identity=meta,
         val_pooled_deltas=deltas, test_count=result['counts'], test_ledger_sha256=test_ledger,
         source_freeze_sha256=source_freeze, test_gt_sha256=sha(test_gt), protocol_sha256=sha(protocol),
         evaluator_sha256=sha(Path(__file__)), metrics_sha256=sha(output / 'metrics.json'),
         predictions_sha256=sha(output / 'predictions.json')))
    print(result['pooled'], flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('train', 'val-root', 'test-root', 'repo', 'output', 'protocol'):
        parser.add_argument(f'--{name}', required=True, type=lambda p: Path(p).resolve())
    evaluate(**vars(parser.parse_args()))
