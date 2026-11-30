import os
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import copy,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
from prepare_scene_baselines import sha,dump
TEST=ROOT/'DataSet/compact_test518'
EVAL=ROOT/'runs/cmhd50_camera_test518'
def evaluate(side, evaluation_dir=EVAL, reference_config=None):
    import torch
    torch.set_num_threads(8)
    freeze_path = evaluation_dir / 'freeze.json'
    freeze = json.loads(freeze_path.read_text())
    assert freeze['status'] == 'prepared' and freeze['user_authorized_current_test518']
    proof = freeze['models'][side]; run = evaluation_dir / 'teacher-artifacts'
    status = json.loads((run / 'status.json').read_text())
    repo = ROOT.parent / '声呐目标检测/code/VSFusionDistill'
    sys.path.insert(0, str(repo))
    from mmengine.config import Config
    from mmengine.runner import Runner
    import aodet.datasets, aodet.models, aodet.engine
    import camera_baseline_runtime, scene_baseline_runtime
    from aodet.torch_load_compat import trusted_torch_load
    from aodet.cuda_compat import install_nms_cpu_fallback
    assert sha(run / 'resolved_config.py') == proof['config_sha256']
    assert sha(run / 'raw_epoch_50.pth') == proof['export_sha256']
    assert proof['parent_sha256'] == status['checkpoint_sha256']
    for name, digest in status['source_sha256'].items(): assert sha(repo / name) == digest
    ledger = json.loads((TEST / 'files-sha256.json').read_text())
    for name,digest in freeze['inputs'].items(): assert sha(TEST/name)==digest
    for name,digest in ledger.items():
        if name.startswith('camera/') or name.startswith('camera-test-'):assert sha(TEST/name)==digest
    output = evaluation_dir / f'{side}_actual_raw_epoch50'
    assert not output.exists()
    config = run / 'resolved_config.py'
    if reference_config is not None:
        assert sha(reference_config) == proof['reference_config_sha256']
        candidate = Config.fromfile(str(config), import_custom_modules=False)
        reference = Config.fromfile(str(reference_config), import_custom_modules=False)
        assert candidate.model == reference.model
        assert candidate.test_pipeline == reference.test_pipeline
        loader = copy.deepcopy(candidate.train_dataloader)
        pipeline = loader.dataset.pipeline
        assert pipeline[1]['type'] == 'CMHD50CameraLightAffine'
        del pipeline[1]
        assert loader == reference.train_dataloader
        config = reference_config
    cfg = Config.fromfile(str(config))
    cfg.work_dir = str(evaluation_dir / f'{side}_evaluation_runtime')
    assert cfg.model.test_cfg.score_thr == .01
    assert cfg.model.test_cfg.nms.iou_threshold == .65 and cfg.model.test_cfg.max_per_img == 100
    cfg.custom_hooks = []
    runner = Runner.from_cfg(cfg)
    with trusted_torch_load():
        exported = torch.load(run / 'raw_epoch_50.pth', map_location='cpu', weights_only=False)
        identity = exported['workflow_weight_identity']
        assert identity['kind'] == 'raw' and identity['epoch'] == 50 and identity['verified_against_live_models']
        assert identity['parent_sha256'] == proof['parent_sha256']
        runner.model.load_state_dict(exported['state_dict'], strict=True)
        spec = copy.deepcopy(cfg.train_dataloader)
        spec['sampler'] = dict(type='DefaultSampler', shuffle=False)
        spec['dataset']['ann_file'] = str(TEST / f'{side}-test-dataset.json')
        loader = Runner.build_dataloader(spec, seed=0); assert len(loader.dataset) == 518
        install_nms_cpu_fallback()
        expected_ids = {i['id'] for i in json.loads((TEST / f'{side}-test-coco.json').read_text())['images']}
        seen_ids = set()
        class Adapter:
            def eval(self): runner.model.eval()
            def test_step(self, batch):
                branch = 'camera' if side == 'camera' else 'sonar_uncoupled'
                samples = runner.model.test_step(batch)[branch]
                for sample in samples:
                    image_id = sample.metainfo['coco_image_id']
                    assert image_id in expected_ids and image_id not in seen_ids
                    seen_ids.add(image_id)
                    assert torch.isfinite(sample.pred_instances.bboxes).all()
                    assert torch.isfinite(sample.pred_instances.scores).all()
                    assert ((sample.pred_instances.labels >= 0) & (sample.pred_instances.labels < 3)).all()
                return {'camera': samples}
        metrics = camera_baseline_runtime.evaluate_val(Adapter(), loader, TEST / f'{side}-test-coco.json', output)
        assert seen_ids == expected_ids
    dump(output / 'weight-identity.json', dict(**identity, export_sha256=proof['export_sha256'],
         authorized_test_images=518, test_used_for_model_evaluation=True, freeze_sha256=sha(freeze_path)))
    print(json.dumps(dict(modality=side, pooled=metrics['pooled'])))



if __name__=='__main__':evaluate('camera')
