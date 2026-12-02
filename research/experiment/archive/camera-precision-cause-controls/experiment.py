"""Matched novel-recording adaptation from a fixed YOLOX-M checkpoint."""

import hashlib
import json
import math
from pathlib import Path
import random
import os
import sys


ROOT = Path(__file__).resolve().parent
MODULES = ROOT / 'tools/baselines'
BASE = Path('/root/wzl/recording-repartition-5890/runs/recording-repartition-5890/data')
PARENT = Path('/root/wzl/recording-paper-scale/runs/recording-paper-scale/quality-coverage/continue')
SOURCE = Path('/root/wzl/compact_camera_m_teacher/source')
PARENT_SHA = '3d08eaac606023e9d662f79c17ca593c8216d66dfe6bdb2c4187925c83c6c0ea'
STEPS = 192
BATCH = 8


def main(panel, arm):
    sys.path[:0] = [str(SOURCE), str(MODULES)]
    import torch
    from mmengine.config import Config
    from mmengine.dataset import pseudo_collate
    from mmengine.runner import Runner
    from mmengine.utils import import_modules_from_strings
    from torch.utils.data import DataLoader
    from aodet.cuda_compat import install_nms_cpu_fallback
    from aodet.torch_load_compat import trusted_torch_load
    from camera_baseline_runtime import evaluate_val
    from prepare_scene_baselines import dump, sha

    def read(path):
        return json.loads(path.read_bytes())

    torch.set_num_threads(6)
    assert torch.cuda.get_device_name(0) == 'NVIDIA GeForce RTX 5090 D v2'
    inputs = ROOT / 'freeze' / panel
    freeze_data = read(ROOT / 'freeze/freeze.json')
    freeze = freeze_data['panels'][panel]
    parent = read(PARENT / 'status.json')
    assert parent['status']=='completed' and parent['identity']['manifest_sha256']==freeze_data['parent_manifest_sha256']
    assert sha(BASE / 'camera-train-dataset.json') == freeze_data['source_train_sha256']
    assert sha(BASE / 'files-sha256.json') == '11c51198662901ea62af9b35cb1284c2b860d57e84f9d83414ed5f6c4ff9e4a9'
    assert read(BASE/'files-sha256.json')['camera-val-coco.json'] == sha(BASE/'camera-val-coco.json')
    assert read(BASE/'files-sha256.json')['camera-val-dataset.json'] == sha(BASE/'camera-val-dataset.json')
    for name, digest in freeze['json_sha256'].items():
        assert sha(inputs / name) == digest
    for name, digest in freeze['frames_sha256'].items():
        src, dst = BASE / name, inputs / name
        assert sha(src) == digest
        dst.parent.mkdir(exist_ok=True, parents=True)
        if not dst.exists():
            os.link(src, dst)
        assert sha(dst) == digest

    checkpoint = PARENT / 'raw_epoch_50.pth'
    assert sha(checkpoint) == PARENT_SHA == parent['raw_sha256']
    config = Config.fromfile(str(PARENT / 'resolved_config.py'), import_custom_modules=False)
    assert config.experiment_name=='recording_paper_scale_camera_m_quality-coverage'
    assert config.test_dataloader is None
    out = ROOT / 'runs' / panel / arm
    out.mkdir(parents=True, exist_ok=False)
    config.work_dir = str(out)
    config.custom_hooks = []
    config.load_from, config.resume = None, False
    config.optim_wrapper.optimizer.lr = .000125
    config.param_scheduler = []
    import_modules_from_strings(**config.custom_imports)

    def spec(file):
        settings = config.train_dataloader.to_dict()
        settings['sampler']['shuffle'] = False
        settings['dataset']['ann_file'] = str(file)
        settings['dataset']['pipeline'] = config.test_pipeline
        settings['dataset'].pop('indices', None)
        return settings

    ledger = dict(status='started', panel=panel, arm=arm, parent_sha256=PARENT_SHA,
                  freeze_sha256=sha(ROOT/'freeze/freeze.json'), test_content_read=False, lr=.000125,
                  gpu=torch.cuda.get_device_name(0), seed=0)
    dump(out / 'status.json',ledger)
    with trusted_torch_load():
        runner = Runner.from_cfg(config)
        model = runner.model
        weights = torch.load(checkpoint, map_location='cpu', weights_only=False)
        ident = weights['workflow_weight_identity']
        assert ident['kind'] == 'raw' and ident['epoch'] == 50 and ident['verified_against_live_models']
        assert ident['parent_sha256'] == parent['checkpoint_sha256']
        model.load_state_dict(weights['state_dict'], strict=True)
        assert not model.camera_head.use_l1
        del weights
        install_nms_cpu_fallback()

        class Adapter:
            def eval(self):
                model.eval()

            def test_step(self, batch):
                return {'camera':model.test_step(batch)['camera']}

        query = Runner.build_dataloader(spec(inputs/'query.json'), seed=0)
        val = Runner.build_dataloader(spec(BASE/'camera-val-dataset.json'), seed=0)
        assert len(query.dataset)==96 and len(val.dataset)==1045

        def evaluate(dataset, gt, directory, expected):
            result = evaluate_val(Adapter(), dataset, gt, directory)
            assert result['counts']['images'] == result['counts']['gt'] == expected
            model.train()

        if arm=='bn':
            same = ROOT/'runs'/panel/'same'
            status = read(same/'status.json')
            assert status['status']=='completed' and status['updates']==STEPS
            trained = same/'raw.pth'
            assert sha(trained)==status['raw_sha256']
            final = torch.load(trained,map_location='cpu',weights_only=False)['state_dict']
            initial = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            buffers = {key for key,_ in model.named_buffers()
                       if key.endswith(('running_mean','running_var','num_batches_tracked'))}
            assert buffers and all(k in initial and k in final for k in buffers)
            assert any(not torch.equal(initial[k],final[k]) for k in buffers)
            for name,learned,running in [('parent-params-same-bn',initial,final),('same-params-parent-bn',final,initial)]:
                state = dict(learned)
                state.update({k:running[k] for k in buffers})
                model.load_state_dict(state,strict=True)
                evaluate(query,inputs/'query-coco.json',out/name,96)
            ledger.update(status='completed',updates=0,bn_buffers=len(buffers),same_raw_sha256=status['raw_sha256'])
        elif arm=='support':
            source_coco = read(BASE/'camera-train-coco.json')
            for name in ('other','same'):
                ids = {r['coco_camera_image_id'] for r in read(inputs/f'{name}.json')}
                coco = dict(source_coco,images=[t for t in source_coco['images'] if t['id'] in ids],
                            annotations=[t for t in source_coco['annotations'] if t['image_id'] in ids])
                gt = out / f'{name}-coco.json'
                dump(gt,coco)
                loader = Runner.build_dataloader(spec(inputs/f'{name}.json'),seed=0)
                assert len(loader.dataset)==72
                evaluate(loader,gt,out/name,72)
            ledger.update(status='completed',updates=0)
        elif arm=='parent':
            evaluate(query, inputs/'query-coco.json', out/'query-000', 96)
            evaluate(val, BASE/'camera-val-coco.json', out/'val-final', 1045)
            ledger.update(status='completed',updates=0)
        else:
            dataset = Runner.build_dataloader(spec(inputs/f'{arm}.json'), seed=0).dataset
            assert len(dataset)==72
            rng = random.Random(0)
            order = []
            while len(order) < STEPS*BATCH:
                order.extend(rng.sample(range(len(dataset)),len(dataset)))
            order = order[:STEPS*BATCH]
            batches = [order[i:i+BATCH] for i in range(0,len(order),BATCH)]
            ledger['index_order_sha256'] = hashlib.sha256(json.dumps(batches).encode()).hexdigest()
            ledger['last_step'] = 0
            dump(out/'status.json',ledger)
            stream = DataLoader(dataset,batch_sampler=batches,collate_fn=pseudo_collate,num_workers=2)
            optim = runner.build_optim_wrapper(config.optim_wrapper)
            assert not optim.optimizer.state
            optim.initialize_count_status(model, 0, STEPS)
            model.train()
            for step,batch in enumerate(stream,1):
                losses = model.train_step(batch,optim)
                assert math.isfinite(float(losses['loss'])) and 'camera/loss_bbox' in losses
                if step%32==0:
                    ledger.update(last_step=step,last_loss=float(losses['loss']))
                    dump(out/'status.json',ledger)
                    print(panel,arm,'step',step,flush=True)
                if step in (64,STEPS):
                    evaluate(query,inputs/'query-coco.json',out/f'query-{step:03d}',96)
            assert step==STEPS
            evaluate(val,BASE/'camera-val-coco.json',out/'val-final',1045)
            final = out / 'raw.pth'
            torch.save(dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
                            coefficient='fixed SGD, actual raw'),final)
            ledger.update(status='completed',updates=step,raw_sha256=sha(final))
        dump(out/'status.json',ledger)


if __name__=='__main__':
    main(*sys.argv[1:])
