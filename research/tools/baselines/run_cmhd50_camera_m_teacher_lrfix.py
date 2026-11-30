"""Frozen camera-only YOLOX-M teacher, fresh COCO, 4201/535 train/val."""
import os
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import math
import subprocess
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).resolve().parent))
from prepare_scene_baselines import sha,dump,CLASSES
DATA=ROOT/'DataSet/camera_compact_trainval'
BASE=ROOT/'runs/cmhd50_camera_m_teacher'
COUNTS={'train':4201,'val':535}
IMPLEMENTATION=['cmhd50_runtime.py','run_compact_camera_m_teacher.py','run_cmhd50_camera_m_teacher.py','run_cmhd50_camera_m_teacher_lrfix.py','weak_coverage_teacher_runtime.py',
    'scene_baseline_runtime.py','camera_baseline_runtime.py','run_scene_baseline.py','prepare_scene_baselines.py',
    'run_weak_coverage_camera_teacher.py']


def configure(args):
    from mmengine.config import Config
    cfg=Config.fromfile(str(args.repo/'configs/repro_cmold/teachers/t_camera_s_yoloxs.py'))
    cfg.model.camera_backbone.update(deepen_factor=.67,widen_factor=.75)
    cfg.model.camera_neck.update(in_channels=[192,384,768],out_channels=192,num_csp_blocks=2)
    cfg.model.camera_head.update(in_channels=192,feat_channels=192)
    for suffix in ('backbone','neck'):cfg.model['camera_'+suffix].init_cfg.checkpoint=str(args.checkpoint)
    cfg.model.data_preprocessor.update(mean=None,std=None,bgr_to_rgb=False,pad_value=114.)
    cfg.model.fused_sonar_head=None;cfg.model.uncoupled_sonar_head=None;cfg.model.fusion=dict(type='NoneFusion')
    cfg.model.loss_weights=dict(camera=1.,fused_sonar=0.,uncoupled_sonar=0.)
    pipe=[dict(type='AOLoadPaired'),dict(type='AOPairedResize',camera_size=(640,640),keep_ratio=True),
          dict(type='AOPackPairedInputs'),dict(type='SceneFixedCanvas')]
    def loader(role,shuffle):
        assert role in COUNTS
        return dict(batch_size=8,num_workers=2,persistent_workers=True,
            sampler=dict(type='DefaultSampler',shuffle=shuffle),collate_fn=dict(type='pseudo_collate'),
            dataset=dict(type='SceneSingleModalDataset',ann_file=str(DATA/f'camera-{role}-dataset.json'),
                         pipeline=deepcopy(pipe),serialize_data=False))
    cfg.train_dataloader=loader('train',True)
    cfg.val_dataloader=cfg.val_evaluator=cfg.val_cfg=None
    cfg.test_dataloader=cfg.test_evaluator=cfg.test_cfg=None
    cfg.train_pipeline=deepcopy(pipe);cfg.test_pipeline=deepcopy(pipe)
    cfg.randomness=dict(seed=0,deterministic=False);cfg.load_from=None;cfg.resume=False
    cfg.custom_hooks=list(cfg.custom_hooks)+[dict(type='FiniteCameraLossHook'),dict(type='SceneWeightIdentityHook'),
        dict(type='WeakCoverageTeacherValHook',data_root=str(DATA),expected_count=535,interval=10)]
    cfg.default_hooks.checkpoint=dict(type='CheckpointHook',interval=10,max_keep_ckpts=2,save_last=True)
    cfg.default_hooks.logger.interval=20
    cfg.custom_imports=dict(imports=['aodet.datasets','aodet.models','aodet.engine',
        'camera_baseline_runtime','scene_baseline_runtime','weak_coverage_teacher_runtime'],allow_failed_imports=False)
    cfg.experiment_name='cmhd50_camera_m_teacher'
    cfg.known_deviations=dict(data='frozen paired compact scene coverage split camera4201train/535val only',
        initialization='fresh COCO-M backbone/neck; random 3-class head; no UXO resume',
        geometry='SD640x360 keep_ratio fixed640 right/bottom pad114 BGR0-255',augmentation=False,
        development_history='old val/test used to define coverage, not untouched external blind evaluation',
        primary_weights='epoch50 explicit actual raw identity verified against live model; EMA separate')
    cfg.work_dir=str(args.work_dir)
    cfg.max_epochs=50; cfg.train_cfg.max_epochs=50
    cfg.warmup_epochs=0;cfg.num_last_epochs=0
    cfg.param_scheduler=[]
    cfg.custom_hooks.append(dict(type='CMHD50LearningRateHook'))
    cfg.custom_imports.imports.append('cmhd50_runtime')
    cfg.known_deviations.update(training='CMHD public scalar hyperparameters only, not full protocol reproduction',
        learning_rate='our full-run cosine without warmup; exact first/last update endpoints',
        paper_unspecified='COCO init, no augmentation, seed0, EMA, Nesterov, clipping, padding, decay exemptions')
    return cfg,loader


def verify_inputs():
    from PIL import Image
    proof=json.loads((DATA/'verification.json').read_text(encoding='utf-8'))
    assert proof['passed'] and proof['classes']==CLASSES and proof['only_camera_trainval']
    frozen=json.loads((BASE/'dataset-freeze.json').read_text(encoding='utf-8'))
    assert sha(DATA/'files-sha256.json')==proof['dataset_sha256']==frozen['dataset_sha256']
    files=json.loads((DATA/'files-sha256.json').read_text(encoding='utf-8'))
    assert all((DATA/name).resolve().is_relative_to(DATA.resolve()) and sha(DATA/name)==h for name,h in files.items())
    seen={};records={};groups={};members=json.loads((DATA/'trainval-members.json').read_text(encoding='utf-8'))
    for role,count in COUNTS.items():
        rows=json.loads((DATA/f'camera-{role}-dataset.json').read_text(encoding='utf-8'))
        coco=json.loads((DATA/f'camera-{role}-coco.json').read_text(encoding='utf-8'))
        assert len(rows)==len(coco['images'])==len(coco['annotations'])==count
        ims={i['id']:i for i in coco['images']};anns={a['image_id']:a for a in coco['annotations']}
        assert {r['sample_id'] for r in rows}=={r['sample'] for r in members[role]}
        for r in rows:
            assert r['role']==role and r['fp_sonar'] is None and not r['boxes_sonar'] and not r['labels_sonar']
            im=Image.open(DATA/r['fp_camera']);im.load();assert im.size==(640,360)
            ci=ims[r['coco_camera_image_id']];a=anns[ci['id']]
            assert ci['sample']==r['sample_id'] and ci['file_name']==r['fp_camera']
            assert r['boxes_camera']==[a['bbox']] and r['labels_camera']==[a['category_id']-1]
            b=a['bbox'];assert 0<=b[0]<b[0]+b[2]<=640 and 0<=b[1]<b[1]+b[3]<=360
            for key,mapping in [(r['sample_id'],seen),(r['recording'],records),(r['group_id'],groups)]:
                assert key not in mapping or mapping[key]==role;mapping[key]=role
    assert len(seen)==4736
    assert {role:sum(v==role for v in records.values()) for role in COUNTS}=={'train':35,'val':4}
    assert {role:sum(v==role for v in groups.values()) for role in COUNTS}=={'train':29,'val':4}
    # Windows absolute paths in preparation provenance are not interpreted as Linux paths.
    return proof


def main(variant=None):
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--work-dir',type=Path,required=True)
    p.add_argument('--mode',choices=['preflight','train'],required=True);a=p.parse_args()
    a.repo=a.repo.resolve();a.checkpoint=a.checkpoint.resolve();a.work_dir=a.work_dir.resolve();a.data=DATA;a.modality='camera'
    out=a.work_dir;assert not out.exists(),'Do not overwrite attempts'
    assert sha(a.checkpoint)=='eaab1cad97fa5f3b404db01e75e7cd7931b6d81a21b4c0fbee7be4eefea11488'
    proof=verify_inputs();sys.path.insert(0,str(a.repo))
    import torch
    torch.set_num_threads(8)
    from mmengine.runner import Runner
    import aodet.datasets,aodet.models,aodet.engine
    import camera_baseline_runtime,scene_baseline_runtime,weak_coverage_teacher_runtime
    from aodet.torch_load_compat import trusted_torch_load
    cfg,loader=configure(a)
    if variant is not None:
        variant.configure(cfg, a)
    import cmhd50_runtime
    out.mkdir(parents=True);cfg.dump(str(out/'resolved_config.py'))
    cfgproof=cfg.to_dict()
    cfgproof.pop('work_dir')
    cfgproof['fixed_val_spec']=loader('val',False)
    meta=dict(name='cmhd50_camera_m_teacher',status='configured',mode=a.mode,
        configured_at=datetime.now(timezone.utc).isoformat(),classes=CLASSES,epochs=50,batch=8,seed=0,
        train_images=4201,val_images=535,steps_per_epoch=526,total_updates=26300,augmentation=False,tail_batch=1,prior_recipe_match=False,
        initialization_sha256=sha(a.checkpoint),dataset_sha256=sha(DATA/'files-sha256.json'),
        freeze_sha256=sha(BASE/'dataset-freeze.json'),torch=torch.__version__,
        source_repo=str(a.repo),source_sha256={x.relative_to(a.repo).as_posix():sha(x) for folder in ['aodet','configs'] for x in sorted((a.repo/folder).rglob('*.py'))},
        implementation_sha256={n:sha(ROOT/'tools/baselines'/n) for n in IMPLEMENTATION},
        configuration_semantics_sha256=__import__('hashlib').sha256(json.dumps(cfgproof,sort_keys=True,default=str).encode()).hexdigest(),
        checkpoint_selection='epoch50 actual raw, live-identity verified; EMA separate',
        test_content_read=False,sonar_input=False,fresh_coco=True)
    if variant is not None:
        meta.update(name=cfg.experiment_name, augmentation=cfg.known_deviations.augmentation)
        meta['implementation_sha256'][variant.filename] = sha(Path(__file__).with_name(variant.filename))
    dump(out/'status.json',meta)
    assert torch.cuda.is_available();meta['gpu']=torch.cuda.get_device_name(0)
    (out/'pip-freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
    try:
        with trusted_torch_load():
            runner=Runner.from_cfg(cfg)
            assert len(runner.train_dataloader)==526 and len(runner.train_dataloader.dataset)==4201
            assert cfg.load_from is None and not cfg.resume and cfg.train_cfg.max_epochs==50
            if a.mode=='preflight':
                import run_scene_baseline as baseline
                baseline.COUNTS=COUNTS
                checks=baseline.preflight(runner,loader,a,a.checkpoint,out)
                if variant is not None:
                    checks['augmentation']=variant.preflight(runner, a, out)
                from mmengine.dataset import pseudo_collate
                from mmengine.hooks import EMAHook
                dl=runner.train_dataloader
                assert not dl.drop_last and dl.batch_size==8
                batches=list(dl.batch_sampler)
                assert len(batches)==526 and [len(xs) for xs in batches]==[8]*525+[1]
                assert sorted(i for xs in batches for i in xs)==list(range(4201))
                for key,indices in [('first_batch8',batches[0]),('tail_batch1',batches[-1])]:
                    batch=pseudo_collate([dl.dataset[i] for i in indices])
                    runner.model.train()
                    processed=runner.model.data_preprocessor(batch,training=True)
                    assert tuple(processed['inputs']['camera'].shape)==(len(indices),3,640,640)
                    assert processed['inputs']['sonar'] is None
                    loss,_=runner.model.parse_losses(runner.model(**processed,mode='loss'))
                    assert torch.isfinite(loss)
                    loss.backward()
                    grads=[p.grad for p in runner.model.parameters() if p.grad is not None]
                    assert grads and all(torch.isfinite(g).all() for g in grads)
                    runner.model.zero_grad(set_to_none=True)
                    checks[key]=dict(indices=indices,loss=float(loss.detach()),finite_gradients=True)
                sr=scene_baseline_runtime
                saved=torch.load(out/'preflight_identity.pth',map_location='cpu',weights_only=False)
                ema=next(h for h in runner.hooks if isinstance(h,EMAHook)).ema_model
                raw_state=sr.identified_state(saved,'raw')
                ema_state=sr.identified_state(saved,'ema')
                with torch.no_grad():
                    next(runner.model.camera_backbone.parameters()).add_(1)
                    next(ema.module.camera_backbone.parameters()).add_(1)
                assert not sr.equal_state(runner.model.state_dict(),raw_state)
                assert not sr.equal_state(ema.module.state_dict(),ema_state)
                runner.model.load_state_dict(raw_state,strict=True)
                ema.module.load_state_dict(ema_state,strict=True)
                assert sr.equal_state(runner.model.state_dict(),raw_state)
                assert sr.equal_state(ema.module.state_dict(),ema_state)
                checks['raw_ema_weights_strict_restore']=True
                checks['val_manifest_count']=COUNTS['val']
                runner.optim_wrapper=runner.build_optim_wrapper(cfg.optim_wrapper)
                from types import SimpleNamespace
                hook=cmhd50_runtime.CMHD50LearningRateHook()
                for step,want in [(0,.00125),(26299,.0000625)]:
                    hook.before_train_iter(SimpleNamespace(iter=step,optim_wrapper=runner.optim_wrapper),0)
                    assert all(abs(g['lr']-want)<1e-14 for g in runner.optim_wrapper.optimizer.param_groups)
                checks['learning_rate_endpoints']=[.00125,.0000625]
                checks['peak_cuda_mib']=round(torch.cuda.max_memory_allocated()/2**20,1)
                meta.update(status='preflight_passed',checks=checks)
            else:
                ready_path = BASE/'preflight_optimizer_build/status.json' if variant is None else out.parent/'preflight/status.json'
                ready=json.loads(ready_path.read_text())
                assert ready['status']=='preflight_passed'
                for k in ['initialization_sha256','dataset_sha256','freeze_sha256','source_sha256','implementation_sha256','configuration_semantics_sha256']:
                    assert ready[k]==meta[k],k
                meta.update(status='training',training_started_at=datetime.now(timezone.utc).isoformat());dump(out/'status.json',meta)
                runner.train()
                final=out/'epoch_50.pth';saved=torch.load(final,map_location='cpu',weights_only=False)
                assert saved['meta']['epoch']==50 and saved['meta']['iter']==26300
                for kind in ['raw','ema']:
                    torch.save(dict(state_dict=scene_baseline_runtime.identified_state(saved,kind),
                        workflow_weight_identity=dict(kind=kind,epoch=50,parent_sha256=sha(final),verified_against_live_models=True)),out/f'{kind}_epoch_50.pth')
                runner.model.load_state_dict(scene_baseline_runtime.identified_state(saved,'raw'),strict=True)
                from aodet.cuda_compat import install_nms_cpu_fallback
                install_nms_cpu_fallback()
                class Adapter:
                    def eval(self):runner.model.eval()
                    def test_step(self,batch):return {'camera':runner.model.test_step(batch)['camera']}
                metrics=camera_baseline_runtime.evaluate_val(Adapter(),Runner.build_dataloader(loader('val',False),seed=0),
                    DATA/'camera-val-coco.json',out/'val_actual_raw_epoch50')
                if variant is not None:
                    meta['comparison'] = variant.evaluate(runner, loader, metrics, out)
                meta.update(status='completed',val_pooled=metrics['pooled'],checkpoint_sha256=sha(final),
                            final_learning_rates=[g['lr'] for g in runner.optim_wrapper.optimizer.param_groups],completed_at=datetime.now(timezone.utc).isoformat())
    except BaseException as exc:
        meta.update(status='failed',error=repr(exc));raise
    finally:dump(out/'status.json',meta)
    print(json.dumps(meta),flush=True)


if __name__=='__main__':main()
