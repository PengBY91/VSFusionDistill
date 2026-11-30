"""Read-only collectors for current training and explicitly separate historical runs."""
from __future__ import annotations
import ast
import base64
import json
import math
from pathlib import Path
import re
import statistics
import copy
import subprocess
import threading
import time
from datetime import datetime,timezone,timedelta

ROOT=Path(__file__).resolve().parents[1]
REMOTE_RUN='cmhd50_camera_grenade_paired_4787'
SONAR_RUN='sonar_s_baseline_4787'
CAMERA_SCALE='camera_scale_4787'
CAMERA_L_RUN=f'{CAMERA_SCALE}_l'
CAMERA_S_DIR=f'{CAMERA_SCALE}/s'
KD_CLEAR='kd-clear'
KD_BLUR='kd-camera-blur'
REPARTITION='recording-repartition-5890'
NEW_A=f'{REPARTITION}/student-a'
NEW_TEACHER=f'{REPARTITION}/camera-teacher'
NEW_B=f'{REPARTITION}/student-b'
RESUME_RUNS={'recording_resume_a':f'{REPARTITION}/resume-ab/a',
             'recording_resume_b':f'{REPARTITION}/resume-ab/b'}
HALF_RUNS={'recording_half_a':f'{REPARTITION}/half-ab/a',
           'recording_half_b':f'{REPARTITION}/half-ab/b'}
FLAT_RUNS={**HALF_RUNS,**RESUME_RUNS}
CMOLD_RUNS={'cmold_topk_b':'cmold-topk-4787/b-cmold',
            'cmold_topk_a':'cmold-topk-4787/a-sonar'}
SONAR_2655_RUNS={'sonar_2655_t':'sonar-teacher-cmold-2655/t',
                'sonar_2655_c':'sonar-teacher-cmold-2655/c',
                'sonar_2655_a':'sonar-students-2655/a',
                'sonar_2655_b':'sonar-students-2655/b'}
LOCAL_CURRENT={'camera_s':CAMERA_S_DIR,'kd_clear':KD_CLEAR,'recording_a':NEW_A,**CMOLD_RUNS}
CAMERA_HISTORY={
    'camera-first-paired-1800': '相机 M · Train1800 整录音留出',
    'camera-first-paired-temporal': '相机 M · Train1800 同录音分时段',
    'camera-first-paired-matched': '相机 M · Train1800 最大条件支持',
    'camera-first-paired-reextracted': '相机 M · Train1800 换入 300 对',
}
BUDGET_HISTORY={
    'seed0-2': {'1800-a':'Train1800 纯声呐','1800-b':'Train1800 Top-1 KD',
                '3872-a':'Train3872 纯声呐','3872-b':'Train3872 Top-1 KD'},
    'components-seed0-1': {'a':'纯声呐','both':'两项 KD','cls':'仅分类',
                           'obj':'仅 objectness','gt-query':'框内选点'},
    'objectness-confirm-seed1-1': {'a':'纯声呐','obj':'仅 objectness'},
}
REMOTE_CURRENT={**SONAR_2655_RUNS,**FLAT_RUNS,'recording_teacher':NEW_TEACHER,'recording_b':NEW_B,
                'camera_teacher':REMOTE_RUN,'sonar_student':SONAR_RUN,'camera_l':CAMERA_L_RUN,'kd_blur':KD_BLUR}
CURRENT_ORDER=(*SONAR_2655_RUNS,*CMOLD_RUNS,*FLAT_RUNS,'recording_a','recording_b','recording_teacher',
               'kd_clear','kd_blur','camera_teacher','sonar_student','camera_s','camera_l')
REMOTE_HISTORY=(
    ('cmhd50_camera_grenade_recordings_4661','remote-cmhd50_camera_grenade_recordings_4661.json','相机 M · 燃烧弹录音扩充 · 4,661 train'),
    ('cmhd50_camera_grenade_sweep_fill','remote-cmhd50_camera_grenade_sweep_fill.json','相机 M · 燃烧弹扫拍补帧 · 4,490 train'),
    ('cmhd50_camera_flyby_expanded','remote-cmhd50_camera_flyby_expanded.json','相机 M · 全量补帧版 · 50 轮'),
    ('cmhd50_camera_scene_stratified','remote-cmhd50_camera_scene_stratified.json','相机 M · 场景分层抽样版 · 50 轮'),
    ('cmhd50_camera_light_affine','remote-cmhd50_camera_light_affine.json','相机 M · B 组 · 轻量增广 · 50 轮'),
    ('cmhd50_camera_m_teacher','remote-cmhd50_camera_m_teacher.json','相机 M · A 组 · 无增广 · 50 轮'),
    ('compact_camera_m_teacher','remote-compact_camera_m_teacher.json','相机 M · 200 轮 (4,201 train)'),
    ('weak_coverage_camera_m_teacher','remote-latest.json','相机 M · 上一版 (4,138 train)'),
)
LOCAL_RUN='compact_sonar_s_student'
CAMERA_HOST='workstation.example.invalid · WSL'

def remote_run_path(name):
    if name in SONAR_2655_RUNS.values():
        return f'/root/wzl/{name}'
    if name in (NEW_TEACHER,NEW_B,*FLAT_RUNS.values()):
        return f'/root/wzl/{REPARTITION}/runs/{name}'
    if name==CAMERA_L_RUN:
        return f'/root/wzl/{CAMERA_SCALE}/runs/{CAMERA_SCALE}/l'
    if name in ('cmhd50_camera_scene_stratified','cmhd50_camera_flyby_expanded'):
        return f'/root/wzl/{name}/run'
    if name in ('cmhd50_camera_m_teacher','cmhd50_camera_light_affine'):
        return f'/root/wzl/compact_camera_m_teacher/runs/{name}'
    return f'/root/wzl/{name}/runs/{name}'

TITLES={'sonar_student':'第 1 组 · 纯声呐 YOLOX-S 基线','camera_teacher':'相机教师 · 燃烧弹双端配对扩充 · 4,787 train',
        'sonar_2655_t':'Train2655 T · 纯声呐教师',
        'sonar_2655_c':'Train2655 C · CMOLD 蒸馏学生',
        'sonar_2655_a':'Train2655 A · 纯声呐学生',
        'sonar_2655_b':'Train2655 B · 普通声呐 KD',
        'cmold_topk_b':'Train4787 B · CMOLD 多候选蒸馏',
        'cmold_topk_a':'Train4787 A · 同卡纯声呐',
        'recording_half_a':'Train1936 A · 纯声呐',
        'recording_half_b':'Train1936 B · 清晰相机 Top-1 KD',
        'recording_resume_a':'同 5090 续训 A · 纯声呐',
        'recording_resume_b':'同 5090 续训 B · 清晰相机 Top-1 KD',
        'camera_s':'第 2 组 · 纯相机 YOLOX-S','camera_l':'第 2 组 · 纯相机 YOLOX-L',
        'kd_clear':'B 组 · 清晰相机 KD','kd_blur':'C 组 · 高斯模糊相机 KD',
        'recording_a':'新划分 A · 纯声呐 YOLOX-S · 5060 Ti',
        'recording_b':'新划分 B · 清晰相机 Top-1 KD · 5090',
        'recording_teacher':'新划分 · camera-M 教师 · 5090'}
LOCAL_HOSTS={'recording_a':'本地 5060 Ti · WSL','recording_b':'5090 · WSL','recording_teacher':'5090 · WSL'}

def read_json(path,default=None):
    try:return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError,ValueError):return default


def sonar_2655_test_results(root, items):
    source = root / 'runs/sonar-teacher-cmold-2655/test885'
    freeze = read_json(source / 'freeze.json', {}) or {}
    results = {group: items[f'sonar_2655_{group}']['test885'] for group in ('a', 'b')
               if items.get(f'sonar_2655_{group}', {}).get('test885')}
    for group in ('t', 'a', 'b', 'c'):
        proof = read_json(source / group / 'completion.json', {}) or {}
        identity = proof.get('weight_identity', {})
        if (proof.get('test_count', {}).get('images') == 885
                and freeze.get('staged_ledger_sha256') == proof.get('test_ledger_sha256')
                and identity.get('kind') == 'raw' and identity.get('epoch') == 50):
            metrics = read_json(source / group / 'metrics.json', {}) or {}
            if metrics.get('pooled'):
                results[group] = {key: metrics[key] for key in ('pooled', 'per_class')}
    return results


def repartition_results(root):
    """Read independently recomputed Val/Test metrics for the new split.

    The dashboard only displays existing evaluation files; it never evaluates a
    model or promotes a training-time monitor number to a Test result.
    """
    out={}
    base=Path(root)/'runs'/REPARTITION/'evaluation'
    for group in ('a','b','teacher'):
        for split in ('val','test'):
            metrics=read_json(base/f'{split}-{group}'/'metrics.json')
            pooled=metrics.get('pooled') if isinstance(metrics,dict) else None
            if not isinstance(pooled,dict) or not pooled:
                continue
            out.setdefault(group,{})[split]=dict(
                pooled=pooled,
                per_class={name:{k:scores.get(k) for k in ('mAP','AP50','AP75')}
                           for name,scores in (metrics.get('per_class') or {}).items()},
                counts=metrics.get('counts'),
                generated_at=metrics.get('generated_at'),
                same_scene=metrics.get('same_scene_development_comparison'))
    return out

def clean(value):
    if isinstance(value,float):return value if math.isfinite(value) else None
    if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean(v) for v in value]
    return value

def config_from_text(text):
    """Read only literal values and container constructors; never execute config code."""
    def literal(node):
        try:return ast.literal_eval(node)
        except (ValueError,TypeError):pass
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name):
            if node.func.id=='dict' and not node.args and all(k.arg is not None for k in node.keywords):
                return {k.arg:literal(k.value) for k in node.keywords}
            if node.func.id in ('list','tuple','set') and not node.keywords and len(node.args)<=1:
                return list(literal(node.args[0])) if node.args else []
        if isinstance(node,(ast.List,ast.Tuple)):return [literal(x) for x in node.elts]
        if isinstance(node,ast.Dict):return {literal(k):literal(v) for k,v in zip(node.keys,node.values)}
        raise ValueError('Not literal configuration')
    out={}
    try:tree=ast.parse(text)
    except SyntaxError:return out
    for n in tree.body:
        if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name):
            try:out[n.targets[0].id]=literal(n.value)
            except (ValueError,TypeError):pass
    return out

def parsed_scalars(text):
    rows=[]
    for line in text.splitlines():
        try:r=json.loads(line)
        except ValueError:continue  # a writer may currently have a partial last line
        if isinstance(r,dict) and isinstance(r.get('iter'),int) and 'loss' in r:rows.append(r)
    return rows

def sample_rows(rows,limit=700):
    if len(rows)<=limit:return rows
    indices={round(i*(len(rows)-1)/(limit-1)) for i in range(limit)}
    return [rows[i] for i in sorted(indices)]

def read_text(path):
    try:return Path(path).read_text(encoding='utf-8',errors='replace')
    except OSError:return ''

def tail(path,limit=36):
    try:
        with Path(path).open('rb') as f:
            f.seek(0,2);f.seek(max(0,f.tell()-40000));return f.read().decode('utf-8',errors='replace').splitlines()[-limit:]
    except OSError:return []

def run_timing(status,session):
    """Use recorded start time or MMEngine session time, never file-copy time."""
    def parse(value):
        if not isinstance(value,str):return None
        try:
            dt=datetime.fromisoformat(value.replace('Z','+00:00'))
            return dt.replace(tzinfo=timezone(timedelta(hours=8))) if dt.tzinfo is None else dt
        except ValueError:return None
    source=next((key for key in ('training_started_at','started_at') if parse(status.get(key))),None)
    start=parse(status.get(source)) if source else None
    if start is None:
        try:start=datetime.strptime(session,'%Y%m%d_%H%M%S').replace(tzinfo=timezone(timedelta(hours=8)));source='MMEngine session'
        except (ValueError,TypeError):pass
    end=next((dt for key in ('training_completed_at','completed_at','stopped_at','failed_at') if (dt:=parse(status.get(key))) is not None),None)
    return dict(started_at=start.timestamp() if start else None,ended_at=end.timestamp() if end else None,start_source=source,session=session)

def order_history(views):
    # Missing times remain unnumbered at the end; ties use the path for stable order.
    known=sorted((v for v in views if v['timing']['started_at'] is not None),key=lambda v:(v['timing']['started_at'],v['id']))
    for number,view in enumerate(known,1):view['history_number']=number
    unknown=sorted((v for v in views if v['timing']['started_at'] is None),key=lambda v:v['id'])
    return list(reversed(known))+unknown

def collect_files(base, *, flat=False, status_name='status.json'):
    """Works both here and in the identical standard-library remote probe."""
    base=Path(base);train=base if flat else base/'train'
    status=read_json(train/status_name,{})
    scalar_files=sorted(train.glob('*/vis_data/scalars.json'))
    sp=scalar_files[-1] if scalar_files else train/'vis_data/scalars.json'
    rows=parsed_scalars(read_text(sp))
    cfg=read_text(train/'resolved_config.py')
    if not cfg:
        configs=sorted(train.glob('*/vis_data/config.py'))
        if configs:cfg=read_text(configs[-1])
    results=[]
    candidates=list(train.glob('monitor_val_actual_raw_epoch*/metrics.json'))
    if flat and base.parent.name=='resume-ab':
        prefix=base.parent.parent/'early-ab'/base.name
        candidates.append(prefix/'monitor_val_actual_raw_epoch010/metrics.json')
    final_epoch=status.get('epochs') or (status.get('completed_epochs') if status.get('status')=='completed' else None)
    final_epoch=final_epoch or (50 if status.get('name')=='kd-clear' else 200)
    final=train/f'val_actual_raw_epoch{final_epoch}/metrics.json'
    if final.exists():candidates.append(final)
    for path in candidates:
        metrics=read_json(path)
        if not isinstance(metrics,dict) or not isinstance(metrics.get('pooled'),dict):continue
        m=re.search(r'epoch(\d+)',path.parent.name)
        scene_metrics=read_json(path.with_name('scene-metrics.json'))
        if isinstance(scene_metrics,dict) and isinstance(scene_metrics.get('per_scene'),dict):
            metrics.update({k:scene_metrics[k] for k in ('per_scene','lowest_AP_scene','lowest_AP') if k in scene_metrics})
        is_final=path==final or (not final.exists() and m and int(m[1])==final_epoch
            and status.get('status')=='completed' and status.get('val_pooled')==metrics['pooled'])
        if not is_final and not final.exists() and m and int(m[1])==final_epoch:
            is_final=status.get('status')=='completed' and isinstance(status.get('val_scene_metrics'),dict)
        if flat and status_name=='status.json' and m and int(m[1])==final_epoch:
            is_final=(status.get('status')=='completed' and bool(status.get('raw_sha256'))
                      and (train/f'raw_epoch_{final_epoch}.pth').is_file())
        results.append(dict(epoch=int(m[1]) if m else None,kind='actual_raw',split='val',
            final=bool(is_final),metrics=metrics,path=str(path),updated_at=path.stat().st_mtime))
    results.sort(key=lambda v:(v['epoch'] or 0,v['final']))
    logfile=base.parent/f'{base.name}.log' if flat else base/'train.log'
    if flat and not logfile.exists() and (base/'train.log').exists():
        logfile=base/'train.log'
    if not logfile.exists():
        found=sorted(train.glob('*/*.log'));logfile=found[-1] if found else logfile
    logs=tail(logfile)
    activity=sp if sp.exists() else logfile
    log_age=max(0,time.time()-activity.stat().st_mtime) if activity.exists() else None
    timing=run_timing(status,sp.parent.parent.name if re.fullmatch(r'\d{8}_\d{6}',sp.parent.parent.name) else None)
    timing['last_log_at']=activity.stat().st_mtime if activity.exists() else None
    launch=next((state for name in ('launcher-status.json','remote-launch-lrfix-status.json',
                                  'launch-status.json','remote-launch-status.json')
                 if (state:=read_json(base/name)) is not None),{})
    freeze=read_json(base/'dataset-freeze.json')
    if flat:
        freeze=read_json(base.parent.parent/'data/dataset-freeze.json',{}) or {}
        batch=(config_from_text(cfg).get('train_dataloader') or {}).get('batch_size')
        train_count=(status.get('counts') or freeze.get('counts') or {}).get('train')
        if batch and train_count and train_count%batch==0:
            freeze['steps_per_epoch']=train_count//batch
    if freeze is None:freeze=read_json(base/'data/dataset-freeze.json')
    if freeze is None and base.name in ('run','s','l'):
        freeze=read_json(base.parent/'data/dataset-freeze.json',{})
    return dict(status=status,freeze=freeze or {},launch=launch,
        config_text=cfg,rows=sample_rows(rows),record_count=len(rows),last=rows[-1] if rows else None,
        speed=statistics.median([r['time'] for r in rows[-30:] if isinstance(r.get('time'),(int,float)) and math.isfinite(r['time'])]) if any(isinstance(r.get('time'),(int,float)) and math.isfinite(r['time']) for r in rows[-30:]) else None,
        results=results,logs=logs,log_age=log_age,timing=timing,run_path=str(base),log_path=str(logfile),
        captured_at=time.time(),final_checkpoint_present=(train/f'epoch_{final_epoch}.pth').is_file(),
        raw_export_present=(train/f'raw_epoch_{final_epoch}.pth').is_file(),ema_export_present=(train/f'ema_epoch_{final_epoch}.pth').is_file())

def gpu_probe():
    try:
        result=subprocess.run(['nvidia-smi','--query-gpu=name,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=4)
        p=[v.strip() for v in result.stdout.splitlines()[0].split(',')]
        return dict(name=p[0],used_mib=float(p[1]),total_mib=float(p[2]),util=float(p[3]))
    except (OSError,ValueError,IndexError,subprocess.TimeoutExpired):return None

def build_view(raw,identity,now=None):
    identity=dict(identity);connection_error=identity.pop('error',None)
    now=now or time.time();meta=raw.get('status') or {};freeze=raw.get('freeze') or {}
    cfg=config_from_text(raw.get('config_text',''));last=raw.get('last') or {}
    max_epochs=meta.get('epochs') or freeze.get('epochs') or (cfg.get('train_cfg') or {}).get('max_epochs')
    if not max_epochs and meta.get('status')=='completed':
        max_epochs=meta.get('completed_epochs')
    steps=meta.get('steps_per_epoch') or freeze.get('steps_per_epoch')
    total=meta.get('total_updates') or freeze.get('total_updates') or meta.get('steps')
    if not total and steps and max_epochs:total=steps*max_epochs
    if not steps and total and max_epochs and total%max_epochs==0:steps=total//max_epochs
    current=last.get('iter');epoch=last.get('epoch');declared=meta.get('status','unknown')
    if (declared=='completed' and total and meta.get('updates')==total and max_epochs
            and meta.get('completed_epochs')==max_epochs
            and raw.get('final_checkpoint_present') and raw.get('raw_export_present')):
        # The final verified checkpoint can fall after the last scalar logging interval.
        current,epoch=total,max_epochs
    connection=identity.get('connected',True);age=max(0,now-raw.get('captured_at',now))
    logs_age=raw.get('log_age');effective_age=logs_age+age if logs_age is not None else None
    state=declared
    if declared=='completed':state='completed'  # metadata is never overridden merely because old logs are old
    elif declared in ('queued','blocked'):state=declared
    elif declared=='archived':state='archived'  # imported historical snapshots are not live connections
    elif declared.startswith('stopped'):state='stopped'
    elif declared=='failed' or (raw.get('launch') or {}).get('status')=='failed':state='failed'
    elif not connection or age>75:state='offline'
    elif declared=='training':
        state='stale' if effective_age is not None and effective_age>180 else ('training' if current is not None else 'starting')
    elif declared in ('configured','preflight_passed','unknown'):
        state='preflight' if 'preflight' in (raw.get('launch') or {}).get('status','') else 'starting'
    nonfinite=any(isinstance(v,(int,float)) and not math.isfinite(v) for k,v in last.items()
                  if k in ('loss','grad_norm') or k.startswith('kd/loss_'))
    if nonfinite and state in ('training','stale'):state='attention'
    pct=min(100,max(0,current/total*100)) if total and current is not None else None
    # A declared completion alone cannot manufacture 200 epochs or a 100% bar.
    in_epoch=current-(epoch-1)*steps if current is not None and epoch and steps else None
    speed=raw.get('speed');eta=max(0,total-current)*speed if total and current is not None and speed and state=='training' else None
    latest=(raw.get('results') or [None])[-1]
    model=cfg.get('model') or {};side='sonar' if model.get('camera_head') is None else 'camera'
    head=model.get('uncoupled_sonar_head') if side=='sonar' else model.get('camera_head')
    loader=cfg.get('train_dataloader') or {};opt=cfg.get('optim_wrapper') or {}
    pipeline=(loader.get('dataset') or {}).get('pipeline') or []
    resize=next((p for p in pipeline if isinstance(p,dict) and p.get('type')=='AOPairedResize'),{})
    canvas=any(isinstance(p,dict) and p.get('type')=='SceneFixedCanvas' for p in pipeline)
    input_size=resize.get(side+'_size')
    input_summary=(f"{'等比' if resize.get('keep_ratio') else '固定尺寸'} resize 到 {input_size[0]}×{input_size[1]}" if input_size else '见实际 pipeline')
    if canvas:input_summary+=f"，右/底 pad {(model.get('data_preprocessor') or {}).get('pad_value',114):g}"
    derived_size=(model.get(side+'_backbone') or {}).get('widen_factor')
    capacity='M' if derived_size==.75 else 'S' if derived_size==.5 else 'L' if derived_size==1 else ''
    title=identity.get('title') or meta.get('name') or identity['id']
    counts=meta.get('counts') or freeze.get('counts') or {}
    configuration=dict(model='YOLOX-'+capacity if capacity else (model.get('type') or freeze.get('model') or '未知'),
        modality=side,batch=meta.get('batch') or loader.get('batch_size'),seed=meta.get('seed',freeze.get('seed',(cfg.get('randomness') or {}).get('seed'))),
        epochs=max_epochs,train_images=meta.get('train_images') or freeze.get('train') or counts.get('train'),
        val_images=meta.get('val_images') or freeze.get('val') or counts.get('val'),
        train_recordings=freeze.get('train_recordings'),val_recordings=freeze.get('val_recordings'),
        train_groups=freeze.get('train_groups'),val_groups=freeze.get('val_groups'),
        optimizer=opt.get('optimizer'),wrapper=opt.get('type'),clip_grad=opt.get('clip_grad'),
        schedule=cfg.get('param_scheduler'),pipeline=pipeline,input_summary=input_summary,initialization_sha256=meta.get('initialization_sha256'),
        dataset_sha256=meta.get('dataset_sha256') or freeze.get('dataset_sha256'),manifest_sha256=freeze.get('source_manifest_sha256'),
        source_protocol_sha256=freeze.get('source_protocol_sha256'),
        distillation=meta.get('distillation',bool(model.get('cmold') or model.get('distillation') or cfg.get('rank_kd'))),
        legacy=declared=='archived',
        checkpoint_selection=meta.get('checkpoint_selection'),
        resumed_updates=meta.get('resumed_updates'),
        test_cfg=model.get('test_cfg'),heads=dict(camera=model.get('camera_head') is not None,sonar=head is not None),
        augmentation=meta.get('augmentation',freeze.get('augmentation',(cfg.get('known_deviations') or {}).get('augmentation'))),
        development_history=freeze.get('old_val_test_development_history'),fresh_coco=meta.get('fresh_coco',freeze.get('fresh_coco')))
    return dict(**identity,state=state,declared_status=declared,observed_at=raw.get('captured_at'),snapshot_age=age,
        experiment_name=meta.get('name') or cfg.get('experiment_name') or identity['id'],timing=raw.get('timing',{}),
        log_age=effective_age,progress=dict(epoch=epoch,in_epoch=in_epoch,steps_per_epoch=steps,epochs=max_epochs,
            current=current,total=total,percent=pct,eta_seconds=eta,seconds_per_iter=speed),
        last=clean(last),configuration=configuration,series=clean(raw.get('rows',[])),results=raw.get('results',[]),
        latest_val=latest,test885=raw.get('test885'),logs=raw.get('logs',[]),record_count=raw.get('record_count',0),
        run_path=raw.get('run_path'),log_path=raw.get('log_path'),gpu=raw.get('gpu'),
        error=connection_error or meta.get('error'),
        artifacts=dict(final_checkpoint=raw.get('final_checkpoint_present',False),raw_export=raw.get('raw_export_present',False),ema_export=raw.get('ema_export_present',False)),
        config_text=raw.get('config_text',''),nonfinite=nonfinite)

class Monitor:
    def __init__(self,workflow=ROOT,remote=True):
        self.root=Path(workflow);self.remote_enabled=remote;self.lock=threading.Lock();self.stop=threading.Event()
        self.items={};self.history=[];self.remote_errors={}
        self.remote_lock=threading.Lock()
        self.cache=self.root/'dashboard/cache';self.cache.mkdir(exist_ok=True)
        self.combinations=read_json(self.cache/'sonar-2655-combinations.json',{}) if remote else {}
        for key,name in (REMOTE_CURRENT.items() if remote else ()):
            saved=read_json(self.cache/f"remote-{name.replace('/','__')}.json")
            if isinstance(saved,dict) and saved.get('run_path')==remote_run_path(name):
                self.items[key]=build_view(saved,dict(id=key,title=TITLES[key],host=CAMERA_HOST,scope='current',connected=False,error='等待重新连接'))

    def start(self):
        threading.Thread(target=self.local_loop,daemon=True).start()
        if self.remote_enabled:
            for key,name in REMOTE_CURRENT.items():
                threading.Thread(target=self.remote_loop,args=(key,name),daemon=True).start()
            threading.Thread(target=self.combinations_loop,daemon=True).start()

    def combinations_loop(self):
        probe=Path(__file__).with_name('combination_probe.py')
        payload=base64.b64encode(probe.read_bytes()).decode('ascii')
        command=('wsl -d Ubuntu-22.04 -u root -e timeout --signal=KILL 18 python3 -B -c '
                 f'"import base64;exec(base64.b64decode(\'{payload}\'))" '
                 '/root/wzl/sonar-2655-combinations /root/wzl/sonar-teacher-cmold-2655 /root/wzl/sonar-students-2655')
        ssh=['ssh','-F',str(ROOT/'tools/maintenance/ssh-5090.conf'),'5090-training',command]
        cache=self.cache/'sonar-2655-combinations.json'
        while not self.stop.is_set():
            try:
                with self.remote_lock:
                    result=subprocess.run(ssh,capture_output=True,timeout=28,check=True)
                view=json.loads(result.stdout)
                if view:
                    view.update(observed_at=time.time(),connected=True)
                    temporary=cache.with_suffix('.tmp')
                    temporary.write_text(json.dumps(clean(view)),encoding='utf-8')
                    temporary.replace(cache)
                with self.lock:
                    self.combinations=view
            except (OSError,ValueError,subprocess.SubprocessError):
                with self.lock:
                    if self.combinations:
                        self.combinations={**self.combinations,'connected':False}
            self.stop.wait(60)

    def local_loop(self):
        ticks=0
        while not self.stop.is_set():
            try:
                local_gpu=gpu_probe()
                for key, name in LOCAL_CURRENT.items():
                    base=self.root/'runs'/name
                    if key in CMOLD_RUNS and not base.is_dir():
                        continue
                    raw=collect_files(base)
                    if key=='cmold_topk_a' and not raw['status']:
                        ready=read_json(base/'preflight/status.json',{}) or {}
                        other=read_json(base.parent/'b-cmold/train/status.json',{}) or {}
                        raw['status']={**ready,'status':('queued' if other.get('status')!='failed' else 'blocked'),
                                       'distillation':False} if ready.get('status')=='preflight_passed' else {}
                        raw['config_text']=read_text(base/'preflight/resolved_config.py')
                    raw['gpu']=local_gpu
                    view=build_view(raw,dict(id=key,title=TITLES[key],host='本地 · WSL',scope='current',connected=True))
                    with self.lock:self.items[key]=view
                if not self.remote_enabled:
                    raw=collect_files(self.root/'runs'/LOCAL_RUN);raw['gpu']=local_gpu
                    view=build_view(raw,dict(id='sonar_student',title='单声呐学生 · 4,201 train',host='本地 · WSL',scope='current',connected=True))
                    with self.lock:self.items['sonar_student']=view
                if ticks%12==0:self.collect_history()
            except Exception as exc:
                with self.lock:
                    if not self.remote_enabled and 'sonar_student' in self.items:self.items['sonar_student']['error']=str(exc)
            ticks+=1;self.stop.wait(5)

    def collect_history(self):
        from legacy_results import load_catalog, associated_results
        catalog=load_catalog(self.root/'dashboard')
        views=[]
        current_local={*LOCAL_CURRENT.values(), *SONAR_2655_RUNS.values(), KD_BLUR, NEW_TEACHER, NEW_B,
                       'recording-paper-scale/camera-coverage-controlled/b-coverage',
                       SONAR_RUN if self.remote_enabled else LOCAL_RUN}
        if self.remote_enabled:current_local.add(f'{CAMERA_SCALE}/l')
        for status in sorted((self.root/'runs').glob('**/train/status.json')):
            base=status.parent.parent
            relative=base.relative_to(self.root/'runs').as_posix()
            if relative in current_local or base.name in CAMERA_HISTORY:continue
            # Keep attempts separate. A stopped run and its successful rerun are different records.
            raw=collect_files(base)
            identity=dict(id='history:'+relative,title=relative,host='本地记录',scope='history',connected=True)
            view=build_view(raw,identity)
            views.append(view)
        for name,title in CAMERA_HISTORY.items():
            base=self.root/'runs/recording-paper-scale'/name
            flat=name!='camera-first-paired-temporal'
            raw=collect_files(base,flat=flat,status_name='train-status.json' if flat else 'status.json')
            status=raw['status']
            if status.get('status')!='completed':
                continue
            raw['status']={**status,'counts':{'train':1800,'val':600},'total_updates':status.get('updates')}
            for result in raw['results']:
                saved=(status.get('val') or {}).get(str(result['epoch']),{})
                if result['epoch']==status.get('completed_epochs') and saved.get('pooled')==result['metrics']['pooled']:
                    result['final']=True
            host=(status.get('identity') or {}).get('gpu') or '已归档'
            views.append(build_view(raw,dict(id='history:camera:'+name,title=title,host=host,scope='history')))
        for family,arms in BUDGET_HISTORY.items():
            for arm,title in arms.items():
                base=self.root/'runs'/REPARTITION/'sonar-label-budget'/family/f'train-{arm}'
                raw=collect_files(base,flat=True)
                status=raw['status']
                if status.get('status')!='completed':
                    continue
                label=title if family=='seed0-2' else f"{'短试' if family=='components-seed0-1' else 'seed 1'} · {title}"
                raw['status']={**status,'counts':{'train':status.get('budget'),'val':1045},
                               'distillation':arm!='a' and not arm.endswith('-a')}
                views.append(build_view(raw,dict(id=f'history:budget:{family}:{arm}',title=label,
                    host=status.get('gpu') or '已归档',scope='history')))
        for name, filename, title in REMOTE_HISTORY:
            previous=read_json(self.cache/filename)
            if (isinstance(previous,dict) and previous.get('run_path')==remote_run_path(name)
                    and (previous.get('status') or {}).get('status')=='completed'):
                views.append(build_view(previous,dict(id='history:5090:'+name,title=title,
                    host=CAMERA_HOST,scope='history',connected=True)))
        archive=read_json(self.cache/'legacy-history.json',{}) or {}
        for record in archive.get('records',[]):
            identity=dict(id=record['id'],title=record['name'],host=record['host'],scope='history',connected=True)
            view=build_view(record['raw'],identity)
            view['archive_imported_at']=archive.get('imported_at')
            view['mirrors']=record.get('mirrors',[])
            view['source_root']=record.get('root')
            view['legacy_results']=associated_results(view,catalog)
            views.append(view)
        views=order_history(views)
        with self.lock:
            for view in views:self.items[view['id']]=view
            self.history=[view['id'] for view in views]

    def remote_loop(self,key,name):
        path=remote_run_path(name)
        cache=self.cache/f"remote-{name.replace('/','__')}.json"
        probe=f'/root/wzl/{REPARTITION}/dashboard/remote_probe.py'
        command=f'wsl -d Ubuntu-22.04 -u root -e timeout --signal=KILL 18 python3 {probe} {path}'
        if key in ('sonar_2655_a', 'sonar_2655_b'):
            import base64
            group = key[-1]
            score = f'/root/wzl/sonar-teacher-cmold-2655/test885/{group}'
            code = f'''import hashlib,json,os,sys
from pathlib import Path
os.environ['PATH']='/usr/lib/wsl/lib:'+os.environ.get('PATH','')
sys.path.insert(0,str(Path({probe!r}).parent))
from monitor import collect_files,gpu_probe
raw=collect_files(Path({path!r}))
raw['gpu']=gpu_probe()
score=Path({score!r})
if (score/'completion.json').is_file():
    proof=json.loads((score/'completion.json').read_bytes())
    identity=proof['weight_identity']
    payload=(score/'metrics.json').read_bytes()
    release=json.loads((score.parent/'data/dataset-freeze.json').read_bytes())
    if (identity['kind']=='raw' and identity['epoch']==50 and proof['test_count']['images']==885
            and proof['train']=={(path + '/train')!r} and proof['test_ledger_sha256']==release['dataset_sha256']
            and hashlib.sha256(payload).hexdigest()==proof['metrics_sha256']):
        metrics=json.loads(payload)
        raw['test885']={{name:metrics[name] for name in ('pooled','per_class')}}
print(json.dumps(raw))
'''
            payload=base64.b64encode(code.encode()).decode()
            command=('wsl -d Ubuntu-22.04 -u root -e timeout --signal=KILL 18 python3 -c '
                     f'"import base64;exec(base64.b64decode(\'{payload}\'))"')
        if key in FLAT_RUNS:
            # Send the standard-library collector for the flat continuation layout.
            import base64
            import inspect
            import zlib
            functions=[read_json,read_text,parsed_scalars,sample_rows,tail,run_timing,
                       config_from_text,collect_files,gpu_probe]
            code=('import ast,json,math,os,time,re,statistics,subprocess\nfrom pathlib import Path\n'
                  'from datetime import datetime,timezone,timedelta\n'
                  "os.environ['PATH']='/usr/lib/wsl/lib:'+os.environ.get('PATH','')\n")
            code+='\n'.join(inspect.getsource(f) for f in functions)
            code+=f"\nr=collect_files({path!r},flat=True);r['gpu']=gpu_probe();print(json.dumps(r))\n"
            payload=base64.b64encode(zlib.compress(code.encode())).decode()
            command=('wsl -d Ubuntu-22.04 -u root -e timeout --signal=KILL 18 python3 -c '
                     f'"import base64,zlib;exec(zlib.decompress(base64.b64decode(\'{payload}\')))"')
        ssh_config=ROOT/'tools/maintenance/ssh-5090.conf'
        assert ssh_config.is_file(), '缺少已验证的 5090 独立 SSH 配置'
        ssh=['ssh','-F',str(ssh_config),'5090-training',command]
        while not self.stop.is_set():
            try:
                try:
                    with self.remote_lock:
                        result=subprocess.run(ssh,capture_output=True,timeout=28)
                except subprocess.TimeoutExpired as exc:
                    raise RuntimeError('5090 采集超时') from exc
                if result.returncode:raise RuntimeError(result.stderr.decode('utf-8',errors='replace').strip()[:240] or f'SSH exit {result.returncode}')
                raw=json.loads(result.stdout.decode('utf-8'))
                # The experiment name in status is descriptive (for example
                # recording_repartition_camera_m), not the directory name.
                # remote_probe already collected this exact path; require a
                # status or launcher record rather than name equality.
                if raw.get('run_path')!=path or not (raw.get('status') or raw.get('launch')):
                    raise RuntimeError(f'未读取到 {name} 的训练状态')
                # Collection freshness uses this computer's clock; remote log age uses its own clock.
                raw['captured_at']=time.time()
                view=build_view(raw,dict(id=key,title=TITLES[key],host=CAMERA_HOST,scope='current',connected=True))
                temporary=cache.with_suffix('.tmp');temporary.write_text(json.dumps(clean(raw),ensure_ascii=False),encoding='utf-8')
                temporary.replace(cache)
                with self.lock:self.items[key]=view;self.remote_errors.pop(key,None)
            except Exception as exc:
                with self.lock:
                    self.remote_errors[key]=str(exc)
                    if key in self.items:
                        v=self.items[key];v['connected']=False;v['error']=str(exc)
                        if v['state'] not in ('completed','failed','stopped'):v['state']='offline'
                        v['progress']['eta_seconds']=None
            self.stop.wait(60)

    def overview(self):
        with self.lock:
            items=dict(self.items);history=list(self.history);errors=dict(self.remote_errors);combos=self.combinations
        def compact(v):
            v=self.detail(v['id']) or v
            compacted={k:v.get(k) for k in ['id','title','experiment_name','timing','history_number','host','scope','state','connected','declared_status','observed_at','log_age','progress','latest_val','configuration','gpu','error','camera_teacher_baseline','sonar_baseline']}
            compacted['legacy_result_count']=len(v.get('legacy_results',[]))
            return compacted
        current=[]
        for key in CURRENT_ORDER:
            if key in items:
                current.append(compact(items[key]))
            elif key in CMOLD_RUNS and not (self.root/'runs'/CMOLD_RUNS[key]).is_dir():
                continue
            elif key in ('camera_teacher',*LOCAL_CURRENT) or self.remote_enabled:
                current.append(dict(id=key,title=TITLES[key],host=LOCAL_HOSTS.get(key,'本地 · WSL' if key in ('camera_s','kd_clear') else CAMERA_HOST),scope='current',
                    state='offline' if key in errors else 'connecting',connected=False,error=errors.get(key)))
        m_reference=next((v['camera_teacher_baseline']['val445']['pooled']
                          for v in current if v.get('camera_teacher_baseline')),None)
        if m_reference is None:
            archived=read_json(self.root/'runs'/REMOTE_RUN/'bomb-val-test-swap/val-metrics.json',{}) or {}
            m_reference=archived.get('pooled')
        def pooled_val(runs):
            return {key: {r['epoch']: r['metrics']['pooled']
                          for r in (items.get(key,{}).get('results') or [])}
                    for key in runs}
        from recent_results import recent_comparisons
        return clean(dict(now=time.time(),current=current,history=[compact(items[k]) for k in history if k in items],
            camera_scale_m_val445=m_reference,polling=dict(local=5,remote=60),remote_enabled=self.remote_enabled,
            repartition_results=repartition_results(self.root),
            sonar_2655_test=sonar_2655_test_results(self.root, items),
            sonar_2655_combinations=combos,
            resume_val=pooled_val(RESUME_RUNS),half_val=pooled_val(HALF_RUNS),
            cmold_val=pooled_val(CMOLD_RUNS),recent_comparisons=recent_comparisons(self.root)))

    def detail(self,key):
        with self.lock:view=copy.deepcopy(self.items.get(key))
        if view is None:return None
        # Freshness is computed at response time even if a collector becomes stuck.
        view=json.loads(json.dumps(clean(view)));age=max(0,time.time()-(view.get('observed_at') or time.time()))
        view['snapshot_age']=age
        if view['scope']=='current' and age>75 and view['state'] in ('training','starting','stale','attention'):
            view['state']='offline';view['connected']=False;view['progress']['eta_seconds']=None
        if key=='camera_teacher' and view.get('experiment_name')==REMOTE_RUN and view['state']=='completed':
            source=self.root/'runs'/REMOTE_RUN/'bomb-val-test-swap'
            val=read_json(source/'val-metrics.json',{}) or {}
            test=read_json(source/'test-metrics.json',{}) or {}
            if all(isinstance(scores.get('pooled'),dict) and isinstance(scores.get('per_class'),dict)
                   for scores in (val,test)):
                view['camera_teacher_baseline']=dict(epoch=50,val445=val,test608=test)
        if key=='sonar_student' and view.get('experiment_name')==SONAR_RUN and view['state']=='completed':
            source=self.root/'runs'/SONAR_RUN
            val=read_json(source/'train/monitor_val_actual_raw_epoch050/metrics.json',{}) or {}
            test=read_json(source/'test608/metrics.json',{}) or {}
            proof=read_json(source/'test608/completion-verification.json',{}) or {}
            identity=proof.get('weight_identity') or {}
            if (proof.get('images_evaluated')==608 and identity.get('epoch')==50 and identity.get('kind')=='raw'
                and all(isinstance(scores.get('pooled'),dict) and isinstance(scores.get('per_class'),dict)
                        for scores in (val,test))):
                view['sonar_baseline']=dict(epoch=50,val445=val,test608=test)
        return view
