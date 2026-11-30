"""Import existing training sessions only; no checkpoints, predictions or datasets are read."""
import base64
import hashlib
import inspect
import json
from pathlib import Path
import re
import statistics
import subprocess
import time
from datetime import datetime,timezone,timedelta
from monitor import read_text,parsed_scalars,sample_rows,tail,run_timing,clean,config_from_text

HERE=Path(__file__).resolve().parent

def scan_sessions(roots,host):
    records=[];skipped=[]
    for root_name in roots:
        root=Path(root_name)
        if not root.is_dir():continue
        for scalar in sorted(root.glob('**/vis_data/scalars.json')):
            relative=scalar.relative_to(root)
            if any(re.search(r'(^|_)(eval|test|preflight)(_|$)',p,re.I) for p in relative.parts[:-3]):continue
            session=scalar.parent.parent
            if not re.fullmatch(r'\d{8}_\d{6}',session.name):continue
            content=read_text(scalar);rows=parsed_scalars(content)
            if not rows:
                skipped.append(str(scalar));continue
            run=session.parent;name=run.relative_to(root).as_posix()
            log=session/(session.name+'.log')
            activity=log if log.exists() else scalar
            timing=run_timing({},session.name);timing['last_log_at']=activity.stat().st_mtime
            config_text=read_text(scalar.parent/'config.py');cfg=config_from_text(config_text)
            meta=dict(name=name,status='archived',seed=(cfg.get('randomness') or {}).get('seed'),
                epochs=(cfg.get('train_cfg') or {}).get('max_epochs'),batch=(cfg.get('train_dataloader') or {}).get('batch_size'))
            raw=dict(status=meta,freeze={},launch={},
                config_text=config_text,rows=sample_rows(rows),record_count=len(rows),last=rows[-1],
                results=[],logs=tail(log),log_age=None,speed=None,run_path=str(run),log_path=str(log),
                captured_at=time.time(),timing=timing)
            records.append(dict(name=name,host=host,root=str(root),session=session.name,
                scalar_sha256=hashlib.sha256(content.encode()).hexdigest(),raw=raw))
    return dict(records=records,skipped_without_training_rows=skipped)

def combine_sessions(records):
    unique={}
    for record in records:
        # Same run/session/content on the same source machine can have several mirrors.
        key=(record['host'],record['name'].split('/')[-1],record['session'],record['scalar_sha256'])
        if key in unique:
            item=unique[key]
            if record['root'].startswith('/root/'):
                record=dict(record);record['id']=item['id'];record['mirrors']=item['mirrors']+[item['raw']['run_path']];unique[key]=record
            else:item['mirrors'].append(record['raw']['run_path'])
            continue
        item=dict(record);item['mirrors']=[]
        item['id']='legacy:'+hashlib.sha256('|'.join(key).encode()).hexdigest()[:20]
        unique[key]=item
    return list(unique.values())

def main():
    original=HERE.parent.parent/'声呐目标检测'
    local_roots=[str(original/'code/VSFusionDistill/work_dirs'),
        r'\\wsl.localhost\Ubuntu-22.04\home\ty\mycode\VSFusionDistill\work_dirs',
        r'\\wsl.localhost\Ubuntu-22.04\home\ty\dash_merged\work_dirs']
    local=scan_sessions(local_roots,'本地历史')
    # The old merged dashboard explicitly maps these two mirrors to the 5090.
    devices=json.loads(read_text(Path(local_roots[-1]).parent/'devices.json') or '{}')
    for record in local['records']:
        if record['root']==local_roots[-1] and '5090' in (devices.get('runs') or {}).get(record['name'],''):
            record['host']='5090 历史'
    remote_roots=['/root/pby/code/VSFusionDistill/work_dirs','/root/wzl/work_dirs','/root/wzl/VSFusionDistill/work_dirs']
    functions=[read_text,parsed_scalars,sample_rows,tail,run_timing,config_from_text,scan_sessions]
    code='import ast,json,hashlib,re,time\nfrom pathlib import Path\nfrom datetime import datetime,timezone,timedelta\n'
    code+='\n'.join(inspect.getsource(f) for f in functions)
    code+=f'\nprint(json.dumps(scan_sessions({remote_roots!r},"5090 历史"),ensure_ascii=False))\n'
    encoded=base64.b64encode(code.encode()).decode()
    command='wsl -d Ubuntu-22.04 -u root -e bash -lc "echo '+encoded+' | base64 -d | python3"'
    ssh=['wsl','-d','Ubuntu-22.04','-u','ty','--','ssh','-p','22','-i','/home/ty/.ssh/id_5090',
         '-o','IdentitiesOnly=yes','-o','BatchMode=yes','-o','ConnectTimeout=8',
         'Administrator@workstation.example.invalid',command]
    result=subprocess.run(ssh,capture_output=True,timeout=55)
    if result.returncode:raise RuntimeError(result.stderr.decode(errors='replace')[:300])
    remote=json.loads(result.stdout.decode('utf-8'))
    records=combine_sessions(local['records']+remote['records'])
    payload=dict(imported_at=time.time(),records=records,roots=dict(local=local_roots,remote=remote_roots),
        discovered=dict(local=len(local['records']),remote=len(remote['records'])),
        skipped_without_training_rows=local['skipped_without_training_rows']+remote['skipped_without_training_rows'])
    cache=HERE/'cache';cache.mkdir(exist_ok=True)
    tmp=cache/'legacy-history.tmp';tmp.write_text(json.dumps(clean(payload),ensure_ascii=False),encoding='utf-8');tmp.replace(cache/'legacy-history.json')
    print(json.dumps(dict(imported=len(records),discovered=payload['discovered'],skipped=len(payload['skipped_without_training_rows'])),ensure_ascii=False))

if __name__=='__main__':main()
