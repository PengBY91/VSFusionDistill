"""Recover the previous dashboard's saved result tables, without running evaluations."""
import base64
import hashlib
import inspect
import json
from pathlib import Path
import re
import subprocess
import time

HERE = Path(__file__).resolve().parent


def metric_rows(payload):
    """Keep branch/GT/level and recall names; never guess AR1 from generic AR."""
    rows = []
    def visit(value, branch=''):
        if isinstance(value, list):
            for item in value: visit(item, branch)
        elif isinstance(value, dict):
            aliases = {'AP': ('AP', 'ap', 'bbox_mAP'), 'AP50': ('AP50', 'ap50', 'bbox_mAP_50'),
                       'AP75': ('AP75', 'ap75', 'bbox_mAP_75'),
                       'AR@1': ('AR@1', 'AR1', 'bbox_mAR_1'),
                       'AR@100': ('AR@100', 'AR100', 'bbox_mAR_100'), 'AR (口径未记)': ('AR', 'ar')}
            metrics = {}
            for label, keys in aliases.items():
                for key in keys:
                    val = value.get(key)
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        metrics[label] = val if val >= 0 else None
                        break
            if any(k in metrics for k in ('AP', 'AP50', 'AP75')):
                rows.append(dict(branch=value.get('branch', branch or '未记录'),
                    gt=value.get('gt', '未记录'), level=value.get('level', '未记录'), metrics=metrics))
            else:
                for key, item in value.items():
                    if isinstance(item, (dict, list)): visit(item, key if key not in ('summary', 'branches') else branch)
    visit(payload)
    return rows


def scan_results(roots, host):
    artifacts = []
    for root_name in roots:
        root = Path(root_name)
        if not root.is_dir(): continue
        for path in sorted(root.rglob('ap_summary*.json')):
            relative = path.relative_to(root)
            if any(re.search(r'(^|[_\W])test([_\W]|$)', p, re.I) for p in relative.parts): continue
            try: content = path.read_bytes()
            except OSError: continue  # old broken symlinks can be present in merged work_dirs
            if len(content) > 2_000_000: continue
            try: payload = json.loads(content)
            except (ValueError, UnicodeError): continue
            rows = metric_rows(payload)
            if not rows: continue
            # These names are source directory labels, not a newly certified protocol.
            label = relative.as_posix()
            split = ('val_id' if re.search(r'val_?id|valid', label, re.I) else
                     'train' if re.search(r'(^|[_/])train([_/]|$)', label, re.I) else
                     'val' if re.search(r'(^|[_/])val([_/\.]|$)', label, re.I) else '未记录')
            run_path = str(root/relative.parts[0]) if root.name == 'work_dirs' and len(relative.parts)>1 and not relative.parts[0].startswith('eval') else None
            artifacts.append(dict(host=host, root=str(root), path=str(path), label=label,
                run_path=run_path, split=split, split_evidence='目录名，仅作检索标签',
                weight='EMA（目录名标记，未重验）' if re.search(r'(^|[_/])ema([_/]|$)', label, re.I) else 'raw/EMA 未核实',
                sha256=hashlib.sha256(content).hexdigest(), rows=rows, original=payload))
    return artifacts


def main():
    original = HERE.parent.parent/'声呐目标检测'
    local_roots = [str(original/'results'), str(original/'code/VSFusionDistill/work_dirs'),
        r'\\wsl.localhost\Ubuntu-22.04\home\ty\mycode\VSFusionDistill\work_dirs',
        r'\\wsl.localhost\Ubuntu-22.04\home\ty\dash_merged\work_dirs']
    local = scan_results(local_roots, '本地历史')
    remote_roots = ['/root/pby/code/VSFusionDistill/work_dirs', '/root/wzl/work_dirs', '/root/wzl/VSFusionDistill/work_dirs']
    code = 'import json,hashlib,re\nfrom pathlib import Path\n'
    code += '\n'.join(inspect.getsource(f) for f in (metric_rows, scan_results))
    code += f'\nprint(json.dumps(scan_results({remote_roots!r},"5090 历史"),ensure_ascii=False))'
    encoded = base64.b64encode(code.encode()).decode()
    command = 'wsl -d Ubuntu-22.04 -u root -e bash -lc "echo '+encoded+' | base64 -d | python3"'
    result = subprocess.run(['wsl','-d','Ubuntu-22.04','-u','ty','--','ssh','-p','22','-i','/home/ty/.ssh/id_5090',
        '-o','IdentitiesOnly=yes','-o','BatchMode=yes','-o','ConnectTimeout=8',
        'Administrator@workstation.example.invalid',command], capture_output=True, timeout=55)
    if result.returncode: raise RuntimeError(result.stderr.decode(errors='replace')[:300])
    remote = json.loads(result.stdout.decode('utf-8'))
    # Mirrors retain paths; different runs with identical metrics remain distinct.
    unique = {}
    for record in local+remote:
        key = (record['host'], record['label'], record['sha256'])
        if key in unique:
            unique[key]['mirrors'].append(record['path'])
        else:
            record['mirrors'] = []
            record['id'] = hashlib.sha256('|'.join(key).encode()).hexdigest()[:20]
            unique[key] = record
    curated = {}
    for name in ('arms', 'teachers'):
        path = HERE/'legacy_snapshot/data'/f'{name}.json'
        content = path.read_bytes()
        curated[name] = dict(source=str(original/'tools/dashboard/data'/path.name),
            sha256=hashlib.sha256(content).hexdigest(), original=json.loads(content))
    payload = dict(imported_at=time.time(), curated=curated, artifacts=list(unique.values()))
    target = HERE/'cache/legacy-results.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8'); temporary.replace(target)
    inventory = {**payload, 'artifacts': [{k:v for k,v in a.items() if k != 'original'} for a in payload['artifacts']]}
    (HERE/'legacy-results-inventory.json').write_text(json.dumps(inventory,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(artifacts=len(unique), local=len(local), remote=len(remote),
        metric_rows=sum(len(a['rows']) for a in unique.values()), curated_arms=len(curated['arms']['original']['arms']),
        teacher_rows=sum(len(r['cells']) for r in curated['teachers']['original']['rows'])),ensure_ascii=False))


if __name__ == '__main__': main()
