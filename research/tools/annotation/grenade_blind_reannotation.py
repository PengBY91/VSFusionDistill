"""Prepare a hidden-reference manual pilot, or compare an exported human round."""
import argparse
import hashlib
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'DataSet/reviews/grenade_blind_reannotation_pilot'
def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,obj):
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def overlap(a,b):
    z=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return z/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-z)

HTML = r'''<!doctype html><html lang="zh"><meta charset="utf-8"><title>燃烧弹独立画框 · 24张</title>
<style>body{font:17px system-ui;background:#f4f5f7;color:#18212c;margin:24px auto;max-width:1040px}button,input,textarea{font:inherit;padding:8px;margin:4px}button{cursor:pointer}canvas{display:block;width:100%;height:auto;background:#111;touch-action:none;cursor:crosshair}textarea{width:90%}.card{background:white;padding:16px;border-radius:12px;margin-bottom:12px}#message{color:#a13b00}#progress{font-weight:bold}</style>
<h1>燃烧弹独立画框</h1><div class="card">只显示原图，不显示原标注或预测。<br>
规则：紧贴<strong>可见弹体和可辨认的目标附件</strong>，画水平矩形；不包含支架、标记板、影子，不主动留背景，不推测遮挡部分。拿不准就勾“不确定”并写原因。</div>
<div class="card"><label>标注者／轮次编号 <input id="session" value="user-round1"></label><button id="start">打开这一轮</button><span id="message"></span><br>同一编号可恢复进度。另一人或第二轮请换编号，不查看第一轮框。请勿把姓名等个人信息写入编号。</div>
<div class="card"><div id="progress"></div><p>在图中从左上角拖到右下角；重新拖动可覆盖本轮的框。图片加载完成后再画。</p><canvas id="canvas" width="640" height="360"></canvas>
<label><input type="checkbox" id="uncertain">边界或附件不确定</label><br><textarea id="note" rows="2" placeholder="可选备注；不确定时请写原因"></textarea><br>
<button id="prev">上一张</button><button id="clear">清除本张框</button><button id="next">下一张</button><button id="export">导出本轮结果</button></div>
<script>
const TASK=__TASK__;
const $=id=>document.getElementById(id),canvas=$('canvas'),ctx=canvas.getContext('2d');
let idx=0,records={},active='',img=null,anchor=null,draft=null,ready=false,serial=0;
function row(){return records[TASK.items[idx].id]||{bbox_xyxy:null,uncertain:false,note:''}}
function save(){if(!active)return;try{localStorage.setItem(TASK.task_id+':'+active,JSON.stringify(records))}catch(e){$('message').textContent='浏览器无法保存，请及时导出结果。'}}
function persist(){if(!active||!ready)return;let r=row();r.uncertain=$('uncertain').checked;r.note=$('note').value;records[TASK.items[idx].id]=r;save()}
function draw(){ctx.clearRect(0,0,640,360);if(img)ctx.drawImage(img,0,0);let b=draft||row().bbox_xyxy;if(b){ctx.strokeStyle='#00ff75';ctx.lineWidth=1;ctx.strokeRect(b[0],b[1],b[2]-b[0],b[3]-b[1])}}
function show(){ready=false;anchor=null;draft=null;img=null;draw();let r=row();$('uncertain').checked=r.uncertain;$('note').value=r.note;let done=Object.values(records).filter(v=>v.bbox_xyxy||(v.uncertain&&v.note.trim())).length;$('progress').textContent=`图片 ${idx+1} / ${TASK.items.length}　已记录 ${done} 张　编号 ${TASK.items[idx].id}`;let seq=++serial;let next=new Image();next.onload=()=>{if(seq!==serial)return;if(next.naturalWidth!==640||next.naturalHeight!==360){$('message').textContent='图片尺寸异常，停止标注';return}img=next;ready=true;draw()};next.onerror=()=>{$('message').textContent='图片加载失败，请保留整个目录结构';};next.src=TASK.items[idx].image}
function point(e){let r=canvas.getBoundingClientRect();return [Math.max(0,Math.min(640,(e.clientX-r.left)*640/r.width)),Math.max(0,Math.min(360,(e.clientY-r.top)*360/r.height))]}
canvas.onpointerdown=e=>{if(!active||!ready)return;e.preventDefault();anchor=point(e);draft=null;canvas.setPointerCapture(e.pointerId)};
canvas.onpointermove=e=>{if(!anchor)return;let p=point(e);draft=[Math.min(anchor[0],p[0]),Math.min(anchor[1],p[1]),Math.max(anchor[0],p[0]),Math.max(anchor[1],p[1])];draw()};
canvas.onpointerup=e=>{if(!anchor)return;let p=point(e),b=[Math.min(anchor[0],p[0]),Math.min(anchor[1],p[1]),Math.max(anchor[0],p[0]),Math.max(anchor[1],p[1])];anchor=null;draft=null;if(b[2]-b[0]>=2&&b[3]-b[1]>=2){let r=row();r.bbox_xyxy=b;r.updated_at=new Date().toISOString();records[TASK.items[idx].id]=r;persist()}draw()};
canvas.onpointercancel=()=>{anchor=null;draft=null;draw()};
$('start').onclick=()=>{persist();let next=$('session').value.trim();if(!next){alert('请填写轮次编号');return}active=next;records={};try{records=JSON.parse(localStorage.getItem(TASK.task_id+':'+active)||'{}')}catch(e){}idx=0;$('message').textContent='当前轮次：'+active;show()};
$('prev').onclick=()=>{if(!active)return;persist();idx=Math.max(0,idx-1);show()};
$('next').onclick=()=>{if(!active)return;persist();idx=Math.min(TASK.items.length-1,idx+1);show()};
$('clear').onclick=()=>{if(!active||!ready)return;persist();let r=row();r.bbox_xyxy=null;records[TASK.items[idx].id]=r;save();draw()};
$('note').oninput=persist;$('uncertain').onchange=persist;
$('export').onclick=()=>{if(!active)return;persist();let rows=TASK.items.map(x=>({id:x.id,...(records[x.id]||{bbox_xyxy:null,uncertain:false,note:''})}));let remaining=rows.filter(r=>!r.bbox_xyxy&&!(r.uncertain&&r.note.trim())).length;if(remaining&&!confirm(`还有${remaining}张未完成，仍要导出当前进度吗？`))return;let data={task_id:TASK.task_id,session:active,exported_at:new Date().toISOString(),annotations:rows};let url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));let a=document.createElement('a');a.href=url;a.download=TASK.task_id+'-'+active.replace(/[^a-zA-Z0-9_-]/g,'_')+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),2000)};
</script></html>'''

def prepare():
    if OUT.exists():
        raise SystemExit('Output already exists; refusing to overwrite human work.')
    source=ROOT/'DataSet/reviews/grenade_label_context_review/summary.json'
    old=read(source);groups=defaultdict(list)
    for x in old['selected']:
        groups[x['sample'].rsplit('_',1)[0]].append(x)
    selected=[]
    for rec,rows in sorted(groups.items()):
        assert len(rows)==3
        selected.extend([rows[0],rows[2]])
    assert len(selected)==24 and all(x['role'] in ['train','val'] for x in selected)
    random.Random(20261116).shuffle(selected)
    (OUT/'images').mkdir(parents=True)
    task={'task_id':'grenade_blind_reannotation_pilot_v1','items':[]};refs=[]
    for n,x in enumerate(selected,1):
        name=f'{n:03d}';src=ROOT/'DataSet/camera_compact_trainval'/x['source'];dst=OUT/'images'/f'{name}.jpg'
        from PIL import Image
        with Image.open(src) as im:
            assert im.size==(640,360)
            im.verify()
        shutil.copyfile(src,dst);assert sha(src)==sha(dst)
        task['items'].append({'id':name,'image':f'images/{name}.jpg'})
        a,b,w,h=x['gt'];refs.append({'id':name,**x,'reference_xyxy':[a,b,a+w,b+h],'sha256':sha(src)})
    write(OUT/'task.json',task)
    write(OUT/'reference-do-not-open-before-labeling.json',{'task_id':task['task_id'],'source_summary_sha256':sha(source),'references':refs})
    (OUT/'index.html').write_text(HTML.replace('__TASK__',json.dumps(task)),encoding='utf-8')
    (OUT/'ui-check.js').write_text(HTML.split('<script>')[1].split('</script>')[0].replace('__TASK__',json.dumps(task)),encoding='utf-8')
    print(json.dumps({'entry':str((OUT/'index.html').resolve()),'n':24,'train':sum(x['role']=='train' for x in refs),'val':sum(x['role']=='val' for x in refs),'recordings':len(groups)},ensure_ascii=False))

def compare(path):
    data=read(path);ref=read(OUT/'reference-do-not-open-before-labeling.json')
    assert data['task_id']==ref['task_id']
    refs={x['id']:x for x in ref['references']};seen=set();rows=[]
    for a in data['annotations']:
        ident=a['id'];assert ident in refs and ident not in seen;seen.add(ident);x=refs[ident]
        assert sha(OUT/'images'/f'{ident}.jpg')==x['sha256']
        b=a.get('bbox_xyxy');row={'id':ident,'sample':x['sample'],'role':x['role'],'uncertain':a.get('uncertain',False),'note':a.get('note','')}
        if b is not None:
            assert len(b)==4 and all(isinstance(v,(float,int)) for v in b)
            assert 0<=b[0]<b[2]<=640 and 0<=b[1]<b[3]<=360
            row.update(iou=overlap(b,x['reference_xyxy']),edge_delta_new_minus_original=[v-u for v,u in zip(b,x['reference_xyxy'])],new_xyxy=b,original_xyxy=x['reference_xyxy'])
        rows.append(row)
    assert seen==set(refs),'All 24 identities must be present, even if unresolved.'
    stats={}
    for rec in sorted({x['sample'].rsplit('_',1)[0] for x in rows}):
        rs=[x for x in rows if x['sample'].rsplit('_',1)[0]==rec and 'iou' in x and not x['uncertain']]
        stats[rec]={'usable_n':len(rs),'median_iou':median([x['iou'] for x in rs]) if rs else None}
    result={'session':data['session'],'human_file_sha256':sha(path),'interpretation':'Descriptive agreement only; not annotation accuracy, AP, noise bounds, or model error attribution. Uncertain rows excluded from recording medians. Original-vs-new guideline differences may exist.','rows':rows,'per_recording':stats}
    dest=path.with_name(path.stem+'-agreement.json');assert not dest.exists(),'Refusing to overwrite comparison.'
    write(dest,result);print(str(dest))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','compare']);parser.add_argument('--human-json',type=Path);args=parser.parse_args()
    if args.mode=='prepare':prepare()
    else:
        assert args.human_json is not None
        compare(args.human_json)
