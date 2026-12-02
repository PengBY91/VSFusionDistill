"""Fixed descriptive review; no inference, fitting, annotation edits or COCOeval."""
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'DataSet/camera_compact_trainval'
OUT = ROOT / 'DataSet/reviews/grenade_label_context_review'
OUT.mkdir(exist_ok=True)
def read(p):
    return json.loads(p.read_text(encoding='utf-8'))
def iou(a,b):
    x=max(0,min(a[0]+a[2],b[0]+b[2])-max(a[0],b[0]))
    y=max(0,min(a[1]+a[3],b[1]+b[3])-max(a[1],b[1]))
    z=x*y
    return z/(a[2]*a[3]+b[2]*b[3]-z)
members=read(DATA/'trainval-members.json')
meta={x['recording']:x for x in read(ROOT/'DataSet/paired_scene_coverage_compact/recordings.json')}
preds=defaultdict(list)
for p in read(ROOT/'runs/compact_test518/teacher-artifacts/val-predictions.json'):
    preds[p['image_id']].append(p)
summary={'selection':'Three temporal ranks (1/6, 1/2, 5/6) per train/val recording; no test images selected. Green GT; red epoch200 highest-score val prediction.', 'recordings':{}, 'selected':[]}
tiles=[]
for role in ['train','val']:
    coco=read(DATA/f'camera-{role}-coco.json')
    ims={im['id']:im for im in coco['images']}
    origin={x['sample']:x['camera_annotation_origin'] for x in members[role]}
    groups=defaultdict(list)
    for a in coco['annotations']:
        if a['category_id']==3:
            groups[ims[a['image_id']]['recording']].append((ims[a['image_id']],a))
    for rec,rows in sorted(groups.items()):
        rows.sort(key=lambda pair:pair[0]['sample'])
        entry={'role':role,'n':len(rows),'origin':sorted({origin[i['sample']] for i,a in rows}),
               'condition':{k:meta[rec].get(k) for k in ['z','tilt','roll','trajectory']}}
        if role=='val':
            vals=[iou(a['bbox'],max(preds[i['id']],key=lambda p:p['score'])['bbox']) for i,a in rows]
            entry.update(median_iou=float(np.median(vals)),min_iou=min(vals),count_ge95=sum(v>=.95 for v in vals))
        summary['recordings'][rec]=entry
        for frac in [1/6,1/2,5/6]:
            im,a=rows[min(len(rows)-1,int(len(rows)*frac))]
            img=Image.open(DATA/im['file_name']).convert('RGB')
            # Keep an unannotated crop alongside the overlay to inspect visible boundaries.
            g=a['bbox']; p=max(preds[im['id']],key=lambda p:p['score']) if role=='val' else None
            x,y,w,h=g
            crop=(max(0,int(x)-25),max(0,int(y)-25),min(img.width,int(x+w)+26),min(img.height,int(y+h)+26))
            clean=img.crop(crop)
            draw=ImageDraw.Draw(img)
            draw.rectangle((x,y,x+w,y+h),outline=(0,255,0),width=2)
            if p:
                px,py,pw,ph=p['bbox'];draw.rectangle((px,py,px+pw,py+ph),outline=(255,0,0),width=2)
            overlay=img.crop(crop)
            tile=Image.new('RGB',(660,330),(25,25,25));d=ImageDraw.Draw(tile)
            d.text((8,5),f"{role} {im['sample']}",fill='white')
            d.text((8,23),f"z={meta[rec].get('z')} tilt={meta[rec].get('tilt')} roll={meta[rec].get('roll')} {entry['origin'][0]}",fill='white')
            d.text((8,41),'Left: clean image | Right: green GT'+(f" / red prediction IoU={iou(g,p['bbox']):.3f}" if p else ''),fill='white')
            for k,part in enumerate([clean,overlay]):
                part.thumbnail((320,260));tile.paste(part,(k*330+(330-part.width)//2,65+(260-part.height)//2))
            tiles.append(tile)
            summary['selected'].append({'role':role,'sample':im['sample'],'gt':g,'source':im['file_name']})
for start in range(0,len(tiles),12):
    page=Image.new('RGB',(1980,1320),(25,25,25))
    for j,t in enumerate(tiles[start:start+12]):page.paste(t,((j%3)*660,(j//3)*330))
    page.save(OUT/f'page-{start//12+1}.jpg',quality=93)
(OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary['recordings'],ensure_ascii=False,indent=2))
