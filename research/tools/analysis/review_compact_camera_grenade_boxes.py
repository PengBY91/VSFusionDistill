"""Render existing authorized test predictions beside fixed GT; no model inference."""
import json
import html
from pathlib import Path
from collections import defaultdict
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'DataSet/compact_test518'
OUT = ROOT / 'DataSet/reviews/compact_camera_grenade_box_review'

def iou(a, b):
    x,y,w,h=a; X,Y,W,H=b
    z=max(0,min(x+w,X+W)-max(x,X))*max(0,min(y+h,Y+H)-max(y,Y))
    return z/(w*h+W*H-z)

def box(img, b, color):
    x,y,w,h=b
    cv2.rectangle(img,(round(x),round(y)),(round(x+w),round(y+h)),color,2,cv2.LINE_AA)

def main():
    OUT.mkdir(exist_ok=False)
    coco=json.loads((DATA/'camera-test-coco.json').read_bytes())
    preds=json.loads((ROOT/'runs/compact_test518/camera_actual_raw_epoch200/predictions.json').read_bytes())
    ims={i['id']:i for i in coco['images']}; ps=defaultdict(list); groups=defaultdict(list)
    for p in preds: ps[p['image_id']].append(p)
    for a in coco['annotations']:
        if a['category_id'] != 3: continue
        im=ims[a['image_id']]; assert len(ps[im['id']])==1
        p=ps[im['id']][0]; assert p['category_id']==3
        g=np.array(a['bbox']); b=np.array(p['bbox']); delta=b[:2]+b[2:]/2-g[:2]-g[2:]/2
        groups[im['recording']].append(dict(sample=im['sample'],file=im['file_name'],gt=g.tolist(),prediction=b.tolist(),
            iou=iou(g,b),dx=float(delta[0]),dy=float(delta[1]),width_ratio=float(b[2]/g[2]),height_ratio=float(b[3]/g[3])))
    selected=[]; summaries={}; cards=[]
    for rec, rows in sorted(groups.items()):
        ordered=sorted(rows,key=lambda r:r['iou'])
        for rank,label in [(0,'lowest IoU'),(len(rows)//2,'median IoU'),(len(rows)-1,'highest IoU')]:
            selected.append((ordered[rank],label))
        summaries[rec]={k:dict(median=float(np.median([r[k] for r in rows])),min=float(min(r[k] for r in rows)),max=float(max(r[k] for r in rows)))
                        for k in ['iou','dx','dy','width_ratio','height_ratio']}
        for r in rows:
            img=cv2.imread(str(DATA/r['file'])); assert img is not None
            box(img,r['gt'],(0,255,0));box(img,r['prediction'],(0,0,255))
            panel=cv2.copyMakeBorder(img,44,0,0,0,cv2.BORDER_CONSTANT,value=(25,25,25))
            cv2.putText(panel,f"{r['sample']}   IoU {r['iou']:.3f}",(10,18),cv2.FONT_HERSHEY_SIMPLEX,.46,(255,255,255),1,cv2.LINE_AA)
            cv2.putText(panel,'Green = GT | Red = camera-M prediction',(10,36),cv2.FONT_HERSHEY_SIMPLEX,.44,(255,255,255),1,cv2.LINE_AA)
            name=r['sample']+'.jpg';cv2.imwrite(str(OUT/name),panel)
            cards.append(f'<figure><a href="{name}"><img loading="lazy" src="{name}"></a><figcaption>{html.escape(r["sample"])} · IoU {r["iou"]:.3f}</figcaption></figure>')
    tiles=[]
    for r,label in selected:
        img=cv2.imread(str(DATA/r['file']))
        g=r['gt'];p=r['prediction'];box(img,g,(0,255,0));box(img,p,(0,0,255))
        x0=max(0,int(min(g[0],p[0]))-25);y0=max(0,int(min(g[1],p[1]))-25)
        x1=min(img.shape[1],int(max(g[0]+g[2],p[0]+p[2]))+26);y1=min(img.shape[0],int(max(g[1]+g[3],p[1]+p[3]))+26)
        crop=img[y0:y1,x0:x1];scale=min(600/crop.shape[1],340/crop.shape[0])
        crop=cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_LINEAR)
        tile=np.full((410,640,3),25,np.uint8);h,w=crop.shape[:2];tile[60:60+h,(640-w)//2:(640-w)//2+w]=crop
        cv2.putText(tile,f"{r['sample']} | {label}",(12,20),cv2.FONT_HERSHEY_SIMPLEX,.47,(255,255,255),1,cv2.LINE_AA)
        cv2.putText(tile,f"IoU={r['iou']:.3f}  Green=GT  Red=prediction",(12,43),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA)
        tiles.append(tile)
    # Columns are recordings; rows are lowest, median, highest IoU.
    sheet=np.vstack([np.hstack([tiles[k],tiles[k+3]]) for k in range(3)])
    cv2.imwrite(str(OUT/'overview.jpg'),sheet)
    (OUT/'summary.json').write_text(json.dumps(dict(recordings=summaries,selected=[r for r,_ in selected],frames=groups),indent=2)+'\n')
    (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>相机燃烧弹框复核</title><style>body{background:#191919;color:#eee;font:16px sans-serif;margin:20px}main{display:grid;grid-template-columns:repeat(2,1fr);gap:15px}figure{margin:0}img{max-width:100%}</style><h1>相机燃烧弹 test：342张框复核</h1><p>绿色：现有GT；红色：epoch200 actual raw预测。仅展示现有结果，无新推理或标注修改。点击图片查看原尺寸。</p><img src="overview.jpg"><main>'+''.join(cards)+'</main>',encoding='utf-8')
    print(json.dumps(summaries))

if __name__=='__main__':main()
