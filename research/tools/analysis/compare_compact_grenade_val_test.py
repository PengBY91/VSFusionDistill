"""Compare fixed camera val/test predictions, without inference or annotation changes."""
import json
from pathlib import Path
from collections import defaultdict, Counter
import cv2
import numpy as np
from review_compact_camera_grenade_boxes import iou, box

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'DataSet/reviews/compact_camera_grenade_box_review'
allrows={}; summaries={}; tiles={}; selected={}
for split,data,predpath in [
    ('val',ROOT/'DataSet/camera_compact_trainval',ROOT/'runs/compact_test518/teacher-artifacts/val-predictions.json'),
    ('test',ROOT/'DataSet/compact_test518',ROOT/'runs/compact_test518/camera_actual_raw_epoch200/predictions.json')]:
    coco=json.loads((data/f'camera-{split}-coco.json').read_bytes())
    preds=json.loads(predpath.read_bytes());by=defaultdict(list)
    for p in preds:by[p['image_id']].append(p)
    ims={i['id']:i for i in coco['images']};rows=[]
    for a in coco['annotations']:
        if a['category_id']!=3:continue
        im=ims[a['image_id']];assert by[im['id']]
        p=max(by[im['id']],key=lambda v:v['score'])
        rows.append(dict(sample=im['sample'],file=im['file_name'],gt=a['bbox'],prediction=p['bbox'],
                         category=p['category_id'],score=p['score'],iou=iou(a['bbox'],p['bbox'])))
    rows.sort(key=lambda r:r['iou']);allrows[split]=rows
    summaries[split]=dict(count=len(rows),predicted_categories=dict(Counter(r['category'] for r in rows)),
                         iou_threshold_counts={str(t):sum(r['iou']>=t for r in rows) for t in [.5,.75,.9,.95]},
                         median_iou=float(np.median([r['iou'] for r in rows])))
    # Typical, high, and highest overlap; deliberately show successful val samples as requested.
    ranks=[len(rows)//2,round((len(rows)-1)*.9),len(rows)-1] if split=='val' else [0,len(rows)//2,len(rows)-1]
    labels=['median IoU','90th percentile IoU','highest IoU'] if split=='val' else ['lowest IoU','median IoU','highest IoU']
    selected[split]=[rows[k] for k in ranks];tiles[split]=[]
    for k,label in zip(ranks,labels):
        r=rows[k];img=cv2.imread(str(data/r['file']));assert img is not None
        g=r['gt'];p=r['prediction'];box(img,g,(0,255,0));box(img,p,(0,0,255))
        x0=max(0,int(min(g[0],p[0]))-25);y0=max(0,int(min(g[1],p[1]))-25)
        x1=min(img.shape[1],int(max(g[0]+g[2],p[0]+p[2]))+26);y1=min(img.shape[0],int(max(g[1]+g[3],p[1]+p[3]))+26)
        crop=img[y0:y1,x0:x1];scale=min(610/crop.shape[1],335/crop.shape[0])
        crop=cv2.resize(crop,None,fx=scale,fy=scale)
        tile=np.full((435,660,3),25,np.uint8);h,w=crop.shape[:2];tile[85:85+h,(660-w)//2:(660-w)//2+w]=crop
        for y,text in [(21,f"{split.upper()} | {r['sample']} | {label}"),
                       (44,f"GT: grenade | Prediction: { {1:'bomb',2:'mortar',3:'grenade'}[r['category']] } | score={r['score']:.4f}"),
                       (67,f"IoU={r['iou']:.3f} | Green=GT | Red=prediction")]:
            cv2.putText(tile,text,(12,y),cv2.FONT_HERSHEY_SIMPLEX,.46,(255,255,255),1,cv2.LINE_AA)
        tiles[split].append(tile)
sheet=np.vstack([np.hstack([tiles['val'][k],tiles['test'][k]]) for k in range(3)])
assert not (OUT/'val-test-comparison.jpg').exists()
cv2.imwrite(str(OUT/'val-test-comparison.jpg'),sheet)
(OUT/'val-test-comparison.json').write_text(json.dumps(dict(summary=summaries,selected=selected),indent=2)+'\n')
print(json.dumps(summaries))
