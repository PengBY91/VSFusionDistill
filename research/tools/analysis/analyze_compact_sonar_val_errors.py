"""Analyze saved sonar-S val predictions only; no inference or test access."""
from pathlib import Path
from collections import defaultdict, Counter
import json
import numpy as np
import cv2

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'DataSet/sonar_compact_trainval'
RUN=ROOT/'runs/compact_sonar_s_student/train/val_actual_raw_epoch200'
OUT=ROOT/'DataSet/reviews/compact_sonar_val_error_review'
NAMES={1:'bomb',2:'mortar',3:'grenade'}

def iou(a,b):
    x,y,w,h=a;X,Y,W,H=b
    z=max(0,min(x+w,X+W)-max(x,X))*max(0,min(y+h,Y+H)-max(y,Y))
    return z/(w*h+W*H-z) if z else 0.

def main():
    OUT.mkdir(exist_ok=False)
    coco=json.loads((DATA/'sonar-val-coco.json').read_bytes())
    metrics=json.loads((RUN/'metrics.json').read_bytes())
    ims={i['id']:i for i in coco['images']};ps=defaultdict(list)
    for p in json.loads((RUN/'predictions.json').read_bytes()):
        assert p['image_id'] in ims and p['category_id'] in NAMES
        assert np.isfinite(p['bbox']+[p['score']]).all()
        ps[p['image_id']].append(p)
    rows=[]
    for a in coco['annotations']:
        im=ims[a['image_id']];preds=ps[im['id']];conf=[p for p in preds if p['score']>=.25]
        def best(boxes):return max((iou(p['bbox'],a['bbox']) for p in boxes),default=0.)
        correct=[p for p in conf if p['category_id']==a['category_id']]
        wrong=[p for p in conf if p['category_id']!=a['category_id']]
        status='matched' if best(correct)>=.5 else 'class_confusion' if best(wrong)>=.5 else 'localization' if best(conf)>=.1 else 'no_overlap' if conf else 'no_prediction'
        top=max(preds,key=lambda p:p['score']) if preds else None
        rows.append(dict(sample=im['sample'],recording=im['recording'],category=a['category_id'],gt=a['bbox'],file=im['file_name'],
            status=status,predictions=preds,top=top,top_iou=iou(top['bbox'],a['bbox']) if top else 0.,
            any_iou=best(preds),correct_iou=best([p for p in preds if p['category_id']==a['category_id']]),
            conf_any_iou=best(conf),conf_correct_iou=best(correct)))
    assert len(rows)==535
    def summarize(items):
        return dict(images=len(items),status_at_score025=dict(Counter(r['status'] for r in items)),
            top_categories=dict(Counter(r['top']['category_id'] if r['top'] else 'none' for r in items)),
            top_score_median=float(np.median([r['top']['score'] for r in items if r['top']])),
            coverage={k:{str(t):sum(r[k]>=t for r in items) for t in [.5,.75]} for k in ['any_iou','correct_iou','conf_any_iou','conf_correct_iou']},
            top_iou_median=float(np.median([r['top_iou'] for r in items])))
    summary=dict(per_class={NAMES[c]:summarize([r for r in rows if r['category']==c]) for c in NAMES},
        per_recording={rec:summarize([r for r in rows if r['recording']==rec]) for rec in sorted({r['recording'] for r in rows})},
        metrics=metrics,rows=rows)
    selected=[]
    for c in [2,3]:
        subset=[r for r in rows if r['category']==c]
        chosen=[]
        for status in ['class_confusion','localization','no_overlap','no_prediction','matched']:
            candidates=[r for r in subset if r['status']==status]
            if candidates:chosen.append(sorted(candidates,key=lambda r:r['top_iou'])[len(candidates)//2])
        for rec in sorted({r['recording'] for r in subset}):
            candidates=sorted([r for r in subset if r['recording']==rec],key=lambda r:r['top_iou'])
            for r in [candidates[0],candidates[-1]]:
                if r not in chosen:chosen.append(r)
        selected.extend(chosen[:6])
    tiles=[]
    for r in selected:
        image=cv2.imread(str(DATA/r['file']));assert image is not None
        boxes=[r['gt']]+([r['top']['bbox']] if r['top'] else [])
        x0=max(0,int(min(b[0] for b in boxes))-12);y0=max(0,int(min(b[1] for b in boxes))-30)
        x1=min(image.shape[1],int(max(b[0]+b[2] for b in boxes))+13);y1=min(image.shape[0],int(max(b[1]+b[3] for b in boxes))+31)
        for b,color in [(r['gt'],(0,255,0))]+([(r['top']['bbox'],(0,0,255))] if r['top'] else []):
            x,y,w,h=b;cv2.rectangle(image,(round(x),round(y)),(round(x+w),round(y+h)),color,1)
        crop=image[y0:y1,x0:x1];scale=min(330/crop.shape[1],360/crop.shape[0]);crop=cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_NEAREST)
        tile=np.full((460,400,3),25,np.uint8);h,w=crop.shape[:2];tile[95:95+h,(400-w)//2:(400-w)//2+w]=crop
        pred=NAMES[r['top']['category_id']] if r['top'] else 'none'
        texts=[r['sample'],f"GT:{NAMES[r['category']]} Pred:{pred} IoU:{r['top_iou']:.2f}",r['status']+' (score >= .25)', 'Green=GT  Red=top saved prediction']
        for n,t in enumerate(texts):cv2.putText(tile,t,(8,18+n*22),cv2.FONT_HERSHEY_SIMPLEX,.40,(255,255,255),1,cv2.LINE_AA)
        tiles.append(tile)
    while len(tiles)%3:tiles.append(np.full_like(tiles[0],25))
    cv2.imwrite(str(OUT/'overview.jpg'),np.vstack([np.hstack(tiles[k:k+3]) for k in range(0,len(tiles),3)]))
    summary['selected_samples']=[r['sample'] for r in selected]
    (OUT/'analysis.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k in ['per_class','per_recording']}))

if __name__=='__main__':main()
