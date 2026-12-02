"""Score adaptation, crossed reference conventions, and held-out box calibration."""

from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from statistics import median
import sys

from pycocotools.coco import COCO


ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'experiment/archive/recording-camera-diagnostics'))
from diagnose import RUN, center_and_size, from_center, iou, read, score


def load_coco(p):
    with redirect_stdout(StringIO()):
        return COCO(str(p))


def assessed(gt, node):
    values = score(gt, read(node/'predictions.json'))
    archived = read(node/'metrics.json')
    assert all(abs(archived['pooled'][k]-v)<1e-12 for k,v in values['pooled'].items() if k in archived['pooled'])
    return values


def fit(support, arm):
    data=read(support/f'{arm}-coco.json')
    anns={a['image_id']:a for a in data['annotations']}
    predicted={}
    for p in read(support/arm/'predictions.json'):
        identity=p['image_id']
        if identity not in predicted or predicted[identity]['score']<p['score']:
            predicted[identity]=p
    offsets=defaultdict(list)
    for i, ref in anns.items():
        category=ref['category_id']
        p=predicted.get(i)
        if p is None or p['category_id']!=category or iou(p['bbox'],ref['bbox'])<.5:
            continue
        cp, sp = center_and_size(p['bbox'])
        cg, sg = center_and_size(ref['bbox'])
        offsets[category].append([*(g-v for g,v in zip(cg,cp)),*(g/v for g,v in zip(sg,sp))])
    return {k:dict(n=len(offsets[k]),value=[median(x[i] for x in offsets[k]) for i in range(4)]
                   if len(offsets[k])>=8 else [0,0,1,1]) for k in (1,2,3)}


def calibrated(gt,predictions,coefficients,center,size):
    result=[]
    for p in predictions:
        image=gt.imgs[p['image_id']]
        if p['category_id'] in coefficients:
            c,s=center_and_size(p['bbox'])
            dx,dy,sx,sy=coefficients[p['category_id']]['value']
            new_center=[v+d for v,d in zip(c,(dx,dy))] if center else c
            new_size=[v*f for v,f in zip(s,(sx,sy))] if size else s
            x,y,w,h=from_center(new_center,new_size)
            x1,x2=max(0,x),min(image['width'],x+w)
            y1,y2=max(0,y),min(image['height'],y+h)
            if x2>x1 and y2>y1:
                p=dict(p,bbox=[x1,y1,x2-x1,y2-y1])
        result.append(p)
    return result


def residuals(gt, predictions):
    highest = {}
    for prediction in predictions:
        image_id = prediction['image_id']
        if image_id not in highest or prediction['score'] > highest[image_id]['score']:
            highest[image_id] = prediction

    counts = defaultdict(int)
    matches = defaultdict(list)
    for ref in gt.anns.values():
        image_id = ref['image_id']
        recording = gt.imgs[image_id]['recording']
        counts[recording] += 1
        pred = highest.get(image_id)
        if pred is None or pred['category_id'] != ref['category_id']:
            continue
        ref_box, pred_box = ref['bbox'], pred['bbox']
        overlap = iou(pred_box, ref_box)
        if overlap < .5:
            continue
        x, y, w, h = ref_box
        px, py, pw, ph = pred_box
        matches[recording].append((overlap, px-x, py-y, px+pw-x-w, py+ph-y-h, pw/w, ph/h))

    fields = ('iou', 'left_delta_px', 'top_delta_px', 'right_delta_px', 'bottom_delta_px', 'width_ratio', 'height_ratio')
    return {
        recording: dict(n=counts[recording], matched=len(matches[recording]),
                        medians=dict(zip(fields, [median(col) for col in zip(*matches[recording])])))
        for recording in sorted(counts)
    }


def main(out):
    directory=RUN/'camera-precision-cause-controls'
    val=load_coco(RUN/'data/camera-val-coco.json')
    freeze=read(directory/'freeze/freeze.json')
    result={}
    for panel,p in freeze['panels'].items():
        base=directory/'outputs/runs'/panel
        query=load_coco(directory/'freeze'/panel/'query-coco.json')
        inset=load_coco(directory/'freeze'/panel/'query-inset-coco.json')
        arms={}
        states={arm:read(base/arm/'status.json') for arm in ('parent','other','same','inset','support','bn')}
        assert all(v['status']=='completed' and not v['test_content_read'] for v in states.values())
        assert len({v['parent_sha256'] for v in states.values()})==1
        assert len({states[arm]['index_order_sha256'] for arm in ('other','same','inset')})==1
        assert states['bn']['same_raw_sha256']==states['same']['raw_sha256']
        for arm in ('parent','other','same','inset'):
            nodes=('query-000',) if arm=='parent' else ('query-064','query-192')
            arms[arm]={'val-final':assessed(val,base/arm/'val-final')}
            for name in nodes:
                target=base/arm/name
                preds=read(target/'predictions.json')
                arms[arm][name]=dict(published=assessed(query,target), inset=score(inset,preds),
                                     residuals=residuals(query,preds))
        same,other=(fit(base/'support',k) for k in ('same','other'))
        baseline=read(base/'parent/query-000/predictions.json')
        corrections={}
        for label, coeff, center, size in [('other-full',other,True,True),('same-center',same,True,False),
                                           ('same-size',same,False,True),('same-full',same,True,True)]:
            changed=calibrated(query,baseline,coeff,center,size)
            corrections[label]=score(query,changed)
        swap={k:assessed(query,base/'bn'/k) for k in ('parent-params-same-bn','same-params-parent-bn')}
        result[panel]=dict(arms=arms,states=states,bn_swap=swap,
                           calibration=dict(fit_same=same,fit_other=other,result=corrections),membership=p['recordings'])
    with out.open('x',encoding='utf8') as stream:
        json.dump(result,stream,indent=2)
        stream.write('\n')


if __name__=='__main__':
    main(Path(sys.argv[1]))
