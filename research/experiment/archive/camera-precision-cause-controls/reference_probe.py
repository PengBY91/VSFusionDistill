"""Recompute AP against known small reference box perturbations on Val only."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from pycocotools.coco import COCO


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'experiment/archive/recording-camera-diagnostics'))
from diagnose import read, score, RUN


def main(out):
    source = read(RUN/'data/camera-val-coco.json')
    assert len(source['images']) == 1045 == len(source['annotations'])
    images={i['id']:i for i in source['images']}
    oracle=[dict(image_id=a['image_id'],category_id=a['category_id'],bbox=a['bbox'][:],score=.99)
            for a in source['annotations']]
    predictors={
        'teacher50':read(RUN/'evaluation/val-teacher/predictions.json'),
        'affine968':read(RUN/'camera-localization-followup/affine/monitor_val_actual_raw_epoch002/predictions.json'),
        'exact-original-box':oracle,
    }
    result={}
    for method in ('original','inset','right'):
        for pixels in ([0] if method=='original' else [1,2,4]):
            annotations=[]
            fallback=0
            for a in source['annotations']:
                x,y,w,h=a['bbox']
                if method=='inset':
                    x,y,w,h=x+pixels,y+pixels,w-2*pixels,h-2*pixels
                if method=='right':
                    x+=pixels
                im=images[a['image_id']]
                if not (0<=x<x+w<=im['width'] and 0<=y<y+h<=im['height']):
                    x,y,w,h=a['bbox']
                    fallback+=1
                annotations.append(dict(a,bbox=[x,y,w,h],area=w*h))
            with redirect_stdout(StringIO()):
                gt=COCO()
                gt.dataset=dict(source,annotations=annotations)
                gt.createIndex()
            result[f'{method}-{pixels}']=dict(fallback=fallback,models={k:score(gt,v) for k,v in predictors.items()})
    with out.open('x',encoding='utf8') as stream:
        json.dump(result,stream,indent=2)
        stream.write('\n')


if __name__=='__main__':
    main(Path(sys.argv[1]))
