"""Measure same-grid teacher confidence support for the frozen train pairs."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from mmengine.config import Config
from mmengine.registry import MODELS
from mmengine.runner import Runner

BASE = Path('/root/wzl/recording-repartition-5890/runs/recording-repartition-5890/data')
CAM = Path('/root/wzl/recording-paper-scale/runs/recording-paper-scale/uniform/continue')
REPO = '/root/wzl/compact_camera_m_teacher/source'
sys.path.insert(0, REPO)
import aodet.datasets, aodet.models, aodet.engine
import scene_baseline_runtime


def read(path):
    return json.loads(path.read_bytes())


def rect(raw):
    factor=min(640/raw['width'],640/raw['height'])
    w,h=int(raw['width']*factor+.5),int(raw['height']*factor+.5)
    x,y,bw,bh=raw['boxes_sonar'][0]
    fx,fy=w/raw['width'],h/raw['height']
    return w,h,(x*fx,y*fy,bw*fx,bh*fy)


def in_box(x,y,b):
    a,c,w,h=b
    return (a<=x)&(x<a+w)&(c<=y)&(y<c+h)


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    polar=Path('polar-data')
    fan={r['sample_id']:r for r in read(polar/'sonar-train-dataset.json')}
    raw={r['sample_id']:r for r in read(BASE/'sonar-train-dataset.json') if r['sample_id'] in fan}
    assert len(fan)==len(raw)==1800
    maps={k:np.load(polar/'maps'/f'{k}.npz')['lookup'] for k in {r['polar_profile'] for r in fan.values()}}
    cfg=Config.fromfile(str(CAM/'resolved_config.py'),import_custom_modules=False)
    ckpt=CAM/'raw_epoch_50.pth'
    status=read(CAM/'status.json')
    assert status['status']=='completed' and hashlib.sha256(ckpt.read_bytes()).hexdigest()==status['raw_sha256']
    model=MODELS.build(cfg.model)
    model.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True)['state_dict'],strict=True)
    model.cuda().eval()
    loader=Runner.build_dataloader(cfg.train_dataloader.to_dict(),seed=0)
    counts=Counter()
    classes={k:Counter() for k in range(3)}
    seen=set()
    for batch in loader:
        packed=model.data_preprocessor(batch,training=False)
        data=packed['data_samples']['camera']
        out=model.camera_head(model.extract_camera_feat(packed['inputs']['camera']))
        assert len(data)==out[0][0].shape[0]
        indices=[(o.sigmoid().squeeze(1)*c.sigmoid().amax(1)>.5).nonzero().cpu().numpy()
                 for c,o in zip(out[0],out[2])]
        for j,sample in enumerate(data):
            key=sample.sample_id
            assert key not in seen and key in fan
            seen.add(key)
            row,source=fan[key],raw[key]
            rx,ry,rb=rect(source)
            px,py=row['width'],row['height']
            group=classes[row['labels_sonar'][0]]
            group['frames']+=1
            for stride,hits in zip((8,16,32),indices):
                subset=hits[hits[:,0]==j]
                y,x=(subset[:,1]+.5)*stride,(subset[:,2]+.5)*stride
                cam=(x<sample.img_shape[1])&(y<sample.img_shape[0])
                rm=cam&(x<rx)&(y<ry)
                pm=cam&(x<px)&(y<py)
                fan_active=maps[row['polar_profile']][y[pm].astype(int),x[pm].astype(int)]>0
                group.update(dict(camera_confident=int(cam.sum()), raw_valid=int(rm.sum()),
                                  raw_gt=int((rm & in_box(x,y,rb)).sum()),polar_canvas_valid=int(pm.sum()),
                                  polar_acoustic_valid=int(fan_active.sum()),
                                  polar_gt=int((fan_active & in_box(x[pm],y[pm],row['boxes_sonar'][0])).sum())))
    assert len(seen)==1800 and all(r['frames']==600 for r in classes.values())
    for value in classes.values():
        counts.update(value)
    Path('grid-probe.json').write_text(json.dumps(dict(overall=counts,per_class=classes,
               teacher_sha256=status['raw_sha256'],test_content_read=False),indent=2)+'\n')


if __name__=='__main__':
    main()
