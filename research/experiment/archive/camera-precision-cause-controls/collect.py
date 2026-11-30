"""Mirror verified settings, predictions and metrics; retain raw arms on 5090."""

import json
from pathlib import Path
import sys
import tarfile
import tempfile
from uuid import uuid4


ROOT=Path(__file__).resolve().parents[3]
LOCAL=ROOT/'runs/recording-repartition-5890/camera-precision-cause-controls'
REMOTE='/root/wzl/camera-precision-cause-controls'


def main():
    sys.path[:0]=[str(ROOT/f'tools/{p}') for p in ('baselines','maintenance')]
    from deploy_recording_repartition_5090 import bash
    from recording_paper_scale_5090 import transfer

    names=['experiment.py','experiment-bn.py','launch.log','bn-launch.log','first-attempt/p1-parent.log']
    raw_paths=[]
    for panel in ('p1','p2'):
        for arm in ('parent','other','same','inset','support','bn'):
            directory=f'runs/{panel}/{arm}'
            names.extend([f'{panel}-{arm}.log', f'{directory}/status.json'])
            if arm=='support':
                names.extend(f'{directory}/{name}-coco.json' for name in ('other','same'))
                nodes=('other','same')
            elif arm=='bn':
                nodes=('parent-params-same-bn','same-params-parent-bn')
            elif arm=='parent':
                nodes=('query-000','val-final')
            else:
                nodes=('query-064','query-192','val-final')
                raw_paths.append(f'{directory}/raw.pth')
            for n in nodes:
                names.extend(f'{directory}/{n}/{f}' for f in ('predictions.json','metrics.json'))
    package=f'precision-cause-outputs-{uuid4().hex[:10]}.tar'
    response=bash(f'''cd {REMOTE}
grep -qx completed launch.log
grep -qx completed bn-launch.log
sha256sum {' '.join(raw_paths)}
tar -cf /mnt/c/Users/Administrator/{package} {' '.join(names)}
''')
    digests={}
    for line in response.strip().splitlines():
        sha,path=line.split(maxsplit=1)
        digests[path]=sha
    dest=LOCAL/'outputs'
    assert not dest.exists()
    with tempfile.TemporaryDirectory(dir=LOCAL) as tmp:
        file=Path(tmp)/package
        transfer(file,package,upload=False)
        tmp_out=Path(tmp)/'outputs'
        with tarfile.open(file) as archive:
            assert set(archive.getnames())==set(names)
            archive.extractall(tmp_out,filter='data')
        for raw in raw_paths:
            status=json.loads((tmp_out/raw).with_name('status.json').read_bytes())
            assert status['status']=='completed' and status['updates']==192 and not status['test_content_read']
            assert digests[raw]==status['raw_sha256']
        (tmp_out/'remote-raw-sha256.json').write_text(json.dumps(digests,indent=2)+'\n', encoding='utf-8')
        tmp_out.rename(dest)


if __name__=='__main__':
    main()
