"""Freeze recording-level support/query cohorts from the original Train only."""

import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / 'runs/recording-repartition-5890/data'
PANELS = {
    'p1': (('175905','104749','123500'), ('180722','105230','123841')),
    'p2': (('180506','105230','124440'), ('181139','104749','123841')),
}


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(p, obj):
    p.write_text(json.dumps(obj, indent=2) + '\n', encoding='utf-8')


def frame(row):
    return int(row['sample_id'].rsplit('_', 1)[1])


def uniform(rows, n):
    assert len(rows) >= n
    return [rows[round(i*(len(rows)-1)/(n-1))] for i in range(n)]


def inset(box):
    x, y, w, h = box
    assert min(w, h) > 4
    return [x+2, y+2, w-4, h-4]


def prepare(output):
    output.mkdir(parents=True, exist_ok=False)
    source = ROOT / 'DataSet/reviews/recording-paper-scale/manifest.json'
    manifest = read(source)
    assert sha(source) == '8d1ee88d003b05b9bb2c393dcad7b29cbaf5d0f7b1a0b4338d3926f8e510ae86'
    input_path = DATA / 'camera-train-dataset.json'
    assert sha(input_path) == manifest['files']['camera-train-dataset.json']
    tr = read(input_path)
    parent = manifest['candidates']['quality-coverage']
    parent_ids = set(parent['sample_ids'])
    assert len(parent_ids) == 1800
    originals = read(DATA / 'camera-train-coco.json')
    ledger = read(DATA / 'files-sha256.json')
    parent_image_digests = {ledger[r['fp_camera']] for r in tr if r['sample_id'] in parent_ids}
    boxes = {a['image_id']: a for a in originals['annotations']}
    images = {im['id']: im for im in originals['images']}
    selected = {}
    for panel, (targets, controls) in PANELS.items():
        cohort = output / panel
        cohort.mkdir()
        membership = {}
        b, c, query = [], [], []
        for cat, (target, reference) in enumerate(zip(targets, controls)):
            eligible = {}
            for rec in (target, reference):
                rows = sorted([r for r in tr if r['recording'].endswith('_'+rec)], key=frame)
                assert len({r['recording'] for r in rows}) == 1
                assert all(r['labels_camera'] == [cat] and r['role']=='train' and r['scene_id'].endswith('|standard|L_to_R') for r in rows)
                assert rows[0]['recording'] not in parent['per_recording']
                assert not {r['sample_id'] for r in rows} & parent_ids
                eligible[rec] = rows
            steps = {}
            last = uniform(eligible[target][(2*len(eligible[target]))//3:], 32)
            local = uniform(eligible[target][:len(eligible[target])//3],24)
            other = uniform(eligible[reference][:len(eligible[reference])//3],24)
            assert last[0]['recording'] == local[0]['recording'] and last[0]['recording'] != other[0]['recording']
            steps.update(label=cat, target=last[0]['recording'], other=other[0]['recording'],
                         support_last=frame(local[-1]), query_first=frame(last[0]), interval=frame(last[0])-frame(local[-1]))
            membership[target] = steps
            b.extend(other); c.extend(local); query.extend(last)
        all_frames = b+c+query
        assert len(all_frames) == len({r['sample_id'] for r in all_frames}) == 240
        query_digests={ledger[r['fp_camera']] for r in query}
        assert len(query_digests)==96 and not query_digests & parent_image_digests
        assert not query_digests & {ledger[r['fp_camera']] for r in b+c}
        assert [r['labels_camera'] for r in b] == [r['labels_camera'] for r in c]
        frames={r['fp_camera']: ledger[r['fp_camera']] for r in all_frames}
        assert all(sha(DATA/k)==h for k,h in frames.items())
        for arm, rows in [('other',b),('same',c),('inset', [dict(r,boxes_camera=[inset(r['boxes_camera'][0])]) for r in c]),('query',query)]:
            dump(cohort / f'{arm}.json',rows)
        ids = [r['coco_camera_image_id'] for r in query]
        assert all(r['boxes_camera']==[boxes[i]['bbox']] for r,i in zip(query,ids))
        query_gt = dict(originals, images=[images[i] for i in ids], annotations=[boxes[i] for i in ids])
        dump(cohort/'query-coco.json',query_gt)
        shifted=[]
        for a in query_gt['annotations']:
            b2=inset(a['bbox'])
            shifted.append(dict(a,bbox=b2,area=b2[2]*b2[3]))
        dump(cohort/'query-inset-coco.json',dict(query_gt,annotations=shifted))
        selected[panel]=dict(frames_sha256=frames, recordings=membership,
                             json_sha256={p.name:sha(p) for p in sorted(cohort.glob('*.json'))})
    dump(output/'freeze.json',dict(parent_manifest_sha256=sha(source), source_train_sha256=sha(input_path),panels=selected))


if __name__ == '__main__':
    prepare(Path(sys.argv[1]).resolve())
