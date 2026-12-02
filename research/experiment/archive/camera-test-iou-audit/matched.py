"""Compare archived teachers on shared frame IDs with identical released boxes."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys

from pycocotools.coco import COCO

from recompute import calculate, read


def main(source, target):
    archive = json.loads(source.read_bytes())
    cohorts = archive['cohorts']
    entries = {(e['split'], e['model']): e for e in archive['evaluations']}
    image_ledgers = {
        'Test608': read('runs/camera_scale_4787/test608/freeze.json')['data_sha256'],
        'Test518': read('DataSet/compact_test518/files-sha256.json'),
        'Test973': read('runs/recording-repartition-5890/data/test-files-sha256.json'),
        'Test1609': read('runs/cmhd50_camera_flyby_expanded/val-test/test-input-freeze.json')['files_sha256'],
    }
    digests = {split: {Path(p).stem: h for p, h in ledger.items() if p.startswith('camera/')}
               for split, ledger in image_ledgers.items()}

    def load(split, model):
        doc = read(cohorts[split]['gt_path'])
        pred = read(entries[split, model]['source_predictions'])
        ims = {r['sample']: r for r in doc['images']}
        ann = {r['image_id']: r for r in doc['annotations']}
        return doc, ims, ann, pred

    def compare(label, specs, recording=None):
        sources = [load(*p) for p in specs]
        common = set.intersection(*(set(im) for _, im, _, _ in sources))
        if recording:
            common = {s for s in common if sources[0][1][s]['recording'].endswith(recording)}
        assert common and all(len({digests[split][s] for split, _ in specs}) == 1 for s in common)
        docs, imgs, anns, _ = sources[0]
        keys = ('category_id', 'bbox', 'area', 'iscrowd')
        assert all(tuple(anns[imgs[s]['id']][k] for k in keys) ==
                   tuple(boxes[ims[s]['id']][k] for k in keys)
                   for _, ims, boxes, _ in sources[1:] for s in common)
        ids = {imgs[s]['id'] for s in common}
        with redirect_stdout(StringIO()):
            gt = COCO()
            gt.dataset = dict(docs, images=[r for r in docs['images'] if r['id'] in ids],
                              annotations=[anns[i] for i in sorted(ids)])
            gt.createIndex()
            by_rec = {}
            for r in gt.imgs.values():
                by_rec.setdefault(r['recording'], []).append(r['id'])
            values = {}
            for (split, model), (_, ims, _, predictions) in zip(specs, sources):
                remap = {ims[s]['id']: imgs[s]['id'] for s in common}
                dt = gt.loadRes([dict(p, image_id=remap[p['image_id']]) for p in predictions if p['image_id'] in remap])
                values[f'{split} {model}'] = dict(pooled=calculate(gt, dt), by_recording={r: calculate(gt, dt, images=ids)
                                                                                         for r, ids in by_rec.items()})
        return label, dict(n=len(common), input_bytes_identical=True, published_GT_identical=True,
                           recordings={r: len(ids) for r, ids in by_rec.items()}, models=values)

    out = dict([
        compare('Test608 frames', [('Test608','Train4787 YOLOX-M'), ('Test1609','Train3282 YOLOX-M')]),
        compare('174711 frames', [('Test518','Train4787 YOLOX-M'), ('Test973','Train3872 YOLOX-M'),
                                 ('Test1609','Train3282 YOLOX-M')], '174711'),
    ])
    with target.open('x', encoding='utf-8') as stream:
        json.dump(out, stream, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    main(*(Path(p) for p in sys.argv[1:]))
