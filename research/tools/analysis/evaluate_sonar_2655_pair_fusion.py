"""Apply the fixed object-score fusion to archived A/B/C validation predictions."""

from argparse import ArgumentParser
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
import random

from prepare_scene_baselines import dump, sha
from recording_repartition_runtime import read


def run(args):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    acoustic_gt = args.tc / 'data/sonar-val-coco.json'
    optical_gt = args.camera / 'data/camera-val-coco.json'
    identity = lambda path: {r['id']: (r['sample'], r['recording']) for r in read(path)['images']}
    assert identity(acoustic_gt) == identity(optical_gt)
    ids = list(identity(acoustic_gt))
    assert len(ids) == 885
    node = 'train/monitor_val_actual_raw_epoch050'
    sources = {g: path / g / node for g, path in (('a', args.ab), ('b', args.ab), ('c', args.tc))}
    camera_path = args.camera / node / 'predictions.json'
    camera = {}
    for d in read(camera_path):
        if d['score'] >= .50 and d['score'] > camera.get(d['image_id'], {}).get('score', -1):
            camera[d['image_id']] = d
    shuffled = dict(zip(ids, random.Random(0).sample(ids, len(ids)), strict=True))
    fields = ('mAP', 'AP50', 'AP75', 'APsmall', 'APmedium', 'APlarge', 'AR1', 'AR10', 'AR100',
              'ARsmall', 'ARmedium', 'ARlarge')

    def score(rows):
        with redirect_stdout(StringIO()):
            gt = COCO(str(acoustic_gt))
            routine = COCOeval(gt, gt.loadRes(deepcopy(rows)), 'bbox')
            routine.evaluate()
            routine.accumulate()
            routine.summarize()
        return dict(zip(fields, routine.stats.tolist(), strict=True))

    args.output.mkdir()
    summary = {}
    for group, directory in sources.items():
        source = directory / 'predictions.json'
        detections = read(source)

        def rescore(lookup):
            result = []
            for d in detections:
                ref = camera.get(lookup.get(d['image_id']))
                if ref and ref['category_id'] != d['category_id']:
                    d = {**d, 'score': d['score'] * (1 - .25 * ref['score'])}
                result.append(d)
            return result

        paired, permuted = rescore(dict(zip(ids, ids, strict=True))), rescore(shuffled)
        assert rescore({}) == detections
        original = score(detections)
        assert original == read(directory / 'metrics.json')['pooled']
        summary[group] = dict(original=original, paired=score(paired), permuted=score(permuted),
                              missing_equals_acoustic=True, input_sha256=sha(source))
        dump(args.output / f'{group}-paired-predictions.json', paired)
        dump(args.output / f'{group}-permuted-predictions.json', permuted)
    dump(args.output / 'summary.json', dict(images=len(ids), confident_camera_views=len(camera),
         acoustic_gt_sha256=sha(acoustic_gt), camera_predictions_sha256=sha(camera_path), groups=summary))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('tc', 'ab', 'camera', 'output'):
        cli.add_argument(f'--{name}', required=True, type=lambda x: Path(x).resolve())
    run(cli.parse_args())
