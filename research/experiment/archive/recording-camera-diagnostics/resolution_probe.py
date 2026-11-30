"""Prepare and score the paired SD/FHD Val probe with the frozen camera teacher."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys

from diagnose import ROOT, RUN, read


WEIGHT_SHA = '51cffed4fd85670567ed5dd2fbd9ad4c8aa15ce72488b24b6f28216b1d986462'


def digest(path):
    checksum = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf8')


def prepare(output):
    from PIL import Image, ImageChops

    source = ROOT / 'DataSet/sources/camera_temporal_all'
    manifest = source / 'manifest-resolved.json'
    by_sample = {r['sample']: r for r in read(manifest)['items']}
    data = RUN / 'data'
    rows = {r['sample_id']: r for r in read(data / 'camera-val-dataset.json')}
    coco = read(data / 'camera-val-coco.json')
    gt = {a['image_id']: a for a in coco['annotations']}
    ledger = read(data / 'files-sha256.json')
    eligible = defaultdict(list)
    inclusion = defaultdict(Counter)
    for im in coco['images']:
        counts = inclusion[im['recording']]
        entry = by_sample.get(im['sample'])
        if entry is None:
            counts['no_correspondence_record'] += 1
            continue
        if 'image' not in entry:
            counts[entry['status']] += 1
            continue
        sd = data / im['file_name']
        fhd = source / entry['image']
        reference = source / entry['reference_sd']
        if not (fhd.is_file() and reference.is_file()):
            counts['correspondence_image_unavailable'] += 1
            continue
        annotation = gt[im['id']]
        if entry['boxes_fhd_xywh'] != [[3 * x for x in annotation['bbox']]]:
            counts['bbox_mismatch'] += 1
            continue
        with Image.open(sd) as frozen, Image.open(reference) as ref:
            assert frozen.size == ref.size == (640, 360)
            if ImageChops.difference(frozen.convert('RGB'), ref.convert('RGB')).getbbox():
                counts['sd_pixel_mismatch'] += 1
                continue
        counts['eligible'] += 1
        eligible[im['recording']].append((im, entry, sd, fhd))

    output.mkdir(parents=True, exist_ok=False)
    for side in ('sd', 'fhd'):
        (output / side).mkdir()
    members = []
    selections = []
    batches = dict(sd=[], fhd=[])
    for rec, candidates in sorted(eligible.items()):
        candidates.sort(key=lambda pair: pair[1]['aris_frame'])
        n = min(len(candidates), 12)
        indices = [round(i * (len(candidates) - 1) / (n - 1)) for i in range(n)] if n > 1 else [0]
        for i in indices:
            im, entry, sd, fhd = candidates[i]
            assert digest(sd) == ledger[im['file_name']]
            sd_name, fhd_name = f"sd/{im['sample']}.jpg", f"fhd/{im['sample']}.png"
            shutil.copyfile(sd, output / sd_name)
            with Image.open(fhd) as native:
                assert native.size == (1920, 1080)
                native.convert('RGB').resize((640, 360), Image.Resampling.BOX).save(output / fhd_name)
            for side, relative in (('sd', sd_name), ('fhd', fhd_name)):
                batches[side].append(dict(rows[im['sample']], fp_camera=relative))
            selections.append(im)
            members.append(dict(sample=im['sample'], recording=rec, image_id=im['id'],
                                fhd_source=entry['image'], fhd_native_sha256=digest(fhd),
                                sd_sha256=digest(output / sd_name), fhd_resized_sha256=digest(output / fhd_name),
                                time_residual_s=entry['time_residual_s']))
        inclusion[rec]['selected'] = n

    for side, items in batches.items():
        dump(output / f'camera-{side}-dataset.json', items)
    dump(output / 'camera-val-coco.json', dict(coco, images=selections, annotations=[gt[im['id']] for im in selections]))
    dump(output / 'probe-manifest.json', dict(source_manifest_sha256=digest(manifest), n=len(members),
                                              inclusion=dict(inclusion), members=members))
    print(f'Prepared {len(members)} pairs covering {len(eligible)}/{len(inclusion)} recordings', flush=True)


def evaluate(data, source, repo, output, *, gt_name='camera-val-coco.json', sides=('sd', 'fhd')):
    from contextlib import redirect_stdout
    from io import StringIO
    import torch
    from mmengine.config import Config
    from mmengine.runner import Runner
    from mmengine.utils import import_modules_from_strings
    from pycocotools.coco import COCO

    from diagnose import score

    sys.path[:0] = [str(repo), str(ROOT / 'tools/baselines')]
    from aodet.cuda_compat import install_nms_cpu_fallback
    from aodet.torch_load_compat import trusted_torch_load
    from camera_baseline_runtime import evaluate_val

    assert torch.cuda.is_available()
    weight = source / 'raw_epoch_50.pth'
    assert digest(weight) == WEIGHT_SHA
    cfg = Config.fromfile(str(source / 'resolved_config.py'), import_custom_modules=False)
    cfg.work_dir = str(output)
    assert cfg.experiment_name == 'recording_repartition_camera_m'
    assert next(t for t in cfg.train_pipeline if t['type'] == 'AOPairedResize')['keep_ratio'] is True
    import_modules_from_strings(**cfg.custom_imports)
    gt_path = data / gt_name
    count = len(read(gt_path)['images'])
    output.mkdir(parents=True, exist_ok=False)
    result = dict(n=count, gpu=torch.cuda.get_device_name(0), raw_sha256=WEIGHT_SHA,
                  gt_sha256=sha256(gt_path.read_bytes()).hexdigest(), paired=len(sides) > 1)
    torch.set_num_threads(4)
    with trusted_torch_load():
        runner = Runner.from_cfg(cfg)
        saved = torch.load(weight, map_location='cpu', weights_only=False)
        identity = saved['workflow_weight_identity']
        assert identity['kind'] == 'raw' and identity['epoch'] == 50
        assert identity['verified_against_live_models']
        assert identity['parent_sha256'] == read(source / 'status.json')['checkpoint_sha256']
        runner.model.load_state_dict(saved['state_dict'], strict=True)
        install_nms_cpu_fallback()

        class Adapter:
            def eval(self):
                runner.model.eval()

            def test_step(self, batch):
                return {'camera': runner.model.test_step(batch)['camera']}

        for side in sides:
            spec = cfg.train_dataloader.to_dict()
            spec['sampler']['shuffle'] = False
            spec['dataset']['ann_file'] = str(data / f'camera-{side}-dataset.json')
            loader = Runner.build_dataloader(spec, seed=0)
            assert len(loader.dataset) == count
            with redirect_stdout(StringIO()):
                metrics = evaluate_val(Adapter(), loader, gt_path, output / side)
                gt = COCO(str(gt_path))
            assert metrics['counts']['images'] == metrics['counts']['gt'] == count
            result[side] = score(gt, read(output / side / 'predictions.json'))
    dump(output / ('paired-metrics.json' if len(sides) > 1 else 'metrics.json'), result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('prepare', 'evaluate'))
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--source', type=Path)
    p.add_argument('--repo', type=Path)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    if args.stage == 'prepare':
        prepare(args.data.resolve())
    else:
        evaluate(*(path.resolve() for path in (args.data, args.source, args.repo, args.output)))


if __name__ == '__main__':
    main()
