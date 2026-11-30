"""Freeze a Train subset, then audit raw rank candidates using completed weights."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def manifest(data, output):
    ledger = read(data / 'files-sha256.json')
    filenames = [f'{side}-train-{kind}.json' for side in ('sonar', 'camera')
                 for kind in ('coco', 'dataset')]
    hashes = {name: sha(data / name) for name in filenames}
    assert all(ledger[name] == digest for name, digest in hashes.items())
    groups = defaultdict(list)
    by_side = {}
    for side in ('sonar', 'camera'):
        coco = read(data / f'{side}-train-coco.json')
        categories = {c['id']: c['name'] for c in coco['categories']}
        targets = {a['image_id']: categories[a['category_id']] for a in coco['annotations']}
        by_side[side] = {i['sample']: dict(recording=i['recording'], category=targets[i['id']])
                         for i in coco['images']}
    assert by_side['camera'] == by_side['sonar'] and len(by_side['sonar']) == 3872
    for sample, info in by_side['sonar'].items():
        groups[info['recording']].append(dict(sample=sample, **info))
    assert len(groups) == 34
    selected = {}
    for recording, rows in sorted(groups.items()):
        rows.sort(key=lambda r: int(r['sample'].rsplit('_', 1)[-1]))
        count = min(4, len(rows))
        selected[recording] = [rows[round(i * (len(rows) - 1) / (count - 1))]
                               for i in range(count)] if count > 1 else rows
    order = [r for index in range(4) for rows in selected.values() for r in rows[index:index+1]]
    write(output, dict(source_freeze_sha256=read(data / 'dataset-freeze.json')['source_freeze_sha256'],
                       files=hashes, rows=order))


def rank(head, outputs, samples):
    import torch
    from rank_kd_runtime import select_first
    classes, boxes, objects = outputs
    sizes = [o.shape[-2:] for o in objects]
    obj = torch.cat([o.flatten(1) for o in objects], dim=1)
    cls = torch.cat([c.flatten(2) for c in classes], dim=2).transpose(1, 2)
    reg = torch.cat([b.flatten(2) for b in boxes], dim=2).transpose(1, 2)
    priors = torch.cat(head.prior_generator.grid_priors(
        sizes, dtype=obj.dtype, device=obj.device, with_stride=True))
    centers = priors[:, :2] + 0.5 * priors[:, 2:]
    hw = obj.new_tensor([sample.img_shape for sample in samples])
    valid = (centers[None] < hw[:, None, [1, 0]]).all(dim=-1)
    assert (valid.sum(dim=1) >= 5).all()
    indices = obj.masked_fill(~valid, -torch.inf).argsort(dim=1, descending=True, stable=True)[:, :5]
    batch = torch.arange(len(samples), device=obj.device)[:, None]
    decoded = head._bbox_decode(priors[indices].flatten(0, 1),
                                reg[batch, indices].flatten(0, 1)).reshape(-1, 5, 4)
    targets = torch.cat([sample.gt_instances.bboxes for sample in samples])
    labels = torch.cat([sample.gt_instances.labels for sample in samples])
    assert len(targets) == len(samples)
    overlap = head.assigner.iou_calculator(decoded.flatten(0, 1),
                                          targets.repeat_interleave(5, dim=0), is_aligned=True)
    all_iou = overlap.reshape(-1, 5).tolist()
    scores = obj[batch, indices].sigmoid().tolist()
    logits = cls[batch, indices].tolist()
    _, baseline = select_first(head, outputs, samples, diagnostic=True)
    rows = []
    for i, sample in enumerate(samples):
        assert abs(all_iou[i][0] - baseline[i]['iou']) < 1e-6
        assert scores[i][0] == baseline[i]['objectness'] and logits[i][0] == baseline[i]['class_logits']
        rows.append(dict(sample=sample.sample_id, img_shape=list(sample.img_shape),
                         gt_class=int(labels[i]), gt_xyxy=targets[i].tolist(),
                         candidates=[dict(iou=ov, objectness=score, predicted_class=max(
                             range(len(logit)), key=logit.__getitem__), logits=logit, xyxy=box)
                             for ov, score, logit, box in zip(all_iou[i], scores[i], logits[i],
                                                            decoded[i].tolist())]))
    return rows


def run(args):
    sys.path[:0] = [str(args.baselines), str(args.repo)]
    import torch
    from mmengine.config import Config
    from mmengine.dataset import pseudo_collate
    from mmengine.registry import MODELS, init_default_scope
    from mmengine.runner import Runner
    from mmengine.utils import import_modules_from_strings
    import aodet.datasets, aodet.models, aodet.engine
    from aodet.torch_load_compat import trusted_torch_load
    from scene_baseline_runtime import identified_state

    selected = read(args.manifest)
    assert selected['source_freeze_sha256'] == read(args.data / 'dataset-freeze.json')['source_freeze_sha256']
    assert all(sha(args.data / name) == digest for name, digest in selected['files'].items())
    assert torch.cuda.is_available() and torch.cuda.get_device_name(0) == 'NVIDIA GeForce RTX 5090 D v2'
    torch.set_num_threads(4)
    student_cfg = Config.fromfile(str(args.student / 'resolved_config.py'), import_custom_modules=False)
    teacher_cfg = Config.fromfile(str(args.teacher / 'resolved_config.py'), import_custom_modules=False)
    for cfg in (teacher_cfg, student_cfg):
        import_modules_from_strings(**cfg.custom_imports)
    init_default_scope(student_cfg.get('default_scope', 'mmdet'))
    dataset = Runner.build_dataloader(student_cfg.train_dataloader.to_dict(), seed=0).dataset
    indices = {row['sample_id']: index for index, row in enumerate(dataset.data_list)}
    assert len(indices) == len(dataset) == 3872
    actual_hashes = {}
    ledger = read(args.data / 'files-sha256.json')
    for side in ('camera', 'sonar'):
        subset = {row['sample_id']: row for row in read(args.data / f'{side}-train-dataset.json')}
        for row in selected['rows']:
            entry = subset[row['sample']]
            assert entry['recording'] == row['recording'] and entry['role'] == 'train'
            rel = entry[f'fp_{side}']
            digest = sha(args.data / rel)
            assert digest == ledger[rel] == entry['source_image_sha256']
            actual_hashes[rel] = digest

    def load(cfg, train, epoch):
        status = read(train / 'status.json')
        assert status['status'] == 'completed' and status['source_freeze_sha256'] == selected['source_freeze_sha256']
        path = train / ('raw_epoch_50.pth' if epoch == 50 else f'epoch_{epoch}.pth')
        digest = sha(path)
        with trusted_torch_load():
            state = torch.load(path, map_location='cpu', weights_only=False)
        if epoch == 50:
            assert digest == status['raw_sha256']
            identity = state['workflow_weight_identity']
            assert identity['kind'] == 'raw' and identity['epoch'] == 50
            assert identity['verified_against_live_models'] and identity['parent_sha256'] == status['checkpoint_sha256']
            weights = state['state_dict']
        else:
            assert state['meta']['epoch'] == epoch
            weights = identified_state(state, 'raw')
        model = MODELS.build(cfg.model)
        model.load_state_dict(weights, strict=True)
        return model.cuda().eval(), digest

    teacher, teacher_sha = load(teacher_cfg, args.teacher, 50)
    teacher.requires_grad_(False)
    epochs = [epoch for epoch in (10, 20, 30, 40) if (args.student / f'epoch_{epoch}.pth').is_file()]
    epochs = (epochs[:1] if epochs else []) + [50]
    students = {epoch: load(student_cfg, args.student, epoch) for epoch in epochs}
    if args.action == 'gradients':
        from gradient_diagnose import capture
        values = {epoch: capture(student, dataset, indices, selected['rows'], teacher)
                  for epoch, (student, _) in students.items()}
        write(args.output, dict(manifest_sha256=sha(args.manifest), teacher_sha256=teacher_sha,
                                student_sha256={k: v[1] for k, v in students.items()},
                                torch=torch.__version__, gpu=torch.cuda.get_device_name(0), epochs=values))
        return
    rows = []
    with torch.inference_mode():
        for offset in range(0, len(selected['rows']), 8):
            manifest_rows = selected['rows'][offset:offset + 8]
            batch = pseudo_collate([dataset[indices[r['sample']]] for r in manifest_rows])
            camera_batch = batch.pop('teacher_batch')
            packed = teacher.data_preprocessor(camera_batch, training=False)
            head = teacher.camera_head
            camera = rank(head, head(teacher.extract_camera_feat(packed['inputs']['camera'])),
                          packed['data_samples']['camera'])
            sonar = {}
            for epoch, (student, _) in students.items():
                packed = student.data_preprocessor(batch, training=False)
                head = student.uncoupled_sonar_head
                sonar[epoch] = rank(head, head(student.extract_sonar_feat(packed['inputs']['sonar'])),
                                    packed['data_samples']['sonar'])
            for i, row in enumerate(manifest_rows):
                candidates = {epoch: values[i] for epoch, values in sonar.items()}
                assert all(value['sample'] == row['sample'] and value['gt_class'] == camera[i]['gt_class']
                           for value in candidates.values()) and camera[i]['sample'] == row['sample']
                rows.append(dict(**row, camera=camera[i], sonar=candidates))
            print(f'{len(rows)}/{len(selected["rows"])}', flush=True)
    write(args.output, dict(manifest_sha256=sha(args.manifest), train_image_sha256=actual_hashes,
                            teacher_sha256=teacher_sha, student_sha256={k: v[1] for k, v in students.items()},
                            config_sha256={name: sha(path / 'resolved_config.py') for name, path in
                                           (('teacher', args.teacher), ('student', args.student))},
                            torch=torch.__version__, gpu=torch.cuda.get_device_name(0), rows=rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('manifest', 'run', 'gradients'))
    for name in ('data', 'output', 'repo', 'baselines', 'teacher', 'student', 'manifest'):
        parser.add_argument(f'--{name}', type=Path, required=name in ('data', 'output'))
    args = parser.parse_args()
    if args.action == 'manifest':
        manifest(args.data, args.output)
    else:
        run(args)
