"""Compare fixed-score coordinate fusion, candidate coverage and archived box reviews."""

from collections import Counter, defaultdict
from statistics import median
import sys

from pycocotools.coco import COCO

from inputs import DATA, OUTPUT, ROOT, RUN, digest, dump, read

sys.path.insert(0, str(ROOT / 'experiment/archive/recording-camera-diagnostics'))
from diagnose import center_and_size, from_center, iou, score


def group(rows):
    result = defaultdict(list)
    for row in rows:
        result[row['image_id'], row['category_id']].append(row)
    return result


def match(anchor, support):
    available = group(support)
    matches = {}
    for index in sorted(range(len(anchor)), key=lambda i: anchor[i]['score'], reverse=True):
        row = anchor[index]
        candidates = available[row['image_id'], row['category_id']]
        if candidates:
            best = max(range(len(candidates)), key=lambda i: iou(row['bbox'], candidates[i]['bbox']))
            if iou(row['bbox'], candidates[best]['bbox']) >= .5:
                matches[index] = candidates.pop(best)
    return matches


def mid(a, b):
    return [(x+y)/2 for x, y in zip(a, b)]


def fuse(anchor, matches, component):
    output = list(anchor)
    for i, support in matches.items():
        center, size = center_and_size(anchor[i]['bbox'])
        other_center, other_size = center_and_size(support['bbox'])
        if component in ('center', 'full'):
            center = mid(center, other_center)
        if component in ('size', 'full'):
            size = mid(size, other_size)
        output[i] = dict(anchor[i], bbox=from_center(center, size))
    return output


def edges(box):
    x, y, w, h = box
    return [x, y, x+w, y+h]


def xywh(edge):
    x, y, right, bottom = edge
    return [x, y, right-x, bottom-y]


def candidate_probe(gt, anchors, supports, matches):
    original = group(anchors)
    extra = group(supports)
    by_index = {id(row): i for i, row in enumerate(anchors)}
    frames = []
    for ann in gt.anns.values():
        im = gt.imgs[ann['image_id']]
        key = (ann['image_id'], ann['category_id'])
        a, b = original[key], extra[key]
        reference = ann['bbox']
        best_a = max((iou(p['bbox'], reference) for p in a), default=0.)
        best_b = max((iou(p['bbox'], reference) for p in b), default=0.)
        top = max(a, key=lambda row: row['score'], default=None)
        partner = matches.get(by_index[id(top)]) if top else None
        shared_error = None
        if partner and max(best_a, best_b) < .95 and min(best_a, best_b) >= .85:
            original_edges = edges(reference)
            err_a = [p-g for p, g in zip(edges(top['bbox']), original_edges)]
            err_b = [p-g for p, g in zip(edges(partner['bbox']), original_edges)]
            shared_error = dict(anchor=err_a, support=err_b)
        frames.append(dict(sample=im['sample'], recording=im['recording'],
                           category_id=ann['category_id'], anchor=best_a, support=best_b,
                           shared_edge_error=shared_error))
    return frames


def coverage(frames):
    counts = {}
    for threshold in (.90, .95):
        both = sum(min(r['anchor'], r['support']) >= threshold for r in frames)
        a = sum(r['anchor'] >= threshold for r in frames)
        b = sum(r['support'] >= threshold for r in frames)
        counts[str(threshold)] = dict(anchor=a, support=b, either=a+b-both, both=both)
    edge_rows = [r['shared_edge_error'] for r in frames if r['shared_edge_error']]
    out = dict(frames=len(frames), hits=counts, joint_near_misses=len(edge_rows))
    if edge_rows:
        out['same_signed_edge_fraction'] = [
            sum(r['anchor'][i]*r['support'][i] > 0 for r in edge_rows)/len(edge_rows) for i in range(4)]
        out['median_anchor_error_px'] = [median(r['anchor'][i] for r in edge_rows) for i in range(4)]
        out['median_support_error_px'] = [median(r['support'][i] for r in edge_rows) for i in range(4)]
    return out


def prior_boxes(gt, predictions):
    paired_path = ROOT / 'DataSet/reviews/grenade_annotation_origin_pilot/results/paired/agreement.json'
    paired = read(paired_path)
    ledger = read(DATA / 'files-sha256.json')
    membership = {}
    for role in ('train', 'val'):
        coco = read(DATA / f'camera-{role}-coco.json')
        boxes = {row['image_id']: row['bbox'] for row in coco['annotations']}
        for im in coco['images']:
            membership[im['sample']] = (role, ledger[im['file_name']], edges(boxes[im['id']]))
    links = []
    for row in paired['rows']:
        current_role, file_hash, coordinates = membership.get(row['sample'], (None, None, None))
        links.append(dict(sample=row['sample'], historical_role=row['role'], current_role=current_role,
                          same_image=file_hash == row['sha256'],
                          same_original_coordinates=coordinates == row['reference_xyxy']))
    archived_path = ROOT / 'DataSet/reviews/recording-camera-localization-followup/comparison.json'
    reviewed_rows = read(archived_path)['rows']
    ann_by_id = {a['image_id']: a for a in gt.anns.values()}
    val_by_sample = {im['sample']: im['id'] for im in gt.imgs.values()}
    archived_hits = {}
    for name, rows in predictions.items():
        by_group = group(rows)
        frame_rows = []
        for row in reviewed_rows:
            if row['role'] != 'val':
                continue
            image_id = val_by_sample[row['sample']]
            ann = ann_by_id[image_id]
            assert row['category'] == ann['category_id'] and edges(ann['bbox']) == row['published_box']
            candidates = by_group[image_id, ann['category_id']]
            top = max(candidates, key=lambda r: r['score'], default=None)
            frame_rows.append(dict(sample=row['sample'], category_id=ann['category_id'],
                published=iou(top['bbox'], ann['bbox']) if top else 0.,
                earlier_visible_box=iou(top['bbox'], xywh(row['manual_box'])) if top else 0.))
        subsets = {'all': frame_rows, 'grenade': [r for r in frame_rows if r['category_id'] == 3]}
        archived_hits[name] = dict(frames=frame_rows, stats={k: dict(n=len(v), **{
            key: dict(median_iou=median(r[key] for r in v), above90=sum(r[key]>=.90 for r in v),
                      above95=sum(r[key]>=.95 for r in v)) for key in ('published', 'earlier_visible_box')
        }) for k, v in subsets.items()})
    exact_links = Counter(r['current_role'] or 'outside_train_val' for r in links if r['same_image'])
    return dict(paired_sha256=digest(paired_path), paired_membership=links, matching_file_counts=exact_links,
                existing_visible_boxes_sha256=digest(archived_path), comparison=archived_hits)


def ranking_probe(gt, original, affine, baseline, features):
    match_by_id = match(original, affine) if affine is not None else {}
    grenade_id, = [key for key, cat in gt.cats.items() if cat['name'] == 'incindiary_grenade']
    indices = [i for i, row in enumerate(original) if row['category_id'] == grenade_id]
    boxes = {ann['image_id']: ann['bbox'] for ann in gt.anns.values() if ann['category_id'] == grenade_id}
    recordings = sorted({gt.imgs[image_id]['recording'] for image_id in boxes})
    scores_to_assign = sorted((original[i]['score'] for i in indices), reverse=True)
    proxy = {}
    for feature in features:
        values = {}
        for i in indices:
            pred = original[i]
            bbox = pred['bbox']
            if feature == 'cross_model_iou':
                values[i] = iou(bbox, match_by_id[i]['bbox']) if i in match_by_id else 0.
            elif feature == 'short_side':
                values[i] = min(bbox[2:])
            else:
                values[i] = iou(bbox, boxes[pred['image_id']]) if pred['image_id'] in boxes else 0.
        ranked = sorted(indices, key=values.__getitem__, reverse=True)
        modified = list(original)
        for i, value in zip(ranked, scores_to_assign):
            modified[i] = dict(original[i], score=value)
        assert all(a['bbox'] == b['bbox'] and a['category_id'] == b['category_id'] and
                   a['image_id'] == b['image_id'] for a, b in zip(original, modified))
        position = {index: order for order, index in enumerate(ranked)}
        eval_order = sorted(range(len(modified)), key=lambda i: (-modified[i]['score'], position.get(i, i)))
        result = score(gt, [modified[i] for i in eval_order])
        category = gt.cats[grenade_id]['name']
        prior = baseline['per_class'][category]
        metrics = result['per_class'][category]
        record_delta = {r: result['per_recording'][r]['AP95'] - baseline['per_recording'][r]['AP95']
                        for r in recordings}
        passed = (feature != 'oracle_iou' and metrics['AP95'] - prior['AP95'] >= .01 and
                  sum(v >= 0. for v in record_delta.values()) >= 3 and metrics['mAP'] - prior['mAP'] >= -.01)
        proxy[feature] = dict(scores=result, per_recording_delta_ap95=record_delta, passed=passed,
                              rank_prediction_indices=ranked)
    any_hit = {original[i]['image_id'] for i in indices if original[i]['image_id'] in boxes and
               iou(original[i]['bbox'], boxes[original[i]['image_id']]) >= .95}
    return dict(candidates=len(indices), hits95=len(any_hit),
                matched=sum(i in match_by_id for i in indices) if affine is not None else None, arms=proxy)


def main():
    gt_path = DATA / 'camera-val-coco.json'
    gt = COCO(str(gt_path))
    gt_hash = digest(gt_path)
    follow = RUN / 'camera-localization-followup'
    observed = {}
    inputs = {}
    inputs_meta = {}
    recording_scale = ROOT / 'runs/recording-paper-scale/quality-coverage/continue'
    models = {
        'seed0-control': (follow / 'control', 'monitor_val_actual_raw_epoch002', 968),
        'seed0-affine': (follow / 'affine', 'monitor_val_actual_raw_epoch002', 968),
        'seed1-control': (follow / 'seed1-control', 'monitor_val_actual_raw_epoch002', 968),
        'seed1-affine': (follow / 'seed1-affine', 'monitor_val_actual_raw_epoch002', 968),
        'coverage1800': (recording_scale, 'monitor_val_actual_raw_epoch050', None),
        'uniform1800': (recording_scale.parents[1] / 'uniform/continue', 'monitor_val_actual_raw_epoch050', None),
    }
    for name, (folder, checkpoint, steps) in models.items():
        status = read(folder / 'status.json')
        assert status['status'] == 'completed'
        if steps:
            assert status['val_gt_sha256'] == gt_hash and not status['test_content_read']
        else:
            manifest = ROOT / 'DataSet/reviews/recording-paper-scale/manifest.json'
            assert status['manifest_sha256'] == digest(manifest)
            assert read(manifest)['files']['camera-val-coco.json'] == gt_hash
        path = folder / checkpoint / 'predictions.json'
        inputs[name] = read(path)
        assert all(p['image_id'] in gt.imgs and p['category_id'] in gt.cats for p in inputs[name])
        observed[name] = score(gt, inputs[name])
        archived = read(path.with_name('metrics.json'))
        assert abs(observed[name]['pooled']['mAP'] - archived['pooled']['mAP']) < 1e-12
        assert all(abs(values['mAP'] - archived['per_class'][key]['mAP']) < 1e-12
                   for key, values in observed[name]['per_class'].items())
        raw_sha = status['raw_sha256'] if not steps or status['steps'] == steps else None
        local_weight = folder / 'raw.pth'
        if local_weight.exists() and raw_sha:
            assert digest(local_weight) == raw_sha
        inputs_meta[name] = dict(predictions_sha256=digest(path), predictions=path.relative_to(ROOT).as_posix(),
            status_sha256=digest(folder / 'status.json'), raw_sha256_at_evaluated_step=raw_sha, steps=steps)
    for seed in (0, 1):
        a, c = [read(models[f'seed{seed}-{arm}'][0] / 'status.json') for arm in ('control', 'affine')]
        assert a['seed'] == c['seed'] == seed
        assert all(a[k] == c[k] for k in ('sampler_sha256', 'initial_raw_sha256', 'dataset_sha256', 'lr'))

    comparisons = {
        'seed0': ('seed0-affine', 'seed0-control'),
        'seed1': ('seed1-affine', 'seed1-control'),
        'different_train_list': ('seed0-affine', 'coverage1800'),
    }
    report = {}
    for label, (anchor, support) in comparisons.items():
        original, other = inputs[anchor], inputs[support]
        matched = match(original, other)
        frames = candidate_probe(gt, original, other, matched)
        per_category = {gt.cats[cat]['name']: coverage([r for r in frames if r['category_id'] == cat])
                        for cat in gt.cats}
        per_recording = {rec: coverage([r for r in frames if r['recording'] == rec])
                         for rec in sorted({r['recording'] for r in frames})}
        baseline = observed[anchor]
        arms = {}
        fused_rows = {}
        for option in ('center', 'size', 'full'):
            fused = fuse(original, matched, option)
            assert [{k: v for k, v in r.items() if k != 'bbox'} for r in fused] == [
                {k: v for k, v in r.items() if k != 'bbox'} for r in original]
            fused_rows[option] = fused
            metrics = score(gt, fused)
            delta = {cat: m['mAP'] - baseline['per_class'][cat]['mAP'] for cat, m in metrics['per_class'].items()}
            overall = metrics['pooled']['mAP'] - baseline['pooled']['mAP']
            passed = overall >= .01 and delta['incindiary_grenade'] >= .01 and min(delta.values()) >= -.01
            arms[option] = dict(scores=metrics, delta_map=overall, delta_per_category=delta, passed=passed)
        dump(OUTPUT / f'box-complementarity-{label}-predictions.json', fused_rows)
        report[label] = dict(anchor=anchor, support=support, matches=len(matched), arms=arms,
            coverage=dict(overall=coverage(frames), per_category=per_category, per_recording=per_recording), frames=frames)
    prior_models = ('seed0-control', 'seed0-affine', 'seed1-affine', 'coverage1800')
    dump(OUTPUT / 'box-complementarity.json', dict(gt_sha256=gt_hash, inputs=inputs_meta, baseline_scores=observed,
        comparisons=report, prior_box_review=prior_boxes(gt, {k: inputs[k] for k in prior_models}),
        coverage_ranking=ranking_probe(gt, inputs['coverage1800'], inputs['seed0-affine'], observed['coverage1800'],
                                       ('cross_model_iou', 'short_side', 'oracle_iou')),
        ranking_replay={name: ranking_probe(gt, inputs[name], None, observed[name], ('short_side', 'oracle_iou'))
                        for name in ('uniform1800', 'seed0-affine', 'seed1-affine')}))


if __name__ == '__main__':
    main()
