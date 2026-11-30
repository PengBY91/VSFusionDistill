"""Freeze the equal-budget, fewer-recording arm using known capture metadata."""
from collections import Counter, defaultdict
import csv
from pathlib import Path
import re

from prepare_camera_coverage_contrast import ROOT, OUT, dump, evenly, read, sha
from prepare_camera_frame_spacing import by_recording, freeze_arm, gap_stats, verified_input


def main():
    base, rows = verified_input(OUT / 'b-coverage/data')
    pool_manifest, all_rows = verified_input(OUT / 'd-coverage-frames/data')
    sparse, pool = by_recording(rows), by_recording(all_rows)
    assert sparse.keys() == pool.keys() and len(sparse) == 28
    assert base['source_freeze_sha256'] == pool_manifest['source_freeze_sha256']
    inventory_path = ROOT / 'DataSet/paired_scene_coverage_compact/recording-repartition/recordings.json'
    poses_path = ROOT / 'related_work/uxo/sd-fhd-trace/matches.csv'
    inventory = read(inventory_path)
    conditions = {}
    with poses_path.open(encoding='utf-8', newline='') as handle:
        for row in csv.DictReader(handle):
            rec = Path(row['aris_file']).name
            if rec not in sparse:
                continue
            pose = [re.search(rf'\b{key}:\s*(-?\d+)', row['notes'], re.I) for key in ('z', 'tilt', 'roll')]
            if all(pose):
                conditions[rec] = (inventory[rec]['scene'], *(int(field[1]) for field in pose))

    groups = defaultdict(list)
    for rec, cond in conditions.items():
        if sparse[rec][0]['labels_camera'] == [2]:
            groups[cond].append(rec)
    eligible = []
    for condition, recs in groups.items():
        if len(recs) != 2 or min(len(sparse[rec]) for rec in recs) < 30:
            continue
        if any(inventory[rec]['role'] != 'train' or inventory[rec]['source_inferred']
               or inventory[rec]['original_research_held_out'] for rec in recs):
            continue
        retained, removed = sorted(recs, key=lambda rec: (-len(pool[rec]), rec))
        total = len(sparse[retained]) + len(sparse[removed])
        if len(pool[retained]) >= total:
            eligible.append((len(sparse[removed]), condition, retained, removed, total))
    chosen = sorted(eligible, key=lambda row: (-row[0], row[1]))[:2]
    assert len(chosen) == 2
    few = dict(sparse)
    substitutions = []
    for _, condition, retained, removed, total in chosen:
        few[retained] = evenly(sorted(pool[retained], key=lambda r: r['sample_id']), total)
        del few[removed]
        substitutions.append({'condition': condition, 'retained': retained, 'removed': removed, 'frames': total,
                              'many_gap': gap_stats(sparse[retained] + sparse[removed]),
                              'fewer_gap': gap_stats(few[retained])})
    assert len(few) == 26

    def group_counts(by_rec):
        counts = Counter()
        for rec, entries in by_rec.items():
            counts[conditions.get(rec, (rec,))] += len(entries)
        return counts

    assert group_counts(few) == group_counts(sparse)
    out = OUT / 'recording-coverage-budget'
    candidate = [row for entries in few.values() for row in entries]
    freeze = freeze_arm(out / 'fewer', base, rows, candidate, 'fewer_recordings_at_fixed_condition_budget')
    dump(out / 'sampling.json', {**freeze, 'inputs_sha256': {p.name: sha(p) for p in (poses_path, inventory_path)},
                                'substitutions': substitutions})
    print(substitutions)


if __name__ == '__main__':
    main()
