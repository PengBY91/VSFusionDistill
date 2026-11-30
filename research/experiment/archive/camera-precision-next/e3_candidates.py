"""Audit the existing parent and freeze two three-class panels for a candidate parent."""

from collections import Counter, defaultdict
import csv
from itertools import combinations

from inputs import FROZEN, OUTPUT, ROOT, digest, dump, load_frames, read


PANELS = {
    'p1': [('175905', '180506', '181139'), ('104749', '105230', '103140'), ('122855', '123500', '124440')],
    'p2': [('180722', '181139', '175905'), ('105230', '103140', '104749'), ('124440', '123500', '122855')],
}
# Each tuple is (main support, additional support, query).
MAX_FRAMES = 539


def uniform(rows, n):
    assert 0 < n <= len(rows)
    return [rows[(2 * i + 1) * len(rows) // (2 * n)] for i in range(n)]


def time_sample(rows, n):
    selected = []
    for third in range(3):
        segment = rows[len(rows)*third//3:len(rows)*(third+1)//3]
        count = n*(third+1)//3 - n*third//3
        selected += uniform(segment, count)
    return selected


def main():
    manifest_path = ROOT / 'DataSet/reviews/recording-paper-scale/manifest.json'
    manifest = read(manifest_path)
    old_parent = manifest['candidates']['quality-coverage']
    old_ids = set(old_parent['sample_ids'])
    recordings_path = FROZEN / 'recordings.json'
    verification_path = FROZEN / 'verification.json'
    recordings = read(recordings_path)
    repeats = read(verification_path)['repeated_or_duplicate_recording_links']
    source_path = ROOT / 'related_work/uxo/sd-fhd-trace/matches.csv'
    with source_path.open(encoding='utf-8', newline='') as source:
        clips = {row['aris_file'].split('/')[-1]: row['gopro_file'] for row in csv.DictReader(source)}
    rows = load_frames('train')
    by_recording = defaultdict(list)
    for row in sorted(rows, key=lambda r: r['sample']):
        by_recording[row['recording']].append(row)
    full_rec = {r[-6:]: r for r in by_recording}
    audit = {}
    for name, parent in manifest['candidates'].items():
        kept = [r for r in by_recording if r not in parent['per_recording']]
        future, excluded = defaultdict(list), []
        for r in sorted(kept):
            rec = recordings[r]
            if rec['original_research_held_out'] or rec['source_inferred']:
                excluded.append(r)
            else:
                future[rec['scene']].append(dict(recording=r, frames=len(by_recording[r])))
        audit[name] = dict(eligible_by_scene=future, out_of_scope_or_inferred=excluded)

    removed_rec = full_rec['103140']
    parent_rows = []
    for cat in (1, 2, 3):
        included = [r for r in rows if r['sample'] in old_ids and r['recording'] != removed_rec
                    and r['annotation']['category_id'] == cat]
        if cat == 2:
            # Keep the same background recording set apart from the reserved recording.
            kept_recs = {r['recording'] for r in included}
            included += [r for r in rows if r['recording'] in kept_recs and r['sample'] not in old_ids]
            assert len(included) == MAX_FRAMES
        else:
            by_rec = defaultdict(list)
            for r in sorted(included, key=lambda row: row['sample']):
                by_rec[r['recording']].append(r)
            # Largest remainder keeps the prior per-recording proportions.
            quotas = {rec: len(member) * MAX_FRAMES // 600 for rec, member in by_rec.items()}
            priority = sorted(by_rec, key=lambda rec: (-(len(by_rec[rec]) * MAX_FRAMES % 600), rec))
            for rec in priority[:MAX_FRAMES - sum(quotas.values())]:
                quotas[rec] += 1
            included = [r for rec, member in by_rec.items() for r in uniform(member, quotas[rec])]
        parent_rows.extend(included)
    assert len({r['sample'] for r in parent_rows}) == 3 * MAX_FRAMES
    parent_recs = {r['recording'] for r in parent_rows}
    all_parent = [r for r in rows if r['recording'] in parent_recs]

    def gap(a, b):
        first, second = sorted((recordings[a]['frame_time_us'], recordings[b]['frame_time_us']))
        return (second[0] - first[1]) / 1e6

    def fingerprints(members, mode):
        return {r[mode] for r in members}

    panels = {}
    for name, selections in PANELS.items():
        members = defaultdict(list)
        groups = []
        for cat, selection in enumerate(selections, 1):
            main_rec, additional_rec, query_rec = [full_rec[r] for r in selection]
            new_recs = (main_rec, additional_rec, query_rec)
            assert not set(new_recs) & parent_recs
            assert len({recordings[r]['scene'] for r in new_recs}) == 1
            assert len({clips[r] for r in new_recs}) == 3
            assert not {clips[r] for r in new_recs} & {clips[r] for r in parent_recs if r in clips}
            assert all(not recordings[r]['original_research_held_out'] and not recordings[r]['source_inferred'] for r in new_recs)
            assert all(row['annotation']['category_id'] == cat for r in new_recs for row in by_recording[r])
            assert not any(a in new_recs and b in set(new_recs) | parent_recs or
                           b in new_recs and a in set(new_recs) | parent_recs for a, b in repeats)
            gaps = {f'{a}/{b}': gap(a, b) for a, b in combinations(new_recs, 2)}
            assert min(gaps.values()) > 0
            parent_gaps = [gap(a, b) for a in new_recs for b in parent_recs
                           if recordings[a]['source_group'] == recordings[b]['source_group']]
            assert min(parent_gaps) > 0
            main, additional, query = [by_recording[r] for r in new_recs]
            main24, additional24 = time_sample(main, 24), time_sample(additional, 24)
            members['few_recordings_72'] += main24
            members['more_recordings_72'] += time_sample(main24, 12) + time_sample(additional24, 12)
            members['more_frames_144'] += main24 + additional24
            members['query_96'] += time_sample(query, 32)
            role_frames = [
                [r for r in all_parent if r['annotation']['category_id'] == cat], main, additional, query,
            ]
            for a, b in combinations(role_frames, 2):
                for mode in ('camera_pixel_sha256', 'sonar_pixel_sha256', 'camera_file_sha256', 'sonar_file_sha256'):
                    assert not fingerprints(a, mode) & fingerprints(b, mode)
            groups.append(dict(category_id=cat, recordings=[
                dict(role=role, recording=r, scene=recordings[r]['scene'], available=len(by_recording[r]),
                     gopro_source=recordings[r]['source_group'], published_clip=clips[r],
                     aris_time_us=recordings[r]['frame_time_us'])
                for role, r in zip(('main_support', 'additional_support', 'query'), new_recs)],
                pairwise_aris_gaps_seconds=gaps, minimum_same_source_aris_gap_to_parent_seconds=min(parent_gaps)))
        ids = {k: [r['sample'] for r in v] for k, v in members.items()}
        assert {k: len(set(v)) for k, v in ids.items()} == dict(
            few_recordings_72=72, more_recordings_72=72, more_frames_144=144, query_96=96)
        assert set(ids['more_recordings_72']) < set(ids['more_frames_144'])
        assert not set(ids['query_96']) & (set(ids['more_frames_144']) | {r['sample'] for r in parent_rows})
        panels[name] = dict(recordings=groups, samples=ids)
    candidate_ids = {r['sample'] for r in parent_rows}
    dump(OUTPUT / 'E3-candidates.json', dict(
        eligibility_with_existing_parents=audit,
        source_sha256={p.relative_to(ROOT).as_posix(): digest(p)
                       for p in (manifest_path, source_path, recordings_path, verification_path)},
        candidate_parent=dict(status='untrained', base='quality-coverage', removed_recording=removed_rec,
            per_class=MAX_FRAMES, recordings=Counter(r['recording'] for r in parent_rows),
            sample_ids=sorted(candidate_ids), newly_added=sorted(candidate_ids - old_ids),
            removed=sorted(old_ids - candidate_ids)),
        panels=panels))


if __name__ == '__main__':
    main()
