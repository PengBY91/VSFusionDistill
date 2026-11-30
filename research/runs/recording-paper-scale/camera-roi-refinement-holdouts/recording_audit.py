"""Join recorded metrics to published capture conditions by recording ID."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[3]
MATCHED = ROOT / 'runs/recording-paper-scale/camera-first-paired-matched'
FULL = ROOT / 'runs/recording-repartition-5890/evaluation/test-teacher'


def read_pose(notes):
    parsed = [re.search(rf'\b{field}:\s*(-?\d+)', notes, re.I) for field in ('z', 'tilt', 'roll')]
    return [int(value[1]) for value in parsed] if all(parsed) else None


def main():
    inputs = {}

    def read(path):
        raw = path.read_bytes()
        inputs[path.relative_to(ROOT).as_posix()] = sha256(raw).hexdigest()
        return json.loads(raw)

    manifest = read(ROOT / 'DataSet/reviews/camera-first-paired-matched/manifest.json')
    recordings = read(ROOT / 'DataSet/paired_scene_coverage_compact/recording-repartition/recordings.json')
    condition_path = ROOT / 'related_work/uxo/sd-fhd-trace/matches.csv'
    inputs[condition_path.relative_to(ROOT).as_posix()] = sha256(condition_path.read_bytes()).hexdigest()
    with condition_path.open(encoding='utf-8', newline='') as handle:
        conditions = {Path(row['aris_file']).name: row['notes'] for row in csv.DictReader(handle)}
    poses = {key: read_pose(value) for key, value in conditions.items()}
    development = {}
    for key, value in recordings.items():
        if value['role'] in ('train', 'val') and not value['original_research_held_out'] and not value['source_inferred']:
            development[key] = value
    val = read(MATCHED / 'monitor_val_actual_raw_epoch050/metrics.json')
    test = read(MATCHED / 'test973/metrics.json')
    full = read(FULL / 'metrics.json')
    assert test['per_recording'].keys() == full['per_recording'].keys()
    train = [r for group in manifest['recordings'].values() for r in group['train']]
    result = {}
    for key, rows in (('Val600', val['per_recording']), ('Test973_archived', test['per_recording'])):
        result[key] = {}
        for name, scored in sorted(rows.items()):
            original = recordings[name]
            pose = poses.get(name)
            scene = original['scene']
            same_scene = [r for r in train if r['scene'] == scene]
            same_pose = [r for r in same_scene if r['pose'] == pose]
            details = {'scene': scene, 'pose': pose, 'source': original['source_group'],
                       'original_research_held_out_recording': original['original_research_held_out'],
                       'images': scored['images'], 'train_same_scene_frames': sum(r['frames'] for r in same_scene),
                       'train_exact_pose_frames': sum(r['frames'] for r in same_pose),
                       'matched1800_metrics': scored['metrics']}
            if key == 'Test973_archived':
                assert full['per_recording'][name]['images'] == scored['images']
                details['non_test_same_scene_recordings'] = [
                    rec for rec, metadata in sorted(development.items()) if metadata['scene'] == scene]
                details['non_test_exact_pose_recordings'] = (
                    [rec for rec in details['non_test_same_scene_recordings'] if poses.get(rec) == pose]
                    if pose is not None else None)
                details['full3872_metrics'] = full['per_recording'][name]['metrics']
            result[key][name] = details
    result['inputs'] = inputs
    result['scope'] = 'published recording metadata and archived metric summaries; no per-frame Test access'
    with Path(__file__).with_name('recording-audit.json').open('w', encoding='utf-8') as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write('\n')


if __name__ == '__main__':
    main()
