"""Freeze half of Train by sampling evenly within each recording."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys


def prepare(run):
    data = run / 'data'
    input_names = ('sonar-train-dataset.json', 'camera-train-dataset.json')
    raw = {name: (data / name).read_bytes() for name in input_names}
    sonar, camera = (json.loads(raw[name]) for name in input_names)
    freeze = json.loads((data / 'dataset-freeze.json').read_bytes())
    hashes = {name: hashlib.sha256(content).hexdigest() for name, content in raw.items()}
    ledger = json.loads((data / 'files-sha256.json').read_bytes())
    assert all(ledger[name] == digest for name, digest in hashes.items())
    assert len(sonar) == len(camera) == freeze['counts']['train'] == 3872
    sonar_class = {row['sample_id']: (row['recording'], row['labels_sonar'][0]) for row in sonar}
    camera_class = {row['sample_id']: (row['recording'], row['labels_camera'][0]) for row in camera}
    assert len(sonar_class) == 3872 and sonar_class == camera_class
    assert all(row['role'] == 'train' for row in sonar + camera)

    groups = defaultdict(list)
    for sample, (recording, _) in sonar_class.items():
        groups[recording].append(sample)
    assert len(groups) == 34
    quota = {recording: len(samples) // 2 for recording, samples in groups.items()}
    remainder = 1936 - sum(quota.values())
    for recording in sorted(key for key, ids in groups.items() if len(ids) % 2)[:remainder]:
        quota[recording] += 1
    picked = set()
    for recording, ids in sorted(groups.items()):
        ids.sort(key=lambda sample: int(sample.rsplit('_', 1)[1]))
        count = quota[recording]
        assert count > 0
        picked.update(ids[(2 * i + 1) * len(ids) // (2 * count)] for i in range(count))
    assert len(picked) == 1936
    previous = json.loads((run / 'resume-ab/val-report.json').read_bytes())['status']
    contract = json.loads((run / 'early-ab/a/training-contract.json').read_bytes())
    assert all(row['source_freeze_sha256'] == freeze['source_freeze_sha256'] for row in previous.values())
    selected = [row['sample_id'] for row in sonar if row['sample_id'] in picked]
    manifest = dict(
        source_freeze_sha256=freeze['source_freeze_sha256'], files=hashes, sample_ids=selected,
        initial_student_sha256=contract['initial_student_sha256'],
        teacher_sha256=previous['b']['teacher_sha256'],
        per_recording={key: dict(full=len(groups[key]), half=quota[key]) for key in sorted(groups)},
        full_per_class=Counter(label for _, label in sonar_class.values()),
        half_per_class=Counter(sonar_class[sample][1] for sample in selected),
    )
    destination = run / 'half-ab'
    destination.mkdir(exist_ok=True)
    with (destination / 'train1936.json').open('x', encoding='utf-8', newline='\n') as output:
        json.dump(manifest, output, indent=2)
        output.write('\n')
    print(manifest['half_per_class'])


if __name__ == '__main__':
    prepare(Path(sys.argv[1]))
