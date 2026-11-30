"""Freeze a common recording sequence for two sonar annotation budgets."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import gzip
import json
from pathlib import Path
import random


BATCH_SIZE = 8
UPDATES_PER_EPOCH = 225
EPOCHS = 50
MILESTONES = (10, 20, 50)


def read(path):
    return json.loads(path.read_bytes())


def split_rows(rows, side):
    return {r['sample_id']: (r['recording'], r[f'labels_{side}'][0]) for r in rows}


def prepare(data, manifest_path, seed, output):
    manifest = read(manifest_path)
    paths = {**manifest['files'], **manifest['sonar_files']}
    assert all(sha256((data / p).read_bytes()).hexdigest() == value for p, value in paths.items())
    sonar = read(data / 'sonar-train-dataset.json')
    camera = read(data / 'camera-train-dataset.json')
    assert len(sonar) == len(camera) == 3872 and all(r['role'] == 'train' for r in sonar+camera)
    by_sample = split_rows(sonar, 'sonar')
    assert by_sample == split_rows(camera, 'camera')
    selected = set(manifest['candidates']['uniform']['sample_ids'])
    assert len(selected) == 1800 and selected < by_sample.keys()
    pools, quotas = {}, {}
    for budget in (1800, 3872):
        member = [r['sample_id'] for r in sonar if budget == 3872 or r['sample_id'] in selected]
        by_recording = defaultdict(list)
        for i, sample in enumerate(member):
            by_recording[by_sample[sample][0]].append(i)
        pools[str(budget)] = dict(sample_ids=member, indices=by_recording, epochs=[])
        quotas[str(budget)] = dict(Counter(by_sample[s][0] for s in member))
    assert len(quotas['1800']) == len(quotas['3872']) == 34
    assert Counter(by_sample[s][1] for s in selected) == {0: 600, 1: 600, 2: 600}

    def cycle_indices(indices, rng):
        while True:
            order = list(indices)
            rng.shuffle(order)
            yield from order

    slots = [rec for rec, count in sorted(quotas['1800'].items()) for _ in range(count)]
    assert len(slots) == BATCH_SIZE * UPDATES_PER_EPOCH
    ordering = random.Random(seed)
    streams = {size: {rec: cycle_indices(indices, random.Random(f'{seed}/{size}/{rec}'))
                      for rec, indices in pool['indices'].items()} for size, pool in pools.items()}
    timeline = []
    for epoch in range(EPOCHS):
        order = list(slots)
        ordering.shuffle(order)
        timeline.append(order)
        for size, pool in pools.items():
            indices = [next(streams[size][rec]) for rec in order]
            actual = [by_sample[pool['sample_ids'][i]][0] for i in indices]
            assert actual == order
            if size == '1800':
                assert len(set(indices)) == 1800
            pool['epochs'].append(indices)
    for size, pool in pools.items():
        assert len({i for epoch in pool['epochs'] for i in epoch}) == int(size)
        del pool['indices']
    payload = dict(seed=seed, source_freeze_sha256=manifest['source_freeze_sha256'],
                   input_files_sha256=paths, batch_size=BATCH_SIZE, steps_per_epoch=UPDATES_PER_EPOCH,
                   epochs=EPOCHS, milestones=MILESTONES, budgets=pools, recording_quotas=quotas,
                   first_covered_epoch={size: next(epoch+1 for epoch in range(EPOCHS)
                       if len({i for indices in pool['epochs'][:epoch+1] for i in indices}) == int(size))
                       for size, pool in pools.items()},
                   shared_recording_schedule_sha256=sha256(json.dumps(timeline).encode()).hexdigest())
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as stream:
        stream.write(gzip.compress(json.dumps(payload).encode(), mtime=0))
    print(json.dumps({k: payload[k] for k in ('first_covered_epoch', 'shared_recording_schedule_sha256')}))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('uniform_manifest', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    prepare(args.data, args.uniform_manifest, args.seed, args.output)
