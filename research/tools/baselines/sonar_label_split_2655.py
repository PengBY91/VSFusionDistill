"""Freeze a recording-level labeled/unlabeled split of Train2655 for label-scarce sonar KD.

Labeled (L): a fixed number of recordings per class keep their sonar boxes.
Unlabeled (U): every other Train2655 recording keeps only its paired camera image for KD;
its sonar boxes stay in the files for audit but never enter a training loss.
The shuffled-camera control maps each U sample to a camera image of a different recording.
"""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import blake2b
import json
from pathlib import Path

PER_CLASS = 4
SEED = 0


def rank(tag, seed, key):
    return blake2b(f'{tag}:{seed}:{key}'.encode(), digest_size=8).hexdigest()


def choose_labeled(pairs, per_class=PER_CLASS, seed=SEED):
    """Recordings kept labeled: the first `per_class` of each class by a fixed hash order."""
    by_class = defaultdict(set)
    for pair in pairs:
        by_class[pair['category_id']].add(pair['recording'])
    for recordings in by_class.values():
        assert len(recordings) > per_class, 'every class needs unlabeled recordings too'
    return {rec for cls in sorted(by_class)
            for rec in sorted(by_class[cls], key=lambda r: rank('label-split', seed, r))[:per_class]}


def camera_shuffle(pairs, unlabeled, seed=SEED):
    """Map each U sample to the camera of a U sample from another recording (a derangement)."""
    recording = {p['sample']: p['recording'] for p in pairs}
    groups = defaultdict(list)
    for sample in unlabeled:
        groups[recording[sample]].append(sample)
    # recordings in hash order (mixes classes), samples contiguous per recording; a shift by the
    # largest recording never lands inside the same recording when it is at most half the pool
    order = [s for rec in sorted(groups, key=lambda r: rank('camera-shuffle-recording', seed, r))
             for s in sorted(groups[rec], key=lambda s: rank('camera-shuffle', seed, s))]
    n, shift = len(order), max(map(len, groups.values()))
    assert 2 * shift <= n, 'one recording dominates the unlabeled pool'
    mapping = {order[i]: order[(i + shift) % n] for i in range(n)}
    assert all(recording[a] != recording[b] for a, b in mapping.items())
    assert sorted(mapping.values()) == sorted(order)
    return mapping


def build(pairs, per_class=PER_CLASS, seed=SEED):
    train = [p for p in pairs if p['role'] == 'train']
    assert len({p['sample'] for p in train}) == len(train)
    labeled_recordings = choose_labeled(train, per_class, seed)
    labeled = [p['sample'] for p in train if p['recording'] in labeled_recordings]
    unlabeled = [p['sample'] for p in train if p['recording'] not in labeled_recordings]
    shuffle = camera_shuffle(train, unlabeled, seed)
    category = {p['sample']: p['category_id'] for p in train}
    counts = {'labeled': len(labeled), 'unlabeled': len(unlabeled)}
    per_class_counts = {str(c): {'labeled': sum(category[s] == c for s in labeled),
                                 'unlabeled': sum(category[s] == c for s in unlabeled)}
                        for c in sorted(set(category.values()))}
    return dict(per_class=per_class, seed=seed, labeled_recordings=sorted(labeled_recordings),
                labeled=labeled, unlabeled=unlabeled, shuffled_camera=shuffle, counts=counts,
                per_class_counts=per_class_counts,
                shuffled_same_class=sum(category[a] == category[b] for a, b in shuffle.items()))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--pairs', type=Path, required=True, help='recording-pairs-6-2-2/pairs.jsonl')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists(), 'split files are frozen; write a new path'
    with args.pairs.open(encoding='utf-8') as stream:
        pairs = [json.loads(line) for line in stream]
    split = build(pairs)
    from prepare_scene_baselines import sha

    split['pairs_sha256'] = sha(args.pairs)
    args.output.write_text(json.dumps(split, indent=1) + '\n', encoding='utf-8')
    print(json.dumps({k: split[k] for k in ('labeled_recordings', 'counts', 'per_class_counts',
                                             'shuffled_same_class')}, indent=1))


if __name__ == '__main__':
    main()
