"""Read the Train2655 queue and its Val885 results without accessing training inputs."""

import json
from pathlib import Path
import sys


GROUPS = ('a', 'b', 'c', 'c-views', 'f', 'f-views',
          'a-flip', 'b-flip', 'c-flip', 'c-views-flip', 'f-flip', 'f-views-flip')
METRICS = ('mAP', 'AP50', 'AP75')


def read(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def summarize_group(train, name, phase):
    status = read(train / 'status.json')
    updates = status.get('updates')
    state = status.get('status') if phase == 'training' and status else phase
    complete = state == 'completed' and (updates, status.get('completed_epochs')) == (16600, 50)
    if state == 'completed' and not complete:
        state = 'unverified'
    latest = None
    for epoch in (50, 40, 30, 20, 10):
        metrics = read(train / f'monitor_val_actual_raw_epoch{epoch:03d}/metrics.json')
        counts = metrics.get('counts', {})
        scores = metrics.get('pooled', {})
        if counts.get('images') == counts.get('gt') == 885 and all(key in scores for key in METRICS):
            latest = dict(epoch=epoch, scores={key:scores[key] for key in METRICS})
            break
    finished_scores = (latest['scores'] if complete and latest and latest['epoch'] == 50
                       and all(status.get('val_pooled', {}).get(key) == latest['scores'][key] for key in METRICS) else None)
    epoch = min(50, updates // 332 + 1) if updates is not None else None
    return dict(name=name, state=state, updates=updates, epoch=epoch, latest=latest, final=finished_scores)


def collect(queue, tc, ab):
    state = read(queue / 'queue-status.json')
    if not state:
        return {}
    seeds = {}
    for seed in (0, 1):
        wave = state.get(f'seed{seed}', {})
        groups = {name:summarize_group(queue / f'seed-{seed}' / name / 'train', name, wave[name])
                  for name in GROUPS if name in wave}
        if seed == 0:
            original = {name:summarize_group(base / name / 'train', name, 'completed')
                        for name, base in (('a', ab), ('b', ab), ('c', tc))}
            groups = {**original, **groups}
        for name, group in groups.items():
            group['sonar_mirror'] = name.endswith('-flip')
            group['deltas'] = {}
            ref = 'a-flip' if group['sonar_mirror'] else 'a'
            baseline = groups.get(ref, {}).get('final')
            if name != ref and group['final'] is not None and baseline is not None:
                group['deltas'][ref] = {k:group['final'][k]-baseline[k] for k in METRICS}
        if groups:
            seeds[str(seed)] = list(groups.values())
    teacher = read(queue / 'fusion-teacher/summary.json')
    paired = read(queue / 'paired-score-fusion/summary.json').get('groups', {})
    score_fusion = {name:{case:row.get(case, {}).get('mAP') for case in ('original', 'paired', 'permuted')}
                    for name, row in paired.items() if name in ('a', 'b', 'c')}
    return dict(state=state['status'], phase=state['phase'], seeds=seeds,
                fusion_teacher=dict(state=state.get('fusion_teacher'), scores=teacher.get('val885', {})),
                score_fusion=score_fusion,
                seed0_completed=sum(phase=='completed' for phase in state.get('seed0', {}).values()),
                seed0_total=len(state.get('seed0', {})))


if __name__ == '__main__':
    print(json.dumps(collect(*(Path(path) for path in sys.argv[1:]))))
