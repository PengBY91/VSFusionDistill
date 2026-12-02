"""Recompute the unweighted KD terms from B's stored 32-pair traces."""
import math
from pathlib import Path
from statistics import mean

from train_diagnose import read, sha, write


def log_softmax(logits):
    scaled = [logit / 2 for logit in logits]
    pivot = max(scaled)
    log_z = pivot + math.log(sum(math.exp(value - pivot) for value in scaled))
    return [value - log_z for value in scaled]


def main():
    here = Path(__file__).resolve().parent
    traces = {}
    identity = None
    for path in sorted(here.glob('repartition-rank-epoch*.json')):
        trace = read(path)
        rows = trace['rows']
        pairs = [(r['camera']['sample_id'], r['sonar']['sample_id']) for r in rows]
        assert trace['count'] == len(pairs) == 32 and all(a == b for a, b in pairs)
        identity = identity or pairs
        assert pairs == identity
        mse = []
        kl = []
        for row in rows:
            teacher, student = row['camera'], row['sonar']
            mse.append((teacher['objectness'] - student['objectness']) ** 2)
            teacher_log = log_softmax(teacher['class_logits'])
            student_log = log_softmax(student['class_logits'])
            kl.append(sum(math.exp(p) * (p - q) for p, q in zip(teacher_log, student_log)))
        traces[path.name] = dict(sha256=sha(path), hits=trace['hits'],
                                 objectness_mse=mean(mse), class_kl_T2=mean(kl))
    assert len(traces) == 4
    write(here / 'early-rank-summary.json', traces)


if __name__ == '__main__':
    main()
