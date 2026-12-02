"""Score the locked Train2655 student roster with the original Test885 evaluator."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import redirect_stdout
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    digest = sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def verify(root, key, row, freeze):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    original = Path(freeze['previous_test'])
    directory = original / row['name'] if row['reused'] else root / key
    receipt = read(directory / 'completion.json')
    for field, tag in (('test_ledger_sha256', 'staged_ledger_sha256'), ('test_gt_sha256', 'staged_gt_sha256'),
                       ('source_freeze_sha256', 'source_freeze_sha256'), ('evaluator_sha256', 'evaluator_sha256')):
        assert receipt[field] == freeze['original_freeze'][tag], (key, field)
    expected_protocol = freeze['original_freeze']['protocol_sha256'] if row['reused'] else freeze['plan_sha256']
    assert receipt['protocol_sha256'] == expected_protocol
    assert receipt['train'] == row['train']
    assert receipt['weights'] == row['files']
    assert receipt['weight_identity']['kind'] == 'raw' and receipt['weight_identity']['epoch'] == 50
    assert receipt['weight_identity']['verified_against_live_models']
    assert receipt['gpu'] == 'NVIDIA GeForce RTX 5090 D v2'
    assert receipt['test_count']['images'] == receipt['test_count']['gt'] == 885
    max_val_delta = max(map(abs, receipt['val_pooled_deltas'].values()))
    assert max_val_delta < .001
    for name in ('metrics', 'predictions'):
        assert sha(directory / f'{name}.json') == receipt[f'{name}_sha256'], (key, name)
    scores = read(directory / 'metrics.json')
    predictions = read(directory / 'predictions.json')
    assert scores['counts'] == receipt['test_count']
    assert len(predictions) == scores['counts']['predictions']
    fields = list(scores['pooled'])
    with redirect_stdout(StringIO()):
        gt = COCO(str(original / 'data/sonar-test-coco.json'))
        assert len(gt.imgs) == len(gt.anns) == 885
        assert len({row['recording'] for row in gt.imgs.values()}) == 13
        assert {p['image_id'] for p in predictions} <= gt.imgs.keys()
        assert {p['category_id'] for p in predictions} <= gt.cats.keys()
        dt = gt.loadRes(deepcopy(predictions))

        def score(categories=None):
            metric = COCOeval(gt, dt, 'bbox')
            if categories:
                metric.params.catIds = categories
            metric.evaluate()
            metric.accumulate()
            metric.summarize()
            return dict(zip(fields, map(float, metric.stats), strict=True))

        assert score() == scores['pooled']
        assert {cat['name']: score([cat_id]) for cat_id, cat in gt.cats.items()} == scores['per_class']
    return dict(reused=row['reused'], test=scores['pooled'], val=row['val'], counts=scores['counts'],
                per_class=scores['per_class'], raw_sha256=row['files']['raw_epoch_50.pth'],
                max_val_delta=max_val_delta, metrics_sha256=receipt['metrics_sha256'],
                predictions_sha256=receipt['predictions_sha256'], independent_replay=True)


def run(root):
    freeze = read(root / 'freeze.json')
    original = Path(freeze['previous_test'])
    for path, tag in ((original / 'evaluate.py', 'evaluator_sha256'), (original / 'protocol.md', 'protocol_sha256'),
                      (original / 'data/files-sha256.json', 'staged_ledger_sha256'),
                      (original / 'data/sonar-test-coco.json', 'staged_gt_sha256')):
        assert sha(path) == freeze['original_freeze'][tag]
    assert sha(root / 'protocol.md') == freeze['plan_sha256']
    state = dict(status='running', groups={key: 'pending' for key in freeze['groups']}, errors={})

    def save():
        state['timestamp_utc'] = datetime.now(timezone.utc).isoformat()
        temporary = root / 'status.tmp'
        temporary.write_text(json.dumps(state, indent=2) + '\n')
        temporary.replace(root / 'status.json')

    def infer(key, row):
        if row['reused']:
            return
        output = root / key
        if (output / 'completion.json').exists():
            return
        assert not output.exists(), f'Review partial run {output}'
        train = Path(row['train'])
        current = read(train / 'status.json')
        assert (current['raw_sha256'], current['checkpoint_sha256']) == (
            row['files']['raw_epoch_50.pth'], row['files']['epoch_50.pth'])
        assert sha(train / 'resolved_config.py') == row['files']['resolved_config.py']
        command = [sys.executable, '-B', '-u', str(original / 'evaluate.py'),
                   '--train', str(train), '--val-root', freeze['val_root'], '--test-root', str(original / 'data'),
                   '--repo', freeze['repo'], '--output', str(output), '--protocol', str(root / 'protocol.md')]
        output.parent.mkdir(exist_ok=True)
        with output.with_suffix('.log').open('a') as stream:
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
        assert (output / 'completion.json').exists()

    results = {}
    save()
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {pool.submit(infer, key, row): key for key, row in freeze['groups'].items()}
        for job in as_completed(jobs):
            key = jobs[job]
            try:
                job.result()
                state['groups'][key] = 'scored'
            except Exception as exc:
                state['groups'][key] = 'failed'
                state['errors'][key] = repr(exc)
            save()
    for key, row in freeze['groups'].items():
        if state['groups'][key] != 'scored':
            continue
        try:
            results[key] = verify(root, key, row, freeze)
            state['groups'][key] = 'verified'
        except Exception as exc:
            state['groups'][key] = 'failed'
            state['errors'][key] = repr(exc)
        save()
    (root / 'verified.json').write_text(json.dumps(dict(freeze_sha256=sha(root / 'freeze.json'), results=results), indent=2) + '\n')
    state['status'] = 'failed' if state['errors'] else 'completed'
    save()
    assert not state['errors'], state['errors']


if __name__ == '__main__':
    run(Path(sys.argv[1]).resolve())
