"""Comparable metrics from the recent runs' saved result files."""
from pathlib import Path

from monitor import read_json

PAPER_SCALE = Path('recording-paper-scale')
BUDGET = Path('recording-repartition-5890/sonar-label-budget')
FINAL = Path('monitor_val_actual_raw_epoch050/metrics.json')


def recent_comparisons(workflow):
    root = Path(workflow)
    runs = root / 'runs'

    def metrics(path):
        return (read_json(runs / path, {}) or {}).get('pooled', {})

    blocks = []

    def add(title, columns, rows, note):
        rows = [row for row in rows if any(isinstance(value, float) for value in row)]
        if rows:
            blocks.append(dict(title=title, columns=columns, rows=rows, note=note))

    test_fields = ('mAP', 'AP50', 'AP75', 'AR1', 'AR10', 'AR100')
    test_rows = []
    for title, directory in (
        ('同卡 A · 纯声呐', 'cmold-topk-4787/a-sonar'),
        ('同卡 B · CMOLD 多候选', 'cmold-topk-4787/b-cmold'),
        ('历史纯声呐', 'sonar_s_baseline_4787'),
        ('历史 Top-1 KD · 清晰相机', 'kd-clear'),
        ('历史 Top-1 KD · 模糊相机', 'kd-camera-blur'),
    ):
        test = Path(directory) / 'test608'
        proof = read_json(runs / test / 'completion-verification.json', {}) or {}
        if proof.get('images_evaluated') == 608:
            reading = metrics(test / 'metrics.json')
            test_rows.append([title, *(reading.get(k) for k in test_fields)])
    if len(test_rows) == 5:
        add('CMOLD 多候选与历史 KD · Test608',
            ['训练组', 'mAP@[.5:.95]', 'AP50', 'AP75', 'AR@1', 'AR@10', 'AR@100'],
            test_rows, '同一 Test608，均使用第 50 轮 actual raw。历史纯声呐和清晰相机 Top-1 在不同 GPU 上训练。')

    coverage = PAPER_SCALE / 'camera-coverage-controlled'
    matched = PAPER_SCALE / 'camera-first-paired-matched'
    snapshot = (read_json(root / 'dashboard/recent-camera-coverage.json', {}) or {}).get('arms', {})
    rows = [['A · 原教师', '20 / 1,800', 11250,
             metrics(coverage / 'a-matched/dev-d622-oracle/metrics.json').get('mAP'),
             metrics(matched / 'test973/metrics.json').get('mAP')]]
    for name, label, data in (
        ('b-coverage', 'B · 扩录音', '28 / 1,800'),
        ('c-frames', 'C · 加帧', '20 / 2,501'),
        ('d-coverage-frames', 'D · 扩录音并加帧', '28 / 3,085'),
    ):
        saved = snapshot.get(name, {})
        if saved.get('status') == 'completed':
            reports = saved['reports']
            rows.append([label, data, saved['updates'], reports['dev-d622']['mAP'],
                         reports['test973']['mAP']])
    add('相机教师 · 录音覆盖和帧数', ['训练组', '录音数 / 配对数', '步数', 'D622 mAP', 'Test973 mAP'],
        rows, '同一冻结 D622 和 Test973 的第 50 轮相机结果。Test973 为同场次录音留出。')

    rows = []
    for method, split, path in (
        ('整录音留出', '原 Val600', PAPER_SCALE / 'camera-first-paired-1800' / FINAL),
        ('同录音分时段', '分时段 Val600', PAPER_SCALE / 'camera-first-paired-temporal/train' / FINAL),
        ('整录音留出', '共同 Val600', matched / 'common-val-parent' / FINAL),
        ('最大条件支持', '共同 Val600', matched / FINAL),
        ('同录音换入 300 对', '共同 Val600', PAPER_SCALE / 'camera-first-paired-reextracted' / FINAL),
    ):
        reading = metrics(path)
        rows.append([method, split, *(reading.get(k) for k in ('mAP', 'AP50', 'AP75', 'AP90', 'AP95'))])
    add('相机教师 · Train1800 配对抽帧',
        ['训练组', '验证清单', 'mAP', 'AP50', 'AP75', 'AP90', 'AP95'], rows,
        '第 50 轮 actual raw。共同 Val600 三行使用同一清单，其余两行各用自己的验证清单。')

    def kd_row(label, step, a, b):
        return [label, step, a, b, f'{(b-a)*100:+.2f} pp' if a is not None and b is not None else None]

    long = BUDGET / 'seed0-2'
    rows = [kd_row(f'Train{size} · Top-1 KD', 11250,
                   metrics(long / f'train-{size}-a' / FINAL).get('mAP'),
                   metrics(long / f'train-{size}-b' / FINAL).get('mAP'))
            for size in (1800, 3872)]
    short = BUDGET / 'components-seed0-1'
    base = metrics(short / 'train-a/monitor_val_actual_raw_epoch002/metrics.json').get('mAP')
    for label, arm in (('两项 KD', 'both'), ('仅分类', 'cls'),
                       ('仅 objectness', 'obj'), ('框内选点', 'gt-query')):
        rows.append(kd_row(f'短程消融 · {label}', 450, base,
                           metrics(short / f'train-{arm}/monitor_val_actual_raw_epoch002/metrics.json').get('mAP')))
    repeat = BUDGET / 'objectness-confirm-seed1-1'
    rows.append(kd_row('seed 1 · 仅 objectness', 2250,
                       metrics(repeat / 'train-a/monitor_val_actual_raw_epoch010/metrics.json').get('mAP'),
                       metrics(repeat / 'train-obj/monitor_val_actual_raw_epoch010/metrics.json').get('mAP')))
    add('声呐蒸馏 · 标注预算和分支消融', ['实验组', '对齐步数', '纯声呐 mAP', 'KD mAP', 'KD − 纯声呐'],
        rows, '各行用同组 Val1045 和相同步数比较。450、2,250、11,250 步属于不同训练预算。')

    rows = []
    for label, path, gpu in (
        ('A · 纯声呐', 'sonar_s_baseline_4787', '5090 D v2'),
        ('B · 清晰相机 Top-1', 'kd-clear', '5060 Ti'),
        ('C · 模糊相机 Top-1', 'kd-camera-blur', '5090 D v2'),
    ):
        base = Path(path)
        rows.append([label, gpu, metrics(base / 'train' / FINAL).get('mAP'),
                     metrics(base / 'test608/metrics.json').get('mAP')])
    add('声呐蒸馏 · Train4787 历史 Top-1', ['训练组', 'GPU', 'Val445 mAP', 'Test608 mAP'],
        rows, '第 50 轮 actual raw。A/B 跨 GPU，Test608 含既有开发使用史。')

    return blocks
