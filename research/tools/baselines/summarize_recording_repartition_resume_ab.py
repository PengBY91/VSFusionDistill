"""Summarize the fixed Val1045 checkpoints from the same-GPU A/B run."""
import json
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_bytes())


def summarize(prefix, run, mode='resume'):
    assert mode in ('resume', 'half')
    half = mode == 'half'
    assert read(run / 'a/training-contract.json') == read(run / 'b/training-contract.json')
    statuses = {group: read(run / group / 'status.json') for group in ('a', 'b')}
    for group, status in statuses.items():
        assert status['status'] == 'completed' and status['updates'] == 24200
        assert status['test_content_read'] is False
        if half:
            assert status['completed_epochs'] == 100 and status['counts']['train'] == 1936
        else:
            assert status['resumed_updates'] == 4840
            assert status['parent_checkpoint_sha256'] == read(prefix / group / 'status.json')['checkpoint_sha256']
    rows = {}
    lines = [
        '# Train1936 半量 Val1045 对照' if half else '# 同一张 5090 上续训的 Val1045 对照', '',
        'A 为纯声呐 YOLOX-S，B 为清晰相机 Top-1 KD。固定 actual raw，推理只输入声呐。', '',
        '| 轮次 | mAP A / B / 差值 | AP50 A / B / 差值 | AP75 A / B / 差值 |',
        '|---:|---:|---:|---:|',
    ]
    for epoch in ((20, 40, 60, 80, 100) if half else (10, 20, 30, 40, 50)):
        root = prefix if not half and epoch == 10 else run
        metrics = [read(root / group / f'monitor_val_actual_raw_epoch{epoch:03d}' / 'metrics.json')
                   for group in ('a', 'b')]
        assert all(row['counts']['images'] == row['counts']['gt'] == 1045 for row in metrics)
        a, b = metrics
        delta = {key: b['pooled'][key] - a['pooled'][key] for key in ('mAP', 'AP50', 'AP75', 'AR1', 'AR100')}
        rows[epoch] = dict(a=a, b=b, pooled_delta=delta)
        cells = [f"{a['pooled'][key]:.2%} / {b['pooled'][key]:.2%} / {100 * delta[key]:+.2f} pp"
                 for key in ('mAP', 'AP50', 'AP75')]
        lines.append('| ' + ' | '.join([str(epoch), *cells]) + ' |')
    report = dict(status=statuses, epochs=rows)
    if half:
        full = read(run.parent / 'resume-ab/val-report.json')['epochs']
        lines += ['', '## 相同更新步数与 Train3872 对照', '',
                  '| 更新步数 | 全量 A | 半量 A | 全量 B | 半量 B | 全量 B−A | 半量 B−A |',
                  '|---:|---:|---:|---:|---:|---:|---:|']
        report['full_comparison'] = {}
        for epoch, row in rows.items():
            updates = epoch * 242
            control = full[str(epoch // 2)]
            full_scores = {g: control[g]['pooled']['mAP'] for g in ('a', 'b')}
            half_scores = {g: row[g]['pooled']['mAP'] for g in ('a', 'b')}
            before, after = (scores['b'] - scores['a'] for scores in (full_scores, half_scores))
            report['full_comparison'][updates] = dict(full=full_scores, half=half_scores,
                                                      full_delta=before, half_delta=after)
            lines.append(f"| {updates:,} | {full_scores['a']:.2%} | {half_scores['a']:.2%} | "
                         f"{full_scores['b']:.2%} | {half_scores['b']:.2%} | "
                         f"{100 * before:+.2f} pp | {100 * after:+.2f} pp |")
    (run / 'val-report.json').write_text(
        json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    (run / 'val-report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    summarize(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:])
