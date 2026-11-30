"""Benchmark 60 matched camera-M updates on the local RTX 5060 Ti."""

import argparse
import json
from pathlib import Path, PurePosixPath
import subprocess
from uuid import uuid4

from evaluate_local_a import PYTHON, REPO, wsl_path
from recording_paper_scale_5090 import CODE, MANIFEST, PLAN, ROOT, RUN


LOCAL = '/home/ty/recording-paper-scale'
SOURCE = ROOT / 'runs/recording-repartition-5890'
CHECKPOINT = SOURCE / 'assets/yolox_m_coco_backbone_neck.pth'
WSL = ('wsl.exe', '-d', 'Ubuntu-22.04', '-u', 'root', '-e')


def execute(*command, **kwargs):
    return subprocess.run([*WSL, *command], check=True, **kwargs)


def wsl_source(path):
    return wsl_path(ROOT / path)


def benchmark(candidate, allocator, staged_data):
    # Keep a WSL client attached across the separate stage and Python calls.
    # WSL can begin shutting down in short gaps between its clients.
    with subprocess.Popen([*WSL, 'sleep', '240'], stdout=subprocess.DEVNULL) as keeper:
        try:
            run_benchmark(candidate, allocator, staged_data)
        finally:
            keeper.terminate()


def run_benchmark(candidate, allocator, staged_data):
    active = execute('/usr/lib/wsl/lib/nvidia-smi', '--query-compute-apps=pid',
                     '--format=csv,noheader', capture_output=True)
    assert not active.stdout.strip(), 'The local GPU has an active compute process'
    token = uuid4().hex[:10]
    root = f'{LOCAL}/benchmark-{token}'
    output = ROOT / RUN / f'local-benchmark-{token}'
    output.mkdir(parents=True)
    execute('mkdir', '-p', '--', LOCAL)
    execute('mkdir', '--', root)
    inputs = (*CODE, MANIFEST, PLAN, Path('tools/analysis/recording_repartition_report.py'))
    for folder in sorted({path.parent.as_posix() for path in inputs}):
        execute('mkdir', '-p', '--', f'{root}/{folder}')
    for path in inputs:
        execute('cp', '--', wsl_source(path), f'{root}/{path.as_posix()}')
    execute('cp', '--', wsl_path(CHECKPOINT), f'{root}/init.pth')
    runner = (PYTHON, '-B', '-u', f'{root}/tools/baselines/run_recording_paper_scale_teacher.py')
    data = staged_data or f'{root}/data'
    if not staged_data:
        with (output / 'stage.log').open('wb') as log:
            execute(*runner, 'stage', '--manifest', f'{root}/{MANIFEST.as_posix()}',
                    '--data', wsl_path(SOURCE / 'data'), '--output', data, '--copy-images',
                    stdout=log, stderr=subprocess.STDOUT)
    if allocator:
        runner = ('env', f'PYTORCH_CUDA_ALLOC_CONF={allocator}', *runner)
    common = ('--gpu', '5060', '--candidate', candidate, '--repo', wsl_path(REPO),
              '--data', data, '--manifest', f'{root}/{MANIFEST.as_posix()}',
              '--plan', f'{root}/{PLAN.as_posix()}', '--checkpoint', f'{root}/init.pth')
    for phase, extra in (('preflight', ()), ('benchmark', ('--preflight', f'{root}/preflight'))):
        try:
            with (output / f'{phase}.log').open('wb') as log:
                execute(*runner, phase, *common, *extra, '--output', f'{root}/{phase}',
                        stdout=log, stderr=subprocess.STDOUT)
        finally:
            status = subprocess.run([*WSL, 'cat', '--', f'{root}/{phase}/status.json'], capture_output=True)
            if status.returncode == 0 and status.stdout:
                (output / f'{phase}-status.json').write_bytes(status.stdout)
    result = json.loads((output / 'benchmark-status.json').read_bytes())
    assert result['status'] == 'benchmark_completed' and result['updates'] == 60
    print(json.dumps({'local_artifacts': root, 'summary': str(output), 'windows': result['benchmark']}))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--candidate', default='uniform', choices=('uniform', 'optical-quality', 'quality-coverage'))
    cli.add_argument('--allocator', choices=('backend:cudaMallocAsync', 'expandable_segments:True'))
    cli.add_argument('--staged-data')
    args = cli.parse_args()
    if args.staged_data:
        data = PurePosixPath(args.staged_data)
        assert data.is_relative_to(LOCAL) and '..' not in data.parts and data.name == 'data'
    benchmark(args.candidate, args.allocator, args.staged_data)


if __name__ == '__main__':
    main()
