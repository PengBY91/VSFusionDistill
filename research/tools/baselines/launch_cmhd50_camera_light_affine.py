"""Run the B preflight and, if it passes, train in a separate process."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'runs' / 'cmhd50_camera_light_affine'


def main():
    status = OUT / 'launcher-status.json'
    with status.open('x') as handle:
        json.dump({'status': 'launching'}, handle)

    def update(state, **details):
        temp = status.with_suffix('.tmp')
        temp.write_text(json.dumps(dict(status=state, updated_at=datetime.now(timezone.utc).isoformat(),
                                        **details), indent=2) + '\n')
        temp.replace(status)

    try:
        applications = subprocess.check_output(
            ['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'], text=True)
        if list(csv.reader(applications.splitlines())):
            raise RuntimeError('GPU already has an active compute process')
        for stage in ('preflight', 'train'):
            update(stage)
            command = [sys.executable, '-B', '-u', str(Path(__file__).with_name('run_cmhd50_camera_light_affine.py')),
                       '--repo', str(ROOT / 'source'), '--checkpoint', str(ROOT / 'assets/checkpoints/yolox_m_coco_backbone_neck.pth'),
                       '--mode', stage, '--work-dir', str(OUT / stage)]
            with (OUT / f'{stage}.log').open('x') as log:
                subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        update('completed')
    except BaseException as error:
        update('failed', error=repr(error))
        raise


if __name__ == '__main__':
    main()
