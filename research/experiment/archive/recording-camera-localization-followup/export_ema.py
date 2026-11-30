"""Export EMA from a verified seed-0 pilot checkpoint."""

import hashlib
import json
from pathlib import Path
import sys

import torch


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def run(arm):
    sys.path.insert(0, str(arm.parent / 'tools/baselines'))
    from scene_baseline_runtime import equal_state, identified_state

    status = json.loads((arm / 'status.json').read_bytes())
    assert status['status'] == 'completed' and status['seed'] == 0 and status['epochs'] == 2
    parent = arm / 'epoch_2.pth'
    raw = arm / 'raw.pth'
    assert digest(parent) == status['checkpoint_sha256'] and digest(raw) == status['raw_sha256']
    ckpt = torch.load(parent, map_location='cpu', weights_only=False)
    assert ckpt['meta']['iter'] == 968 and ckpt['meta']['epoch'] == 2
    raw_state = torch.load(raw, map_location='cpu', weights_only=False)['state_dict']
    assert equal_state(raw_state, identified_state(ckpt, 'raw'))
    ema = identified_state(ckpt, 'ema')
    assert not equal_state(raw_state, ema)
    ident = dict(kind='ema', epoch=2, parent_sha256=status['checkpoint_sha256'], verified_against_live_models=True)
    target = arm / 'ema.pth'
    assert not target.exists()
    torch.save(dict(state_dict=ema, workflow_weight_identity=ident), target)
    info = dict(ident, ema_sha256=digest(target), raw_sha256=status['raw_sha256'])
    (arm / 'ema-identity.json').write_text(json.dumps(info, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    for name in sys.argv[1:]:
        run(Path(name).resolve())
