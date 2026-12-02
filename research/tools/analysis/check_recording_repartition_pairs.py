"""Read-only diagnosis of paired identities in the frozen COCO manifests."""
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'baselines'))
from recording_repartition_runtime import SOURCE, read, verify_freeze


def identities(source):
    annotations = {a['image_id']: a for a in source['annotations']}
    return {i['sample']: (i['recording'], annotations[i['id']]['category_id']) for i in source['images']}


if __name__ == '__main__':
    verify_freeze()
    for role in ('train', 'val', 'test'):
        a = identities(read(SOURCE / f'camera_{role}_coco.json'))
        b = identities(read(SOURCE / f'sonar_{role}_coco.json'))
        print(role, 'samples only camera', sorted(a.keys() - b.keys()),
              'samples only sonar', sorted(b.keys() - a.keys()))
        for sample in sorted(a.keys() & b.keys()):
            if a[sample] != b[sample]:
                print('MISMATCH', role, sample, 'camera', a[sample], 'sonar', b[sample])
        print('matching', sum(a[k] == b[k] for k in a.keys() & b.keys()), 'of', len(a), len(b))
