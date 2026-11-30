"""Generate numbered original-image panels for a small box review."""

from collections import defaultdict
import json
from pathlib import Path
import random
import sys

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / 'runs/recording-repartition-5890/data'


def select():
    result = []
    for role in ('train', 'val'):
        coco = json.loads((DATA / f'camera-{role}-coco.json').read_bytes())
        ann = {a['image_id']: a['category_id'] for a in coco['annotations']}
        videos = defaultdict(lambda: defaultdict(list))
        for im in coco['images']:
            videos[ann[im['id']]][im['recording']].append(im)
        for cat, by_rec in sorted(videos.items()):
            eligible = sorted(rec for rec, rows in by_rec.items() if len(rows) >= 12)
            recordings = [rec for rec in eligible if '|standard|L_to_R' in by_rec[rec][0]['scene']]
            if len(recordings) < 2:
                recordings = eligible
            if cat == 3 and role == 'val':
                choices = {rec: (1/3, 2/3) if rec[-6:] in {'120653', '120912'} else (.5,) for rec in recordings}
                assert {r[-6:] for r in choices} == {'120653', '120912', '121124', '121327'}
            else:
                fractions = (1/3, 2/3) if cat == 3 else (.5,)
                choices = {recordings[0]: fractions, recordings[-1]: fractions}
                assert len(choices) == 2
            for rec, fractions in choices.items():
                rows = sorted(by_rec[rec], key=lambda row: int(row['sample'].rsplit('_', 1)[1]))
                for fraction in fractions:
                    r = rows[round(fraction * (len(rows) - 1))]
                    result.append(dict(role=role, category=cat, **r))
    assert len(result) == len({r['sample'] for r in result}) == 18
    random.Random(20261126).shuffle(result)
    return result


def main(out):
    items = select()
    out.mkdir(parents=True, exist_ok=True)
    assert not any(out.iterdir()), out
    for i, row in enumerate(items, 1):
        row['code'] = f'{i:02d}'
    font = ImageFont.truetype('C:/Windows/Fonts/consola.ttf', 14)
    for p in range(3):
        sheet = Image.new('RGB', (1400, 1224), '#f7f7f2')
        draw = ImageDraw.Draw(sheet)
        for k, row in enumerate(items[6*p:6*p+6]):
            bx, by = (k % 2) * 700 + 42, (k // 2) * 408 + 35
            with Image.open(DATA / row['file_name']) as im:
                assert im.size == (640, 360)
                sheet.paste(im, (bx, by))
            draw.text((bx - 35, by - 27), row['code'], fill='#111111', font=font)
            for x in range(0, 641, 40):
                draw.text((bx+x-8, by-19), str(x), fill='#232323', font=font)
            for y in range(0, 361, 40):
                draw.text((bx-37, by+y-5), str(y), fill='#232323', font=font)
        sheet.save(out / f'page-{p+1}.png')
    (out / 'key.json').write_text(json.dumps(items, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
