"""Render representative raw predictions and published boxes side by side by class."""

from collections import defaultdict
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / 'runs/recording-repartition-5890'


def read(path):
    return json.loads(path.read_bytes())


def xyxy(bounds):
    x, y, w, h = bounds
    return x, y, x + w, y + h


def main(output):
    assert not output.exists()
    coco = read(RUN / 'data/camera-val-coco.json')
    samples = read(Path(__file__).with_name('val1045-probes.json'))['per_image']
    images = {im['sample']: im for im in coco['images']}
    anns = {a['image_id']: a for a in coco['annotations']}
    top = {}
    for p in read(RUN / 'evaluation/val-teacher/predictions.json'):
        k = p['image_id']
        if k not in top or p['score'] > top[k]['score']:
            top[k] = p
    correct = defaultdict(list)
    for row in samples:
        if row['top_class'] == row['category']:
            correct[row['category']].append(row)

    paper, ink = '#f4f2ed', '#181a19'
    pub_color, pred_color = '#46e4fc', '#ffb14a'
    out = Image.new('RGB', (1440, 1038), paper)
    draw = ImageDraw.Draw(out)
    font_path = 'C:/Windows/Fonts/msyh.ttc'
    primary = ImageFont.truetype(font_path, 34)
    medium = ImageFont.truetype(font_path, 22)
    small = ImageFont.truetype(font_path, 18)
    draw.text((28, 20), 'Val1045 相机教师的发布框与预测框', fill=ink, font=primary)
    for x, color, name in ((933, pub_color, 'UXO 发布框'), (1180, pred_color, 'YOLOX-M 预测框')):
        draw.rounded_rectangle((x, 26, x + 46, 51), radius=5, fill='#182323')
        draw.line((x + 7, 38, x + 39, 38), fill=color, width=4)
        draw.text((x + 57, 23), name, fill=ink, font=medium)
    names = ('航空炸弹', '迫击炮', '燃烧弹')
    for class_index, g in enumerate(coco['categories']):
        group = sorted(correct[g['name']], key=lambda row: (row['top_iou'], row['sample']))
        y = 83 + 313 * class_index
        draw.text((28, y), names[class_index], fill=ink, font=medium)
        for index, quantile in enumerate((.1, .5, .9)):
            r = group[round(quantile * (len(group) - 1))]
            im = images[r['sample']]
            a, b = xyxy(anns[im['id']]['bbox']), xyxy(top[im['id']]['bbox'])
            with Image.open(RUN / 'data' / im['file_name']) as frame:
                panel = frame.resize((448, 252), Image.Resampling.LANCZOS).convert('RGB')
            overlay = ImageDraw.Draw(panel)
            for box, color in ((a, pub_color), (b, pred_color)):
                overlay.rectangle(tuple(c * .7 for c in box), outline=color, width=2)
            x = 28 + index * 468
            out.paste(panel, (x, y + 32))
            draw.text((x, y + 287), f'{r["sample"]}  ·  IoU {r["top_iou"]:.3f}', fill=ink, font=small)
    out.save(output)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
