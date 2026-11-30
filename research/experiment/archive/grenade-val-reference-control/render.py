"""Render SD review crops without predictions or either relabeling round."""
import json
from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
PILOT = ROOT / "DataSet/reviews/grenade_annotation_origin_pilot"
DATA = ROOT / "DataSet/camera_compact_trainval"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def render():
    rows = read(PILOT / "results/paired/agreement.json")["rows"]
    val = sorted((row for row in rows if row["role"] == "val"), key=lambda row: row["sample"])
    images = {im["sample"]: im for im in read(DATA / "camera-val-coco.json")["images"]}
    for start in range(0, len(val), 4):
        page = Image.new("RGB", (990, 1920), (22, 22, 22))
        top = 0
        for row in val[start:start + 4]:
            with Image.open(DATA / images[row["sample"]]["file_name"]) as source:
                a, b, c, d = row["reference_xyxy"]
                x, y = (a - 30) // 10 * 10, (b - 20) // 10 * 10
                right, bottom = x + 240, min(360, d + 38)
                clean = source.crop((x, y, right, bottom)).resize(
                    ((right - x) * 2, (bottom - y) * 2), Image.Resampling.NEAREST
                )
            grid = clean.copy()
            pen = ImageDraw.Draw(grid, "RGBA")
            for xx in range(x, right, 10):
                offset = (xx - x) * 2
                pen.line((offset, 14, offset, grid.height), fill=(255, 255, 255, 35))
                pen.text((offset + 1, 1), str(xx), fill="white")
            for yy in range(y + 10, bottom, 10):
                offset = (yy - y) * 2
                pen.line((0, offset, grid.width, offset), fill=(255, 255, 255, 35))
                pen.text((1, offset + 1), str(yy), fill="white")
            pen.rectangle(
                ((a - x) * 2, (b - y) * 2, (c - x) * 2, (d - y) * 2),
                outline=(30, 255, 110, 225)
            )
            pen = ImageDraw.Draw(page)
            label = f"{row['id']} {row['sample']}   Original  {a}, {b}, {c}, {d}"
            pen.text((8, top + 4), label, fill="white")
            page.paste(clean, (8, top + 22))
            page.paste(grid, (500, top + 22))
            top += clean.height + 30
        rec = val[start]["recording"][-6:]
        page.crop((0, 0, page.width, top)).save(OUT / f"val-{rec}.jpg", quality=97)


if __name__ == "__main__":
    render()
