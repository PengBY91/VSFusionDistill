"""Prepare common camera data and run the S/L controls for the frozen M baseline."""
import argparse
from pathlib import Path
import os
import shutil
import subprocess
import sys

from prepare_scene_baselines import CLASSES, dump, sha
import run_scene_stratified_camera_m as camera

ROOT = Path(__file__).resolve().parents[2]
PRIOR = ROOT / "runs/cmhd50_camera_grenade_paired_4787/data"
VAL = ROOT / "DataSet/paired_scene_coverage_compact/bomb-val-test-swap-4787"
CHECKPOINTS = {
    "S": "4592a793b95f18f62fd73fbb6cfe61dd445f71a8e072366e114e7134d4492760",
    "L": "d3bd2b23e4cd178bfcc756df67e0d0949f3d77e0a73482f6da694c580ed54da1",
}


def prepare(data):
    from PIL import Image

    original = camera.verify_data(PRIOR)
    (data / "camera/images").mkdir(parents=True)
    previous_hashes = camera.load(PRIOR / "files-sha256.json")
    hashes = {}
    for key in ("camera-train-coco.json", "camera-train-dataset.json"):
        shutil.copyfile(PRIOR / key, data / key)
        hashes[key] = sha(data / key)
        assert hashes[key] == previous_hashes[key]
    for row in camera.load(data / "camera-train-dataset.json"):
        key = row["fp_camera"]
        os.link(PRIOR / key, data / key)
        hashes[key] = previous_hashes[key]

    source = VAL / "camera_val_coco.json"
    val = camera.load(source)
    assert [i["sample"] for i in val["images"]] == (VAL / "val.txt").read_text().splitlines()
    annotations = {a["image_id"]: a for a in val["annotations"]}
    assert len(val["images"]) == len(val["annotations"]) == len(annotations) == 445
    rows = []
    for img in val["images"]:
        image = (ROOT / img["file_name"]).resolve()
        assert image.is_relative_to(ROOT / "DataSet")
        key = f"camera/images/{img['sample']}.jpg"
        assert key not in hashes
        os.link(image, data / key)
        digest = hashes[key] = sha(data / key)
        with Image.open(data / key) as pixels:
            pixels.load()
            assert pixels.size == (img["width"], img["height"]) == (640, 360)
        ann = annotations[img["id"]]
        x, y, w, h = ann["bbox"]
        assert 0 <= x < x + w <= 640 and 0 <= y < y + h <= 360
        assert ann["category_id"] in (1, 2, 3)
        img.update(file_name=key, scene_id=img["scene"])
        rows.append(dict(sample_id=img["sample"], recording=img["recording"],
                         scene_id=img["scene"], role="val", width=640, height=360,
                         fp_camera=key, fp_sonar=None, boxes_camera=[ann["bbox"]],
                         labels_camera=[ann["category_id"] - 1], boxes_sonar=[], labels_sonar=[],
                         coco_camera_image_id=img["id"], deg_level="d0", deg_seed=0,
                         source_image_sha256=digest))
    for key, value in (("camera-val-coco.json", val), ("camera-val-dataset.json", rows)):
        dump(data / key, value)
        hashes[key] = sha(data / key)
    dump(data / "files-sha256.json", hashes)
    dump(data / "dataset-freeze.json", dict(run=camera.CAMERA_SCALE,
         counts=camera.RUN_COUNTS[camera.CAMERA_SCALE], classes=CLASSES, test_included=False,
         sonar_included=False, dataset_sha256=sha(data / "files-sha256.json"),
         prior_m_dataset_sha256=original["dataset_sha256"], val_source_sha256=sha(source),
         val_members_sha256=sha(VAL / "val.txt")))
    camera.verify_data(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "launch", "preflight", "train"))
    parser.add_argument("--size", choices=CHECKPOINTS)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = args.data.resolve()
    if args.stage == "prepare":
        prepare(data)
        return
    if not all((args.repo, args.checkpoint, args.output, args.size)):
        parser.error("GPU stages require size, repo, checkpoint and output")
    if args.stage == "launch":
        args.output.mkdir(parents=True, exist_ok=True)
        for stage in ("preflight", "train"):
            cmd = [sys.executable, "-B", "-u", __file__, stage, "--size", args.size,
                   "--data", str(data), "--repo", str(args.repo), "--checkpoint", str(args.checkpoint),
                   "--output", str(args.output / stage)]
            with (args.output / f"{stage}.log").open("x", encoding="utf-8") as log:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    else:
        camera.run(args.stage, data, args.repo.resolve(), args.checkpoint.resolve(),
                   args.output.resolve(), size=args.size, initialization=CHECKPOINTS[args.size])


if __name__ == "__main__":
    main()
