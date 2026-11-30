"""Compare errors in the saved Test608 predictions for A and B."""
import contextlib
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUNS = ROOT / "runs"
PATHS = {"A": RUNS / "sonar_s_baseline_4787/test608", "B": RUNS / "kd-clear/test608"}
GT_PATH = PATHS["A"] / "data/coco.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    overlap = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    overlap *= max(0, min(ay + ah, by + bh) - max(ay, by))
    return overlap / (aw * ah + bw * bh - overlap)


def evaluate(gt, rows, ids, category=None):
    with contextlib.redirect_stdout(io.StringIO()):
        result = COCOeval(gt, gt.loadRes([dict(row) for row in rows]), "bbox")
        result.params.imgIds = sorted(ids)
        if category is not None:
            result.params.catIds = [category]
        result.evaluate()
        result.accumulate()
        result.summarize()
    return dict(zip(("mAP", "AP50", "AP75"), map(float, result.stats[:3])))


def summarize(errors):
    array = np.asarray(errors)
    return dict(mean=array.mean(axis=0).tolist(), median=np.median(array, axis=0).tolist())


def box_errors(box, truth):
    x, y, w, h = box
    gx, gy, gw, gh = truth
    return [(x + w / 2 - gx - gw / 2) / gw, (y + h / 2 - gy - gh / 2) / gh,
            (w - gw) / gw, (h - gh) / gh]


def main():
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(GT_PATH))
    truth = {a["image_id"]: a for a in gt.anns.values()}
    assert len(truth) == len(gt.anns) == len(gt.imgs) == 608
    assert sha(GT_PATH) == read(PATHS["A"] / "freeze.json")["data_sha256"]["coco.json"]
    assert sha(PATHS["A"] / "freeze.json") == read(PATHS["B"] / "freeze.json")["a_test608_freeze_sha256"]

    original, top, ordered, input_hashes = {}, {}, {}, {"coco": sha(GT_PATH)}
    for group, path in PATHS.items():
        proof = read(path / "completion-verification.json")
        for stem in ("predictions", "metrics", "freeze"):
            digest = sha(path / f"{stem}.json")
            assert digest == proof[f"{stem}_sha256"]
            input_hashes[f"{group}_{stem}"] = digest
        original[group] = read(path / "predictions.json")
        by_image = defaultdict(list)
        for row in original[group]:
            by_image[row["image_id"]].append(row)
        assert set(by_image) == set(truth)
        ordered[group] = {idx: sorted(rows, key=lambda p: -p["score"]) for idx, rows in by_image.items()}
        top[group] = {idx: rows[0] for idx, rows in ordered[group].items()}

    recordings = defaultdict(list)
    categories = defaultdict(list)
    for idx, ann in truth.items():
        recordings[gt.imgs[idx]["recording"]].append(idx)
        categories[ann["category_id"]].append(idx)
    selections = [("all", list(truth), None)]
    for category in categories:
        # Category COCO AP includes detections of this class on other images.
        selections.append((gt.cats[category]["name"], list(truth), category))
    selections.extend((name, ids, truth[ids[0]]["category_id"]) for name, ids in recordings.items())
    report = {}
    for name, eval_ids, category in selections:
        ids = [idx for idx in eval_ids if category is None or truth[idx]["category_id"] == category]
        row = {"images": len(ids), "groups": {}}
        report[name] = row
        overlap = {}
        for group in PATHS:
            preds = [top[group][idx] for idx in ids]
            pairs = [(p, truth[p["image_id"]]) for p in preds]
            good = [(p, a) for p, a in pairs if p["category_id"] == a["category_id"]]
            overlap[group] = {ann["image_id"]: iou(p["bbox"], ann["bbox"]) for p, ann in good}
            values = list(overlap[group].values())
            errors = np.asarray([box_errors(p["bbox"], ann["bbox"]) for p, ann in good])
            row["groups"][group] = dict(
                original=evaluate(gt, original[group], eval_ids, category),
                top_one=evaluate(gt, list(top[group].values()), eval_ids, category),
                top_one_shared_scores=evaluate(
                    gt, [dict(p, score=1 - idx / 1000) for idx, p in sorted(top[group].items())],
                    eval_ids, category),
                incorrect_top_classes=dict(Counter(f'{a["category_id"]}->{p["category_id"]}'
                                                   for p, a in pairs if p["category_id"] != a["category_id"])),
                extra_boxes=sum(len(ordered[group][idx]) - 1 for idx in ids),
                top_class_correct=len(good), iou=summarize(values),
                iou_hits={str(t): sum(v >= t for v in values) for t in (.5, .75, .8, .85, .9, .95)},
                normalized_signed_box_error=summarize(errors),
                normalized_abs_box_error=summarize(np.abs(errors)),
            )
        for boxes, scores in (("A", "B"), ("B", "A")):
            mixed = [dict(p, score=top[scores][idx]["score"]) for idx, p in top[boxes].items()]
            row[f"{boxes}_top_one_with_{scores}_scores"] = evaluate(gt, mixed, eval_ids, category)
        paired = overlap["A"].keys() & overlap["B"].keys()
        changes = {idx: overlap["B"][idx] - overlap["A"][idx] for idx in paired}
        row["paired_iou_deltas"] = summarize(list(changes.values()))
        row["paired_iou_counts"] = dict(improved=sum(v > 0 for v in changes.values()),
                                        declined=sum(v < 0 for v in changes.values()))
        row["largest_iou_drops"] = [
            dict(sample=gt.imgs[idx]["sample"], A=overlap["A"][idx], B=overlap["B"][idx])
            for idx in sorted(changes, key=lambda idx: (changes[idx], idx))[:8]
        ]
        row["A_misclassified_top_one"] = [
            dict(sample=gt.imgs[idx]["sample"], B_top_iou=iou(top["B"][idx]["bbox"], truth[idx]["bbox"]),
                 A_best_correct_class_iou=max(
                     (iou(p["bbox"], truth[idx]["bbox"]) for p in ordered["A"][idx]
                      if p["category_id"] == truth[idx]["category_id"]),
                     default=0))
            for idx in sorted(ids) if idx not in overlap["A"]
        ]
    for group in PATHS:
        for metric, value in report["all"]["groups"][group]["original"].items():
            assert abs(value - read(PATHS[group] / "metrics.json")["pooled"][metric]) < 1e-12
    (HERE / "diagnostics.json").write_text(
        json.dumps(dict(input_hashes=input_hashes, results=report), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
