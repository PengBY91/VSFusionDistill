"""Score a fixed val prediction file against preset alternative boxes."""
import contextlib
import copy
import hashlib
import io
from importlib.metadata import version
from statistics import median

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from render import DATA, OUT, PILOT, ROOT, read

GT = DATA / "camera-val-coco.json"
PRED = ROOT / "runs/compact_test518/teacher-artifacts/val-predictions.json"
VERIFY = ROOT / "runs/compact_camera_m_teacher/completion-verification.json"
PAIRED = PILOT / "results/paired/agreement.json"
EDGES = OUT / "edge-review.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def xyxy(box):
    x, y, w, h = box
    return [x, y, x + w, y + h]


def xywh(box):
    x, y, right, bottom = box
    return [x, y, right - x, bottom - y]


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / (xywh(a)[2] * xywh(a)[3] + xywh(b)[2] * xywh(b)[3] - w * h)


def measure(dataset, predictions, image_ids, categories):
    gt = COCO()
    gt.dataset = dataset
    gt.createIndex()
    dt = gt.loadRes(copy.deepcopy(predictions))
    ev = COCOeval(gt, dt, "bbox")
    ev.params.imgIds = image_ids
    ev.params.catIds = categories
    ev.evaluate()
    ev.accumulate()
    precision = ev.eval["precision"][:, :, :, 0, 2]
    scores = {f"AP{round(t * 100)}": float(p[p >= 0].mean())
              for t, p in zip(ev.params.iouThrs, precision)}
    scores["AP"] = float(precision[precision >= 0].mean())
    return scores


def main():
    dataset, predictions, verify = read(GT), read(PRED), read(VERIFY)
    images = {im["sample"]: im for im in dataset["images"]}
    by_image = {ann["image_id"]: ann for ann in dataset["annotations"]}
    assert len(images) == len(by_image) == len(dataset["annotations"]) == 535
    assert len(predictions) == verify["metrics"]["counts"]["predictions"] == 538
    assert set(p["image_id"] for p in predictions) == set(by_image)
    all_ids = list(by_image)
    cats = [c["id"] for c in dataset["categories"]]
    with contextlib.redirect_stdout(io.StringIO()):
        full = measure(dataset, predictions, all_ids, cats)
        full_grenade = measure(dataset, predictions, all_ids, [3])
    assert abs(full["AP"] - verify["metrics"]["pooled"]["mAP"]) < 1e-12
    assert abs(full_grenade["AP"] - verify["metrics"]["per_class"]["incindiary_grenade"]["mAP"]) < 1e-12
    reviewed = read(EDGES)
    val = sorted((r for r in read(PAIRED)["rows"] if r["role"] == "val"), key=lambda r: r["sample"])
    assert set(reviewed) == {r["id"] for r in val} and len(val) == 8
    rows = []
    for r in val:
        im = images[r["sample"]]
        image_id = im["id"]
        ann = by_image[image_id]
        assert im["recording"] == r["recording"] and ann["category_id"] == 3
        assert sha(DATA / im["file_name"]) == r["sha256"]
        assert xyxy(ann["bbox"]) == r["reference_xyxy"]
        assert not r["a"]["uncertain"] and not r["b"]["uncertain"]
        refs = {"original": r["reference_xyxy"], "a": r["a"]["bbox_xyxy"],
                "b": r["b"]["bbox_xyxy"], "edge_review": reviewed[r["id"]]["xyxy"]}
        for left, top, right, bottom in refs.values():
            assert 0 <= left < right <= im["width"] and 0 <= top < bottom <= im["height"]
        best = max((p for p in predictions if p["image_id"] == image_id and p["category_id"] == 3),
                   key=lambda p: p["score"])
        box = xyxy(best["bbox"])
        rows.append({"id": r["id"], "sample": r["sample"], "image_id": image_id,
                     "recording": r["recording"], "sha256": r["sha256"],
                     "boxes": refs, "edges": reviewed[r["id"]]["edges"],
                     "prediction_xyxy": box, "score": best["score"],
                     "iou": {name: iou(box, ref) for name, ref in refs.items()}})
    scores = {}
    for name in rows[0]["boxes"]:
        variant = copy.deepcopy(dataset)
        ann_by_id = {ann["image_id"]: ann for ann in variant["annotations"]}
        for row in rows:
            ann = ann_by_id[row["image_id"]]
            box = xywh(row["boxes"][name])
            assert name != "original" or box == ann["bbox"]
            if name != "original":
                ann.update(bbox=box, area=box[2] * box[3])
        cohorts = {"pooled": rows}
        for rec in sorted({r["recording"] for r in rows}):
            cohorts[rec] = [r for r in rows if r["recording"] == rec]
        scores[name] = {}
        for group, cohort in cohorts.items():
            with contextlib.redirect_stdout(io.StringIO()):
                aps = measure(variant, predictions, [r["image_id"] for r in cohort], [3])
            overlaps = [r["iou"][name] for r in cohort]
            scores[name][group] = {"n": len(cohort), "median_iou": median(overlaps),
                                   "ge90": sum(v >= .90 for v in overlaps),
                                   "ge95": sum(v >= .95 for v in overlaps), **aps}
    import json
    result = {"pycocotools": version("pycocotools"),
              "inputs_sha256": {str(p.relative_to(ROOT)): sha(p) for p in [GT, PRED, VERIFY, PAIRED, EDGES]},
              "full_val_replay_original": {"pooled": full, "grenade": full_grenade},
              "diagnostic": scores, "rows": rows}
    with (OUT / "result.json").open("x", encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

