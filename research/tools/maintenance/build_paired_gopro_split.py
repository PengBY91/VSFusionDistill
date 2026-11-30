"""Rebuild the GoPro-mother-group split of the frozen 5254 accepted pairs."""

import argparse
import csv
import hashlib
import itertools
import json
import re
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "DataSet/paired_scene_coverage_compact"
TRACE = ROOT / "related_work/uxo/sd-fhd-trace"
ROLES = ("train", "val", "test")
MODES = ("camera", "sonar")


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, value, indent=2):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=indent) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_groups(recordings):
    with (TRACE / "matches.csv").open(encoding="utf-8-sig", newline="") as stream:
        matches = defaultdict(list)
        for row in csv.DictReader(stream):
            if row["aris_file"]:
                matches[PurePosixPath(row["aris_file"]).name].append(row["gopro_file"])

    cuts = (TRACE / "prep_7_gopro_cut.bash").read_text(encoding="utf-8")
    parents = defaultdict(set)
    for parent, clip in re.findall(r'\$indir/([^"]+\.mp4)"[^\n]*\$outdir/([^"]+\.mp4)"', cuts):
        parents[clip].add(parent)

    groups = {key: {key} for key in recordings}
    links = {}
    sources = {}
    for recording, row in recordings.items():
        clip, = matches[recording]
        mother, = parents[PurePosixPath(clip).name]
        assert not row.get("gopro_file") or row["gopro_file"] == clip
        sources[recording] = (clip, mother)
        for link in (("mother", mother), ("registered", row["group_id"])):
            representative = links.setdefault(link, recording)
            union = groups[recording] | groups[representative]
            for member in union:
                groups[member] = union

    return sources, {key: min(members) for key, members in groups.items()}


def enumerate_splits(group_counts, scenes, total):
    group_ids = sorted(group_counts)
    categories = {scene.split("|")[0] for scene in scenes}
    feasible = []
    for assignment in itertools.product(ROLES, repeat=len(group_ids)):
        counts = {role: Counter() for role in ROLES}
        for group, role in zip(group_ids, assignment):
            counts[role].update(group_counts[group])
        if set(counts["train"]) != scenes or not counts["val"]:
            continue
        class_counts = {role: Counter() for role in ROLES}
        for role in ROLES:
            for scene, count in counts[role].items():
                class_counts[role][scene.split("|")[0]] += count
        if set(class_counts["test"]) != categories:
            continue
        sizes = {role: counts[role].total() for role in ROLES}
        test_share = Fraction(max(class_counts["test"].values()), sizes["test"])
        distance = sum(abs(10 * sizes[role] - target * total)
                       for role, target in zip(ROLES, (8, 1, 1)))
        score = (-len(counts["test"]), -len(class_counts["val"]),
                 -len(counts["val"]), test_share, distance, assignment)
        feasible.append((score, {
            "roles": dict(zip(group_ids, assignment)),
            "pairs": sizes,
            "scene_counts": {role: len(counts[role]) for role in ROLES},
            "class_counts": class_counts,
            "test_max_class_share": float(test_share),
        }))
    return [entry for _, entry in sorted(feasible)]


def export_annotations(output, rows):
    sample_roles = {row["sample"]: row["role"] for row in rows}
    old_roles = {row["sample"]: row["role_before_gopro_resplit"] for row in rows}
    for mode in MODES:
        old = {}
        categories = None
        for role in ROLES:
            data = read_json(BASE / mode / f"coco_{role}.json")
            if categories is None:
                categories = data["categories"]
            assert categories == data["categories"]
            annotations = {ann["image_id"]: ann for ann in data["annotations"]}
            assert len(annotations) == len(data["annotations"]) == len(data["images"])
            for image in data["images"]:
                sample = image["sample"]
                assert sample not in old and old_roles[sample] == role
                old[sample] = (image, annotations[image["id"]])
        assert set(old) == set(sample_roles)
        (output / mode).mkdir()
        for role in ROLES:
            images = []
            annotations = []
            for row in rows:
                if row["role"] != role:
                    continue
                sample = row["sample"]
                image, box = old[sample]
                assert image["file_name"] == row[f"{mode}_image"]
                assert image["recording"] == row["recording"] and image["scene"] == row["scene_id"]
                pair_id = row["pair_id"]
                images.append({**image, "id": pair_id})
                annotations.append({**box, "id": pair_id, "image_id": pair_id})
            write_json(output / mode / f"coco_{role}.json", {
                "images": images, "annotations": annotations, "categories": categories,
            })


def build(output):
    paths = [BASE / name for name in ("manifest.json", "recordings.json", "recording-disposition.csv")]
    paths.extend(TRACE / name for name in ("matches.csv", "prep_7_gopro_cut.bash"))
    paths.extend(BASE / mode / f"coco_{role}.json" for mode in MODES for role in ROLES)
    hashes = {path.relative_to(ROOT).as_posix(): digest(path) for path in paths}
    rows = sorted(read_json(BASE / "manifest.json"), key=lambda row: row["sample"])
    assert len(rows) == len({row["sample"] for row in rows}) == 5254
    with (BASE / "recording-disposition.csv").open(encoding="utf-8-sig", newline="") as stream:
        disposition = {row["recording"]: row for row in csv.DictReader(stream)}
    recordings = {row["recording"]: row for row in read_json(BASE / "recordings.json")}
    assert len(recordings) == 43
    sources, groups = build_groups(recordings)
    group_counts = defaultdict(Counter)
    for row in rows:
        rec = row["recording"]
        assert disposition[rec]["original_role"] != "test"
        assert (row["role"], row["group_id"], row["scene_id"]) == tuple(
            recordings[rec][field] for field in ("role", "group_id", "scene_id")
        )
        group_counts[groups[rec]][row["scene_id"]] += 1
    scenes = {row["scene_id"] for row in rows}
    assert len(scenes) == 8
    alternatives = enumerate_splits(group_counts, scenes, len(rows))
    selected = alternatives[0]
    old_test = Counter(row["category"] for row in rows if row["role"] == "test")
    assert selected["scene_counts"]["test"] > len({row["scene_id"] for row in rows if row["role"] == "test"})
    assert selected["test_max_class_share"] < max(old_test.values()) / old_test.total()

    transitions = Counter()
    seen_hash_roles = {mode: {} for mode in MODES}
    for pair_id, row in enumerate(rows, 1):
        recording = row["recording"]
        group = groups[recording]
        role = selected["roles"][group]
        transitions[(row["role"], role)] += 1
        row.update(pair_id=pair_id, role_before_gopro_resplit=row["role"], role=role,
                   registered_group_id=row["group_id"], group_id=group,
                   gopro_clip=sources[recording][0], gopro_mother=sources[recording][1])
        for mode in MODES:
            image_hash = row[f"{mode}_image_sha256"]
            assert seen_hash_roles[mode].setdefault(image_hash, role) == role
            assert digest(BASE / row[f"{mode}_image"]) == image_hash, row["sample"]

    output.mkdir(parents=True)
    write_json(output / "manifest.json", rows, indent=None)
    for role in ROLES:
        (output / f"{role}.txt").write_text(
            "".join(row["sample"] + "\n" for row in rows if row["role"] == role),
            encoding="utf-8",
        )
    export_annotations(output, rows)
    counts = Counter(row["recording"] for row in rows)
    write_csv(output / "recordings.csv", [
        dict(recording=rec, scene=row["scene_id"], pairs=counts[rec],
             old_role=row["role"], role=selected["roles"][groups[rec]],
             registered_group_id=row["group_id"], group_id=groups[rec],
             gopro_clip=sources[rec][0], gopro_mother=sources[rec][1])
        for rec, row in sorted(recordings.items())
    ])
    coverage = Counter((row["scene_id"], row["role"]) for row in rows)
    write_csv(output / "scene-coverage.csv", [
        dict(scene=scene, **{role: coverage[scene, role] for role in ROLES})
        for scene in sorted(scenes)
    ])
    assert all(digest(ROOT / name) == sha for name, sha in hashes.items())
    write_json(output / "protocol.json", {
        "selected": selected, "alternatives": alternatives,
        "recordings": {role: len({row["recording"] for row in rows if row["role"] == role})
                       for role in ROLES},
        "groups": dict(Counter(selected["roles"].values())),
        "transition_pairs": {old: {new: transitions[old, new] for new in ROLES} for old in ROLES},
        "input_sha256": hashes,
        "image_root": BASE.relative_to(ROOT).as_posix(),
        "output_sha256": {path.relative_to(output).as_posix(): digest(path)
                          for path in sorted(output.rglob("*")) if path.is_file()},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for the resplit metadata")
    output = parser.parse_args().output.resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".gopro-resplit-", dir=output.parent) as temp:
        staged = Path(temp) / "dataset"
        build(staged)
        staged.rename(output)
