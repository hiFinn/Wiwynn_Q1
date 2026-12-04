"""Prepare or verify the fixed COCO v2 body-only validation collection.

This script does not load models, inspect model outputs, or create eye labels.
The original two-image data/manifest.json and frozen results are never changed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import urllib.request
from collections import defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SOURCE_SHA256 = "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"
DEVELOPMENT_IDS = [39769, 49810, 63552, 77396, 187236, 402473, 411665, 413395, 551815, 570664]
BODY_TEST_IDS = [117374, 375493, 398810, 409867, 478393]
REGRESSION_IDS = [333772, 555705]


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def initialize(source: Path, directory: Path) -> None:
    if any((directory / name).exists() for name in ("selection.json", "manifest.json", "coco_instances.json")):
        raise ValueError("Refusing to overwrite an existing selection or annotation collection.")
    if sha256(source) != SOURCE_SHA256:
        raise ValueError("The full official instances_val2017.json source hash changed.")
    coco = read_json(source)
    cats = defaultdict(list)
    for annotation in coco["annotations"]:
        if annotation["category_id"] == 17 and not annotation["iscrowd"]:
            cats[annotation["image_id"]].append(annotation)
    eligible = sorted(image_id for image_id, values in cats.items() if len(values) >= 2)
    expected = sorted(DEVELOPMENT_IDS + BODY_TEST_IDS + REGRESSION_IDS)
    if eligible != expected:
        raise ValueError("The full multi-cat census does not match the registered 17 image IDs.")
    directory.mkdir(parents=True, exist_ok=True)
    annotations = {
        "info": coco["info"],
        "licenses": coco["licenses"],
        "images": sorted((image for image in coco["images"] if image["id"] in eligible), key=lambda x: x["id"]),
        "annotations": sorted((a for image_id in eligible for a in cats[image_id]), key=lambda x: x["id"]),
        "categories": [category for category in coco["categories"] if category["id"] == 17],
    }
    write_json(directory / "coco_instances.json", annotations)
    selection = {
        "schema_version": "1.0",
        "selection_date": "2026-12-04",
        "selection_rule": "Census of COCO val2017 images with at least two non-crowd cat instances; no image-quality, eye-visibility, size, pose, or model-result filtering.",
        "random_seed": None,
        "ordering": "ascending COCO image ID; census, not random sampling",
        "source": {
            "archive_url": "https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip",
            "archive_member": "annotations/instances_val2017.json",
            "full_annotations_sha256": SOURCE_SHA256,
            "full_annotations_crc32": "2e9b8b45",
            "full_image_count": len(coco["images"]),
            "full_annotation_count": len(coco["annotations"]),
        },
        "body_annotations_file": "coco_instances.json",
        "body_annotations_sha256": sha256(directory / "coco_instances.json"),
        "eligible_image_ids": eligible,
        "development_image_ids": DEVELOPMENT_IDS,
        "fixed_body_test_image_ids": BODY_TEST_IDS,
        "existing_regression_image_ids": REGRESSION_IDS,
        "split_basis": "Ten additional multi-cat images already cached during original annotation preparation are development data. Five images without a local cached image at selection time form the fixed body-only test set. The two original images are known v2 regression cases.",
        "test_gate": "Freeze candidate code, weights, parameters and acceptance rules before any model inference on the five body-test images. Do not change this list after seeing results.",
        "eye_labels_available": False,
        "scope": "Official COCO body instance masks only. No independent eye segmentation, laterality, or eye-distance accuracy claim is possible for these 15 images.",
        "exposure_limitations": "Prior visual exposure of cached development images is possible. No complete audit of upstream model pretraining exposure is available. A project-held-out body test is not a guarantee of upstream training independence or population representativeness.",
        "historical_baseline": "Original data/manifest.json, reviewed eyes, results and configs/frozen_pipeline.json remain unchanged.",
    }
    write_json(directory / "selection.json", selection)
    print(json.dumps({"selection_written": str(directory / "selection.json"), "development": 10, "body_test": 5, "known_regression": 2}))


def validate_image(path: Path, image: dict, expected_sha: str | None) -> str:
    with Image.open(path) as opened:
        if opened.format != "JPEG" or opened.size != (image["width"], image["height"]):
            raise ValueError(f"Image metadata mismatch for {path.name}")
        opened.verify()
    actual = sha256(path)
    if expected_sha is not None and actual != expected_sha:
        raise ValueError(f"Image checksum mismatch for {path.name}")
    return actual


def prepare(directory: Path, cached: Path | None, verify_only: bool) -> None:
    selection_path = directory / "selection.json"
    selection = read_json(selection_path)
    if selection["development_image_ids"] != DEVELOPMENT_IDS or selection["fixed_body_test_image_ids"] != BODY_TEST_IDS:
        raise ValueError("The registered development/test split changed.")
    annotations_path = directory / "coco_instances.json"
    if sha256(annotations_path) != selection["body_annotations_sha256"]:
        raise ValueError("Official body subset checksum mismatch.")
    coco = read_json(annotations_path)
    by_image = {image["id"]: image for image in coco["images"]}
    licenses = {license_["id"]: license_ for license_ in coco["licenses"]}
    manifest_path = directory / "manifest.json"
    previous = read_json(manifest_path) if manifest_path.is_file() else None
    if verify_only and previous is None:
        raise ValueError("Prepare the collection before verifying it.")
    previous_images = {row["coco_image_id"]: row for row in previous["images"]} if previous else {}
    if previous and previous["selection_sha256"] != sha256(selection_path):
        raise ValueError("Selection checksum differs from the prepared manifest.")
    rows = []
    for image_id in sorted(DEVELOPMENT_IDS + BODY_TEST_IDS):
        image = by_image[image_id]
        filename = f"{image_id:012d}.jpg"
        if image["file_name"] != filename:
            raise ValueError("Unexpected COCO image filename.")
        target = directory / "images" / filename
        expected_sha = previous_images.get(image_id, {}).get("image_sha256")
        download_url = "https://s3.amazonaws.com/images.cocodataset.org/val2017/" + filename
        if not target.is_file():
            if verify_only:
                raise ValueError(f"Missing image: {target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_suffix(".download")
            try:
                cached_path = cached / filename if cached else None
                if cached_path is not None and cached_path.is_file():
                    shutil.copyfile(cached_path, temp)
                else:
                    request = urllib.request.Request(download_url, headers={"User-Agent": "animal-eye-metrology/0.2"})
                    with urllib.request.urlopen(request, timeout=120) as response, temp.open("wb") as output:
                        shutil.copyfileobj(response, output)
                validate_image(temp, image, expected_sha)
                temp.replace(target)
            finally:
                if temp.exists():
                    temp.unlink()
        digest = validate_image(target, image, expected_sha)
        annotations = [a for a in coco["annotations"] if a["image_id"] == image_id]
        if any(a["iscrowd"] or not isinstance(a["segmentation"], list) for a in annotations):
            raise ValueError("This collection requires individual polygon body references.")
        rows.append({
            "coco_image_id": image_id,
            "split": "development_body" if image_id in DEVELOPMENT_IDS else "fixed_body_test",
            "image_file": "images/" + filename,
            "image_sha256": digest,
            "width": image["width"],
            "height": image["height"],
            "animal_count": len(annotations),
            "animal_annotation_ids": sorted(a["id"] for a in annotations),
            "official_image_metadata": image,
            "download_url": download_url,
            "license": licenses[image["license"]],
            "eye_reference_status": "unannotated_not_human_reviewed",
        })
    manifest = {
        "schema_version": "1.0",
        "selection_file": "selection.json",
        "selection_sha256": sha256(selection_path),
        "body_annotations_file": "coco_instances.json",
        "body_annotations_sha256": sha256(annotations_path),
        "source_full_annotations_sha256": SOURCE_SHA256,
        "reference_scope": "Official body instance polygons only; no reviewed eye masks or eye-distance references.",
        "images": rows,
    }
    if previous is not None and manifest != previous:
        raise ValueError("Prepared metadata differs from the immutable recorded manifest.")
    if not verify_only and previous is None:
        write_json(manifest_path, manifest)
    print(json.dumps({"verified_images": len(rows), "development": 10, "body_test": 5, "eye_labels": 0, "manifest_sha256": sha256(manifest_path)}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["init", "prepare", "verify"])
    parser.add_argument("--directory", type=Path, default=ROOT / "data/validation_v2")
    parser.add_argument("--source-annotations", type=Path)
    parser.add_argument("--cached-image-dir", type=Path)
    args = parser.parse_args()
    if args.action == "init":
        if args.source_annotations is None:
            parser.error("init requires --source-annotations pointing to official instances_val2017.json")
        initialize(args.source_annotations, args.directory)
    else:
        prepare(args.directory, args.cached_image_dir, args.action == "verify")


if __name__ == "__main__":
    main()
