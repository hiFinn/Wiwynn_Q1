"""Load reviewed references and saved predictions without running any models.

This module is only for evaluation. Production inference must not import it to
obtain prompts, eye locations, masks or measurements from reference files.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw

from .geometry import binary_mask


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _contained_path(base: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError("Manifest and freeze paths must be nonempty relative paths.")
    result = (base / relative).resolve()
    if not result.is_relative_to(base.resolve()):
        raise ValueError("A manifest or freeze path escapes its base directory.")
    return result


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path.name}.")
    return value


def _verify_digest(path: Path, expected: Any) -> None:
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError(f"Missing or malformed SHA256 for {path.name}.")
    if sha256_file(path) != expected.lower():
        raise ValueError(f"SHA256 mismatch for {path.name}; data/configuration changed.")


def load_manifest_entry(manifest_path: str | Path, image_id: int) -> dict:
    """Read metadata for one image; no image or annotation files are opened."""
    manifest = _read_json(Path(manifest_path))
    matches = [row for row in manifest.get("images", []) if row.get("coco_image_id") == image_id]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one manifest entry for image {image_id}.")
    return matches[0]


def is_held_out(manifest_path: str | Path, image_id: int) -> bool:
    manifest = _read_json(Path(manifest_path))
    entry = load_manifest_entry(manifest_path, image_id)
    held_out_ids = manifest.get("split_policy", {}).get("held_out_image_ids", [])
    return entry.get("split") == "held_out_test" or image_id in held_out_ids


def rasterize_polygons(polygons: Sequence[Sequence[float]], width: int, height: int) -> np.ndarray:
    """Rasterize a polygon union with a documented pixel-center convention.

    Original-image pixel centers have integer coordinates (x, y), starting at
    (0, 0). Fractional vertices are rounded to the nearest center using
    floor(value + 0.5), then Pillow ImageDraw.polygon fills interior and boundary
    pixels. Multiple COCO polygons are unioned; no invented holes are removed.
    This reproducible convention is also applied to VIA eye polygons. It is not
    claimed to reproduce pycocotools' subpixel rasterizer or official COCO AP.
    """
    if isinstance(width, bool) or isinstance(height, bool) or width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive integers.")
    if int(width) != width or int(height) != height:
        raise ValueError("Image dimensions must be integers.")
    canvas = Image.new("L", (int(width), int(height)), 0)
    draw = ImageDraw.Draw(canvas)
    for polygon in polygons:
        coordinates = np.asarray(polygon, dtype=float)
        if coordinates.ndim != 1 or len(coordinates) < 6 or len(coordinates) % 2:
            raise ValueError("A polygon needs at least three finite (x, y) vertices.")
        if not np.isfinite(coordinates).all():
            raise ValueError("Polygon vertices must be finite.")
        vertices = np.floor(coordinates.reshape(-1, 2) + 0.5).astype(np.int64)
        if len(np.unique(vertices, axis=0)) < 3:
            raise ValueError("Polygon degenerates after pixel-center rounding.")
        draw.polygon([(int(x), int(y)) for x, y in vertices], fill=255)
    return np.asarray(canvas, dtype=np.uint8) != 0


def _manifest_image(manifest_path: str | Path, entry: Mapping[str, Any]) -> tuple[Path, int, int]:
    base = Path(manifest_path).resolve().parent
    path = _contained_path(base, entry["image_file"])
    _verify_digest(path, entry["image_sha256"])
    width, height = entry["width"], entry["height"]
    with Image.open(path) as image:
        if image.size != (width, height):
            raise ValueError("Original image dimensions differ from the manifest.")
    return path, width, height


def load_reference_instances(manifest_path: str | Path, image_id: int) -> list[dict]:
    """Load only the requested image's COCO bodies and reviewed VIA eye masks.

    Paths are relative to the manifest directory. SHA256, image dimensions,
    reviewed status, animal identities, unique eye labels and instance counts
    are checked. The returned instances use COCO annotation IDs as ``id`` and
    full-resolution bool arrays as ``mask`` and ``eyes.left/right``. This loader
    supports COCO polygon segmentation, not RLE. The CLI enforces the held-out
    guard *before* calling this function.
    """
    manifest_path = Path(manifest_path)
    base = manifest_path.resolve().parent
    manifest = _read_json(manifest_path)
    entry = load_manifest_entry(manifest_path, image_id)
    if entry.get("human_review_status") != "confirmed":
        raise ValueError("Reference annotations must be explicitly human-reviewed.")
    _, width, height = _manifest_image(manifest_path, entry)
    body_path = _contained_path(base, manifest["official_body_annotation_file"])
    eye_path = _contained_path(base, entry["reviewed_eye_annotation_file"])
    _verify_digest(body_path, manifest["official_body_annotation_sha256"])
    _verify_digest(eye_path, entry["eye_annotation_sha256"])
    coco, via = _read_json(body_path), _read_json(eye_path)
    coco_images = [row for row in coco.get("images", []) if row.get("id") == image_id]
    if len(coco_images) != 1 or (coco_images[0]["width"], coco_images[0]["height"]) != (
        width,
        height,
    ):
        raise ValueError("COCO image metadata is missing, duplicated or inconsistent.")
    body_rows = [row for row in coco.get("annotations", []) if row.get("image_id") == image_id]
    by_id = {row["id"]: row for row in body_rows}
    if len(by_id) != len(body_rows):
        raise ValueError("Duplicate COCO annotation IDs.")
    mapping = entry["animal_annotation_ids"]
    if not isinstance(mapping, dict) or len(set(mapping.values())) != len(mapping):
        raise ValueError("Animal-to-COCO IDs must form a one-to-one mapping.")
    if len(mapping) != entry["animal_count"]:
        raise ValueError("Manifest animal count differs from the annotation ID mapping.")
    references = {}
    for animal_key, annotation_id in mapping.items():
        body = by_id.get(annotation_id)
        if body is None or body.get("iscrowd", 0):
            raise ValueError("A required individual COCO animal annotation is missing.")
        polygons = body.get("segmentation")
        if not isinstance(polygons, list):
            raise ValueError("Only COCO polygon segmentation is supported by this loader.")
        mask = rasterize_polygons(polygons, width, height)
        if not mask.any():
            raise ValueError("A reference animal has an empty rasterized mask.")
        references[animal_key] = {
            "id": annotation_id,
            "mask": mask,
            "eyes": {"left": None, "right": None},
        }
    image_metadata = list(via.get("_via_img_metadata", {}).values())
    if (
        len(image_metadata) != 1
        or image_metadata[0].get("filename") != Path(entry["image_file"]).name
    ):
        raise ValueError("VIA project must contain exactly the requested original image.")
    via_metadata = image_metadata[0]
    valid_labels = {
        f"{animal}_{side}_eye": (animal, side)
        for animal in references
        for side in ("left", "right")
    }
    seen = set()
    for region in via_metadata.get("regions", []):
        attributes, shape = region["region_attributes"], region["shape_attributes"]
        label = attributes.get("eye_label")
        if label not in valid_labels or label in seen:
            raise ValueError("Eye labels must be unique and belong to a known animal/side.")
        if attributes.get("review_status") != "human_reviewed":
            raise ValueError("Unreviewed eye draft cannot be used as an evaluation reference.")
        if shape.get("name") != "polygon":
            raise ValueError("Eye references must be polygons, not points or boxes.")
        xs, ys = shape["all_points_x"], shape["all_points_y"]
        if len(xs) != len(ys):
            raise ValueError("Eye polygon x/y coordinate counts differ.")
        if not all(0 <= x < width and 0 <= y < height for x, y in zip(xs, ys)):
            raise ValueError("Eye polygon vertices must stay inside the original image.")
        polygon = [coordinate for xy in zip(xs, ys) for coordinate in xy]
        mask = rasterize_polygons([polygon], width, height)
        if not mask.any():
            raise ValueError("A reviewed eye polygon has an empty rasterized mask.")
        animal, side = valid_labels[label]
        references[animal]["eyes"][side] = mask
        seen.add(label)
    if len(seen) != entry["eye_count"]:
        raise ValueError("The number of reviewed eye regions differs from the manifest.")
    return list(references.values())


def load_prediction_instances(
    prediction_dir: str | Path,
    manifest_path: str | Path,
    image_id: int,
    result_metadata: Mapping[str, Any] | None = None,
) -> tuple[list[dict], dict]:
    """Load NPZ masks with allow_pickle=False and bind them to the input image.

    result.json must contain animals[].id, image.width/height, and the SHA256 of
    the decoded uint8 RGB pixel bytes in image_rgb_sha256. That pixel hash is
    intentionally different from the manifest's compressed JPG file hash.
    A missing eye key means unavailable; a missing body key is an invalid run.
    """
    directory = Path(prediction_dir)
    result = (
        dict(result_metadata)
        if result_metadata is not None
        else _read_json(directory / "result.json")
    )
    entry = load_manifest_entry(manifest_path, image_id)
    image_path, width, height = _manifest_image(manifest_path, entry)
    if (
        result.get("image", {}).get("width") != width
        or result.get("image", {}).get("height") != height
    ):
        raise ValueError("Prediction image dimensions differ from the selected reference image.")
    with Image.open(image_path) as image:
        rgb_hash = hashlib.sha256(
            np.asarray(image.convert("RGB"), dtype=np.uint8).tobytes()
        ).hexdigest()
    if result.get("image_rgb_sha256") != rgb_hash:
        raise ValueError("Prediction RGB pixel hash does not match the selected original image.")
    animals = result.get("animals")
    if not isinstance(animals, list):
        raise ValueError("result.json must contain an animals list.")
    output, ids, permitted_keys = [], set(), set()
    with np.load(directory / "masks.npz", allow_pickle=False) as archive:
        if len(set(archive.files)) != len(archive.files):
            raise ValueError("Duplicate mask keys in NPZ archive.")
        for animal in animals:
            animal_id = animal["id"]
            if (
                isinstance(animal_id, bool)
                or not isinstance(animal_id, (str, int))
                or animal_id in ids
            ):
                raise ValueError("Prediction IDs must be unique strings or integers.")
            ids.add(animal_id)
            body_key = f"{animal_id}_body"
            if body_key not in archive:
                raise ValueError(f"Missing predicted animal mask: {body_key}.")
            eyes = {}
            for side in ("body", "left", "right"):
                key = f"{animal_id}_{side}"
                permitted_keys.add(key)
                mask = binary_mask(archive[key]).copy() if key in archive else None
                if mask is not None and mask.shape != (height, width):
                    raise ValueError("Prediction masks must have original-image dimensions.")
                if side == "body":
                    body_mask = mask
                else:
                    eyes[side] = mask
            output.append({"id": animal_id, "mask": body_mask, "eyes": eyes})
        if set(archive.files) - permitted_keys:
            raise ValueError("NPZ contains masks without a corresponding result.json animal.")
    return output, result


def verify_frozen_pipeline(
    result_metadata: Mapping[str, Any],
    freeze_path: str | Path,
    repository_root: str | Path,
    manifest_path: str | Path | None = None,
) -> dict:
    """Check frozen configuration/source hashes before opening held-out labels.

    Required freeze fields: pipeline_config_path, pipeline_config_sha256, and
    nonempty source_files_sha256 mapping. When models_manifest_sha256 is present,
    configs/models.json is checked too. Prediction provenance must carry the
    same pipeline_config_sha256. If data_manifest_sha256 is recorded, the data
    manifest is also checked. ``repository_root`` can be a historical source
    snapshot; pass the shared data manifest explicitly in that case. This
    verifies artifacts, not a cryptographic attestation of model execution.
    """
    freeze_file, root = Path(freeze_path), Path(repository_root).resolve()
    if not freeze_file.is_file():
        raise ValueError("Held-out evaluation requires configs/frozen_pipeline.json.")
    frozen = _read_json(freeze_file)
    config_path = _contained_path(root, frozen["pipeline_config_path"])
    _verify_digest(config_path, frozen["pipeline_config_sha256"])
    if result_metadata.get("pipeline_config_sha256") != frozen["pipeline_config_sha256"]:
        raise ValueError("Prediction configuration hash differs from the frozen pipeline.")
    sources = frozen.get("source_files_sha256")
    if not isinstance(sources, dict) or not sources:
        raise ValueError("The frozen pipeline must record nonempty source_files_sha256.")
    for relative, digest in sources.items():
        _verify_digest(_contained_path(root, relative), digest)
    if "models_manifest_sha256" in frozen:
        _verify_digest(root / "configs/models.json", frozen["models_manifest_sha256"])
    if "data_manifest_sha256" in frozen:
        data_manifest = Path(manifest_path) if manifest_path else root / "data/manifest.json"
        _verify_digest(data_manifest, frozen["data_manifest_sha256"])
    return {
        "freeze_file_sha256": sha256_file(freeze_file),
        "pipeline_config_sha256": frozen["pipeline_config_sha256"],
        "verified_source_file_count": len(sources),
        "models_manifest_verified": "models_manifest_sha256" in frozen,
        "data_manifest_verified": "data_manifest_sha256" in frozen,
    }


def verify_historical_run(
    result_metadata: Mapping[str, Any],
    prediction_dir: str | Path,
    image_id: int,
    source_root: str | Path,
    repository_root: str | Path,
    manifest_path: str | Path,
) -> dict:
    """Verify a frozen source snapshot and an exact originally saved run.

    ``source_root/baseline.json`` records the original commit, freeze digest,
    extra snapshot files, and result/NPZ/evaluation digests per image. The
    snapshot freeze must also be byte-identical to the original repository
    freeze. No image or label is opened here. Saved predictions may be copied
    elsewhere, but their bytes must match the archived run; a later inference
    cannot acquire the original held-out status merely by sharing config.
    """
    source_root, root = Path(source_root).resolve(), Path(repository_root).resolve()
    directory = Path(prediction_dir)
    baseline_path = source_root / "baseline.json"
    baseline = _read_json(baseline_path)
    if baseline.get("schema_version") != 1 or not baseline.get("baseline_id"):
        raise ValueError("Unsupported or unnamed historical source snapshot.")
    freeze_path = source_root / "configs/frozen_pipeline.json"
    _verify_digest(freeze_path, baseline.get("freeze_sha256"))
    _verify_digest(root / "configs/frozen_pipeline.json", baseline["freeze_sha256"])
    frozen = _read_json(freeze_path)
    required_sources = {
        f"src/animal_metrology/{name}.py" for name in ("geometry", "evaluation", "reference")
    }
    if not required_sources.issubset(frozen.get("source_files_sha256", {})):
        raise ValueError("Historical freeze must cover all executable evaluation modules.")
    if "data_manifest_sha256" not in frozen:
        raise ValueError("Historical freeze must record the shared data manifest SHA256.")
    validation = verify_frozen_pipeline(result_metadata, freeze_path, source_root, manifest_path)
    for relative, digest in baseline.get("additional_files_sha256", {}).items():
        _verify_digest(_contained_path(source_root, relative), digest)
    record = baseline.get("saved_runs", {}).get(str(image_id))
    if not isinstance(record, dict):
        raise ValueError("Image has no original saved run in this historical snapshot.")
    _verify_digest(directory / "result.json", record.get("result_sha256"))
    _verify_digest(directory / "masks.npz", record.get("masks_sha256"))
    original_evaluation = _contained_path(root, record["prediction_path"]) / "evaluation.json"
    _verify_digest(original_evaluation, record.get("evaluation_sha256"))
    metadata = _read_json(original_evaluation).get("evaluation_metadata", {})
    expected = {
        "image_id": image_id,
        "prediction_result_sha256": record["result_sha256"],
        "prediction_masks_sha256": record["masks_sha256"],
        "manifest_sha256": sha256_file(manifest_path),
        "pipeline_config_sha256": result_metadata.get("pipeline_config_sha256"),
    }
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError("Original evaluation provenance disagrees with the saved run.")
    validation.update(
        {
            "baseline_id": baseline["baseline_id"],
            "baseline_manifest_sha256": sha256_file(baseline_path),
            "source_commit": baseline.get("source_commit"),
            "original_evaluation_sha256": record["evaluation_sha256"],
            "saved_prediction_hashes_verified": True,
            "historical_re_evaluation": True,
            "new_blind_test": False,
        }
    )
    return validation
