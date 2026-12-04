"""End-to-end artifact contracts with deterministic masks, no AI weights."""

from __future__ import annotations

import csv
import hashlib
import json
from copy import deepcopy

import numpy as np
import pytest
from PIL import Image

from animal_metrology.geometry import measure_animals
from animal_metrology.service import (
    CSV_FIELDS,
    AnalysisService,
    measurement_rows,
    render_overlay,
    write_measurements_csv,
)


def dot(x, y, shape=(80, 100)):
    mask = np.zeros(shape, bool)
    mask[y, x] = True
    return mask


def animals_with_a_missing_left_eye():
    animals = []
    specs = [
        ("animal_1", [0.0, 0.0, 40.0, 60.0], (10, 20), (13, 24)),
        ("animal_2", [45.0, 0.0, 90.0, 60.0], None, (53, 24)),
    ]
    for animal_id, bbox, left, right in specs:
        body = np.zeros((80, 100), bool)
        x1, y1, x2, y2 = map(int, bbox)
        body[y1:y2, x1:x2] = True
        eyes = {
            side: dot(*point) if point is not None else None
            for side, point in (("left", left), ("right", right))
        }
        animals.append(
            {
                "id": animal_id,
                "category": "cat",
                "bbox": bbox,
                "score": 0.9,
                "mask": body,
                "eyes": eyes,
                "eye_details": {
                    side: {
                        "status": "ok" if mask is not None else "unmeasurable",
                        "reason": None if mask is not None else "no_valid_eye_mask",
                        "pose_response_score": 0.8,
                    }
                    for side, mask in eyes.items()
                },
                "pose": {"keypoints": [], "scores": [], "keypoint_names": []},
            }
        )
    return animals


def test_flat_rows_preserve_missing_values_and_valid_right_eye_pair():
    measurements = measure_animals(animals_with_a_missing_left_eye())
    rows = measurement_rows(measurements)
    assert len(rows) == 3
    assert rows[0]["distance_px"] == 5.0
    assert rows[1]["x1_px"] is None and rows[1]["y1_px"] is None
    assert rows[1]["x2_px"] == 53.0 and rows[1]["distance_px"] is None
    assert rows[1]["status"] == "unavailable"
    pair = rows[2]
    assert pair["measurement_type"] == "cross_animal_right_eye"
    assert pair["eye_a"] == pair["eye_b"] == "right"
    assert pair["distance_px"] == 40.0 and pair["status"] == "ok"


def test_csv_distinguishes_missing_values_from_legitimate_zero(tmp_path):
    animals = animals_with_a_missing_left_eye()
    animals[0]["eyes"] = {"left": dot(0, 0), "right": dot(0, 0)}
    animals[1]["eyes"]["right"] = None
    path = tmp_path / "measurements.csv"
    write_measurements_csv(path, measure_animals(animals))
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        assert reader.fieldnames == CSV_FIELDS
    assert rows[0]["distance_px"] == "0.0"
    assert rows[0]["x1_px"] == rows[0]["y1_px"] == "0.0"
    for row in rows[1:]:
        assert row["distance_px"] == ""
        assert row["status"] == "unavailable" and row["reason"]
    assert rows[1]["x1_px"] == rows[1]["x2_px"] == ""
    assert rows[2]["x1_px"] == "0.0" and rows[2]["x2_px"] == ""
    assert "nan" not in path.read_text(encoding="utf-8").lower()


def test_overlay_retains_source_dimensions_and_does_not_modify_pixels_or_masks():
    image = Image.new("RGB", (100, 80), (32, 64, 96))
    animals = animals_with_a_missing_left_eye()
    original_bytes = image.tobytes()
    original_masks = {a["id"]: a["mask"].copy() for a in animals}
    overlay = render_overlay(image, animals, measure_animals(animals))
    assert overlay.size == image.size and overlay.mode == "RGB"
    assert overlay.tobytes() != original_bytes
    assert image.tobytes() == original_bytes
    for animal in animals:
        np.testing.assert_array_equal(animal["mask"], original_masks[animal["id"]])


class FakePipeline:
    config_sha256 = "a" * 64
    model_info = {"body": "synthetic-test-only", "inference_inputs": "image pixels only"}

    def __init__(self, animals):
        self.animals = animals
        self.received = None

    def predict(self, rgb):
        assert rgb.dtype == np.uint8 and rgb.flags.writeable
        self.received = rgb.copy()
        return deepcopy(self.animals)


def service_without_weights(animals):
    service = AnalysisService.__new__(AnalysisService)
    service.pipeline = FakePipeline(animals)
    return service


def reject_non_json_constant(value):
    raise AssertionError(f"Non-standard JSON constant {value}")


def test_analyze_exports_original_frame_masks_strict_json_and_pixel_hash(tmp_path):
    yy, xx = np.indices((80, 100))
    rgb = np.stack((xx, yy, np.full_like(xx, 90)), axis=-1).astype(np.uint8)
    image = Image.fromarray(rgb)
    animals = animals_with_a_missing_left_eye()
    service = service_without_weights(animals)
    result = service.analyze(image, tmp_path / "run")
    output = tmp_path / "run"
    saved = json.loads(
        (output / "result.json").read_text(encoding="utf-8"),
        parse_constant=reject_non_json_constant,
    )
    assert result == saved
    assert saved["status"] == "partial" and saved["animal_count"] == 2
    assert saved["image"] == {"width": 100, "height": 80}
    assert saved["image_rgb_sha256"] == hashlib.sha256(rgb.tobytes()).hexdigest()
    assert saved["pipeline_config_sha256"] == "a" * 64
    assert saved["inference_seconds"] >= 0
    np.testing.assert_array_equal(service.pipeline.received, rgb)
    assert image.tobytes() == rgb.tobytes()
    assert saved["animals"][1]["eyes"]["left"]["mask_path"] is None
    assert saved["animals"][1]["eyes"]["left"]["centroid_px"] is None
    assert saved["measurements"]["animals"][1]["inter_eye_distance_px"] is None

    expected_masks = {}
    for animal in animals:
        expected_masks[f"{animal['id']}_body"] = animal["mask"]
        for side, mask in animal["eyes"].items():
            if mask is not None:
                expected_masks[f"{animal['id']}_{side}"] = mask
    with np.load(output / "masks.npz", allow_pickle=False) as masks:
        assert set(masks.files) == set(expected_masks)
        assert "animal_2_left" not in masks.files
        for name, expected in expected_masks.items():
            assert masks[name].dtype == bool
            assert masks[name].shape == (80, 100)
            np.testing.assert_array_equal(masks[name], expected)
            with Image.open(output / "masks" / f"{name}.png") as png:
                assert png.size == image.size
                np.testing.assert_array_equal(np.array(png), expected.astype(np.uint8) * 255)
    with Image.open(output / "overlay.png") as overlay:
        assert overlay.size == image.size
    for artifact in saved["artifacts"].values():
        assert (output / artifact).is_file()
    with (output / "measurements.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3 and rows[1]["distance_px"] == ""


def test_analyze_no_animals_has_explicit_status_and_valid_empty_exports(tmp_path):
    image = Image.new("RGB", (100, 80))
    result = service_without_weights([]).analyze(image, tmp_path)
    assert result["status"] == "no_supported_animals"
    assert result["animals"] == []
    assert result["measurements"]["coverage"]["inter_eye"]["fraction"] is None
    with np.load(tmp_path / "masks.npz", allow_pickle=False) as masks:
        assert masks.files == []
    with (tmp_path / "measurements.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert list(reader) == [] and reader.fieldnames == CSV_FIELDS


def test_analyze_cannot_persist_nonfinite_numbers_as_json(tmp_path):
    animals = animals_with_a_missing_left_eye()
    animals[0]["score"] = float("nan")
    with pytest.raises(ValueError, match="JSON compliant"):
        service_without_weights(animals).analyze(Image.new("RGB", (100, 80)), tmp_path)
    assert not (tmp_path / "result.json").exists()
