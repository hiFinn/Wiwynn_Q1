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
    assert saved["schema_version"] == "1.1"
    assert saved["status"] == "partial" and saved["animal_count"] == 2
    assert saved["completion"]["requirements_met"] is False
    assert saved["completion"]["measurable_animals"] == 1
    assert saved["completion"]["available_right_eye_pairs"] == 1
    assert saved["completion"]["missing_requirements"] == ["missing_inter_eye_measurements"]
    assert saved["completion"]["accuracy_verified"] is False
    assert "未驗證準確度" in saved["warnings"][-2]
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
    assert result["completion"]["requirements_met"] is False
    assert result["completion"]["detected_animals"] == 0
    assert result["completion"]["missing_requirements"] == [
        "insufficient_animals", "no_valid_right_eye_pair",
    ]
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


def test_analyze_one_animal_with_both_eyes_is_insufficient_not_complete(tmp_path):
    animals = animals_with_a_missing_left_eye()[:1]
    result = service_without_weights(animals).analyze(Image.new("RGB", (100, 80)), tmp_path)
    assert result["measurements"]["coverage"]["inter_eye"]["fraction"] == 1.0
    assert result["status"] == "insufficient_animals"
    assert result["completion"]["requirements_met"] is False
    assert result["completion"]["measurable_animals"] == 1
    assert result["completion"]["available_right_eye_pairs"] == 0
    assert "至少需要 2 隻" in result["warnings"][0]
    persisted = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert persisted["completion"] == result["completion"]
    assert persisted["warnings"] == result["warnings"]


def test_analyze_two_complete_animals_still_does_not_claim_accuracy(tmp_path):
    animals = animals_with_a_missing_left_eye()
    animals[1]["eyes"]["left"] = dot(50, 20)
    animals[1]["eye_details"]["left"].update(status="ok", reason=None)
    result = service_without_weights(animals).analyze(Image.new("RGB", (100, 80)), tmp_path)
    assert result["status"] == "complete"
    assert result["completion"]["requirements_met"] is True
    assert result["completion"]["measurable_animals"] == 2
    assert result["completion"]["available_right_eye_pairs"] == 1
    assert result["completion"]["missing_requirements"] == []
    assert result["completion"]["scope"] == "detected_instances_only"
    assert result["completion"]["accuracy_verified"] is False
    assert len(result["warnings"]) == 2


def test_analyze_right_pair_without_any_inter_eye_distance_is_partial(tmp_path):
    animals = animals_with_a_missing_left_eye()
    animals[0]["eyes"]["left"] = None
    animals[0]["eye_details"]["left"].update(status="unmeasurable", reason="no_valid_eye_mask")
    result = service_without_weights(animals).analyze(Image.new("RGB", (100, 80)), tmp_path)
    assert result["status"] == "partial"
    assert result["completion"]["measurable_animals"] == 0
    assert result["completion"]["available_right_eye_pairs"] == 1
    assert result["completion"]["requirements_met"] is False


@pytest.mark.parametrize("unresolved_key", ["unresolved_groups", "unmatched_heads"])
def test_guidance_audit_blocks_complete_and_preserves_body_and_head_geometry(
    tmp_path, unresolved_key,
):
    animals = animals_with_a_missing_left_eye()
    animals[1]["eyes"]["left"] = dot(50, 20)
    animals[1]["eye_details"]["left"].update(status="ok", reason=None)
    animals[0].update(
        head_bbox=[5.0, 10.0, 20.0, 30.0],
        pose_bbox=[5.0, 10.0, 20.0, 30.0],
        instance_guidance={"status": "resolved", "source_body_index": 0},
    )
    service = service_without_weights(animals)
    service.pipeline.instance_guidance = {
        "enabled": True, "status": "unresolved", "unresolved_groups": [],
        "unmatched_heads": [], "head_candidates": [], "associations": [], "body_groups": [],
    }
    service.pipeline.instance_guidance[unresolved_key] = [{"reason": "synthetic-test-only"}]
    result = service.analyze(Image.new("RGB", (100, 80)), tmp_path)
    saved = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert saved == result
    assert result["status"] == "partial"
    assert result["completion"]["requirements_met"] is False
    assert result["completion"]["measurable_animals"] == 2
    assert result["instance_guidance"] == service.pipeline.instance_guidance
    assert result["animals"][0]["bbox"] == animals[0]["bbox"]
    assert result["animals"][0]["head_bbox"] == animals[0]["head_bbox"]
    assert result["animals"][0]["pose_bbox"] == animals[0]["pose_bbox"]
    assert result["animals"][0]["instance_guidance"] == animals[0]["instance_guidance"]
    service.pipeline.instance_guidance[unresolved_key].clear()
    assert len(result["instance_guidance"][unresolved_key]) == 1


def test_unresolved_body_keeps_mask_but_has_no_fabricated_eye_artifacts(tmp_path):
    animals = animals_with_a_missing_left_eye()
    animals[1]["eyes"]["left"] = dot(50, 20)
    animals[1]["eye_details"]["left"].update(status="ok", reason=None)
    unresolved = deepcopy(animals[0])
    unresolved.update(id="animal_3", eyes={"left": None, "right": None})
    unresolved["instance_guidance"] = {
        "status": "unresolved", "reason": "multi_head_split_unresolved",
    }
    unresolved["pose"] = {"keypoints": [], "scores": [], "keypoint_names": [],
                          "status": "unresolved", "reason": "multi_head_split_unresolved"}
    for detail in unresolved["eye_details"].values():
        detail.update(status="unmeasurable", reason="multi_head_split_unresolved")
    service = service_without_weights([*animals, unresolved])
    service.pipeline.instance_guidance = {
        "enabled": True, "status": "unresolved", "unmatched_heads": [],
        "unresolved_groups": [{"source_body_index": 2, "head_indices": [2, 3],
                               "reason": "multi_head_split_unresolved"}],
    }
    result = service.analyze(Image.new("RGB", (100, 80)), tmp_path)
    assert result["status"] == "partial"
    assert result["completion"]["measurable_animals"] == 2
    assert "unresolved_body_instances" in result["completion"]["missing_requirements"]
    for side in ("left", "right"):
        detail = result["animals"][2]["eyes"][side]
        assert detail["mask_path"] is None and detail["centroid_px"] is None
        assert detail["reason"] == "multi_head_split_unresolved"
    with np.load(tmp_path / "masks.npz", allow_pickle=False) as masks:
        assert "animal_3_body" in masks.files
        assert "animal_3_left" not in masks.files and "animal_3_right" not in masks.files
