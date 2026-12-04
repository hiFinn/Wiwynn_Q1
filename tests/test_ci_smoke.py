"""The deployment smoke check must fail on corrupted exported measurements."""

from __future__ import annotations

import copy
import csv
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path

import pytest
from PIL import Image

SPEC = importlib.util.spec_from_file_location(
    "ci_smoke", Path(__file__).resolve().parents[1] / "scripts" / "ci_smoke.py"
)
smoke = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(smoke)


@pytest.fixture
def artifacts():
    image = Image.new("RGB", (32, 24), "white")
    sample = io.BytesIO()
    image.save(sample, format="PNG")
    result = {
        "image": {"width": 32, "height": 24},
        "image_rgb_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
        "animal_count": 2,
        "status": "complete",
        "completion": {
            "requirements_met": True,
            "detected_animals": 2,
            "measurable_animals": 2,
            "available_right_eye_pairs": 1,
            "missing_requirements": [],
            "scope": "detected_instances_only",
            "accuracy_verified": False,
        },
        "measurements": {
            "coordinate_space": "original_image_pixels",
            "calibration": None,
            "animals": [
                {
                    "animal_id": 1,
                    "left_eye_center": [3, 4],
                    "right_eye_center": [6, 8],
                    "inter_eye_distance_px": 5,
                    "status": "ok",
                },
                {
                    "animal_id": 2,
                    "left_eye_center": [10, 4],
                    "right_eye_center": [10, 16],
                    "inter_eye_distance_px": 12,
                    "status": "ok",
                },
            ],
            "right_eye_pairs": [
                {
                    "animal_a_id": 1,
                    "animal_b_id": 2,
                    "status": "ok",
                    "right_eye_distance_px": math.sqrt(80),
                },
            ],
        },
    }
    rows = [
        ["inter_eye", "1", "1", "5", "px", "ok"],
        ["inter_eye", "2", "2", "12", "px", "ok"],
        ["cross_animal_right_eye", "1", "2", str(math.sqrt(80)), "px", "ok"],
    ]
    result["animals"] = [
        {"id": row["animal_id"], "category": "cat", "eyes": {
            side: {"status": "ok", "mask_path": f"masks/{row['animal_id']}_{side}.png",
                   "centroid_px": list(row[f"{side}_eye_center"])}
            for side in ("left", "right")
        }} for row in result["measurements"]["animals"]
    ]
    return result, rows, sample.getvalue()


def encode_csv(rows):
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(
        ["measurement_type", "animal_a_id", "animal_b_id", "distance_px", "unit", "status"]
    )
    writer.writerows(rows)
    return output.getvalue().encode()


def test_smoke_independently_checks_two_animals_and_three_distances(artifacts):
    result, rows, image = artifacts
    assert smoke.check_measurements(result, encode_csv(rows), image) == {
        "animals": 2,
        "eyes": 4,
        "measurements": 3,
    }


@pytest.mark.parametrize("field", ["inter_eye_distance_px", "right_eye_distance_px"])
def test_smoke_rejects_wrong_distances_even_if_finite(artifacts, field):
    result, rows, image = artifacts
    group = "animals" if field == "inter_eye_distance_px" else "right_eye_pairs"
    result["measurements"][group][0][field] += 1
    with pytest.raises(AssertionError, match="distance"):
        smoke.check_measurements(result, encode_csv(rows), image)


@pytest.mark.parametrize("corruption", ["missing", "duplicate", "distance", "unit"])
def test_smoke_rejects_broken_csv(artifacts, corruption):
    result, rows, image = artifacts
    if corruption == "missing":
        rows.pop()
    elif corruption == "duplicate":
        rows[1] = rows[0]
    elif corruption == "distance":
        rows[-1][3] = "NaN"
    else:
        rows[0][4] = "mm"
    with pytest.raises(AssertionError, match="CSV"):
        smoke.check_measurements(result, encode_csv(rows), image)


def test_smoke_rejects_substituted_input_pixels(artifacts):
    result, rows, image = artifacts
    result["image_rgb_sha256"] = "0" * 64
    with pytest.raises(AssertionError, match="original development-image pixels"):
        smoke.check_measurements(result, encode_csv(rows), image)


def test_smoke_rejects_silent_missing_eye(artifacts):
    result, rows, image = artifacts
    result["measurements"]["animals"][0]["left_eye_center"] = None
    with pytest.raises(AssertionError, match="centroid|Missing left_eye_center"):
        smoke.check_measurements(result, encode_csv(rows), image)


@pytest.mark.parametrize("corruption", ["status", "requirements", "count", "accuracy"])
def test_smoke_rejects_false_completion_claims(artifacts, corruption):
    result, rows, image = artifacts
    if corruption == "status":
        result["status"] = "ok"
    elif corruption == "requirements":
        result["completion"]["requirements_met"] = False
    elif corruption == "count":
        result["completion"]["measurable_animals"] = 1
    else:
        result["completion"]["accuracy_verified"] = True
    with pytest.raises(AssertionError):
        smoke.check_measurements(result, encode_csv(rows), image)


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "1e400"])
def test_strict_json_rejects_nonfinite_and_overflow(value):
    with pytest.raises(ValueError):
        smoke.strict_json(f'{{"distance_px":{value}}}'.encode())


@pytest.mark.parametrize("url", ["https://example.org", "http://example.org", "file:///tmp"])
def test_smoke_credentials_are_limited_to_loopback(url):
    with pytest.raises(AssertionError, match="local HTTP server"):
        smoke.SmokeClient(url, "test", "test", 1)


def test_smoke_traverses_authenticated_api_and_both_known_regressions(artifacts):
    result, rows, sample = artifacts
    paths = {
        "overlay_url": "/api/results/test/overlay.png",
        "csv_url": "/api/results/test/measurements.csv",
        "result_url": "/api/results/test/result.json",
    }
    recorded = []

    class Client:
        def wait_ready(self):
            pass

        def request(self, path, method="GET", **kwargs):
            recorded.append((path, method, kwargs))
            if kwargs.get("expected") == 401:
                return b'{"detail":"Unauthorized"}'
            response = {
                "/": b"<html>interface</html>",
                "/openapi.json": b'{"openapi":"3.1.0"}',
                "/api/samples": json.dumps({"samples": [
                    {"id": sample_id, "role": "known_development_regression"}
                    for sample_id in smoke.SAMPLE_IDS
                ]}).encode(),
                "/api/samples/555705/image": sample,
                "/api/analyze/sample/555705": json.dumps(
                    {"result": copy.deepcopy(result), "artifacts": paths}
                ).encode(),
                paths["result_url"]: json.dumps(result).encode(),
                paths["csv_url"]: encode_csv(rows),
                paths["overlay_url"]: sample,
                "/health": b'{"inference_initialized":true,"busy":false}',
            }
            response["/api/samples/333772/image"] = sample
            response["/api/analyze/sample/333772"] = response["/api/analyze/sample/555705"]
            return response[path]

    report = smoke.run_smoke(Client())
    assert report["status"] == "ok"
    assert report["samples"] == [
        {"sample_id": sample_id, "animals": 2, "eyes": 4, "measurements": 3}
        for sample_id in smoke.SAMPLE_IDS
    ]
    assert [(path, method) for path, method, _ in recorded if method == "POST"] == [
        ("/api/analyze/sample/555705", "POST"),
        ("/api/analyze/sample/333772", "POST"),
    ]
    assert any(options.get("token") for _, _, options in recorded)
    assert any(
        path == paths["result_url"] and options.get("auth") is False
        for path, _, options in recorded
    )


@pytest.mark.parametrize("field", ["mask", "guidance", "extra_animal"])
def test_smoke_rejects_missing_eye_masks_unresolved_instances_or_extra_animals(artifacts, field):
    result, rows, sample = artifacts
    if field == "mask":
        result["animals"][0]["eyes"]["left"]["mask_path"] = None
    elif field == "guidance":
        result["instance_guidance"] = {"status": "unresolved", "unmatched_heads": [2]}
    else:
        result["measurements"]["animals"].append(copy.deepcopy(result["measurements"]["animals"][0]))
    with pytest.raises(AssertionError):
        smoke.check_measurements(result, encode_csv(rows), sample)
