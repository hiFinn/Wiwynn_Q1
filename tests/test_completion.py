"""Completeness is stricter than per-detected-animal eye coverage."""

from __future__ import annotations

import json
from copy import deepcopy
from itertools import combinations
from math import dist
from pathlib import Path

import pytest

from animal_metrology.completion import assess_completion


def measurements_for(eye_pairs):
    animals = [
        {
            "animal_id": f"animal_{index + 1}",
            "left_eye_center": left,
            "right_eye_center": right,
            "inter_eye_distance_px": dist(left, right)
            if left is not None and right is not None else None,
            "status": "ok" if left is not None and right is not None else "unavailable",
        }
        for index, (left, right) in enumerate(eye_pairs)
    ]
    pairs = []
    for first, second in combinations(animals, 2):
        left, right = first["right_eye_center"], second["right_eye_center"]
        valid = left is not None and right is not None
        pairs.append(
            {
                "animal_a_id": first["animal_id"],
                "animal_b_id": second["animal_id"],
                "right_eye_distance_px": dist(left, right) if valid else None,
                "status": "ok" if valid else "unavailable",
            }
        )
    return {"animals": animals, "right_eye_pairs": pairs}


VISIBLE = ([3.0, 4.0], [6.0, 8.0])
OTHER_VISIBLE = ([10.0, 4.0], [10.0, 16.0])


@pytest.mark.parametrize(
    ("eyes", "status", "measurable", "pairs", "missing"),
    [
        ([], "no_supported_animals", 0, 0,
         ["insufficient_animals", "no_valid_right_eye_pair"]),
        ([VISIBLE], "insufficient_animals", 1, 0,
         ["insufficient_animals", "no_valid_right_eye_pair"]),
        ([(None, None)], "insufficient_animals", 0, 0,
         ["insufficient_animals", "missing_inter_eye_measurements", "no_valid_right_eye_pair"]),
        ([VISIBLE, OTHER_VISIBLE], "complete", 2, 1, []),
        ([(None, VISIBLE[1]), OTHER_VISIBLE], "partial", 1, 1,
         ["missing_inter_eye_measurements"]),
        ([(None, VISIBLE[1]), (None, OTHER_VISIBLE[1])], "partial", 0, 1,
         ["missing_inter_eye_measurements"]),
        ([(VISIBLE[0], None), OTHER_VISIBLE], "partial", 1, 0,
         ["missing_inter_eye_measurements", "no_valid_right_eye_pair"]),
        ([VISIBLE, OTHER_VISIBLE, (None, [20.0, 20.0])], "partial", 2, 3,
         ["missing_inter_eye_measurements"]),
        ([(None, None), (None, None)], "unmeasurable", 0, 0,
         ["missing_inter_eye_measurements", "no_valid_right_eye_pair"]),
        ([([0.0, 0.0], [0.0, 0.0]), ([0.0, 0.0], [0.0, 0.0])], "complete", 2, 1, []),
    ],
)
def test_completion_requires_two_animals_all_inter_eye_distances_and_a_right_pair(
    eyes, status, measurable, pairs, missing
):
    measurements = measurements_for(eyes)
    original = deepcopy(measurements)
    result = assess_completion(measurements)
    assert result["status"] == status
    assert result["completion"] == {
        "requirements_met": status == "complete",
        "minimum_animals": 2,
        "detected_animals": len(eyes),
        "measurable_animals": measurable,
        "available_right_eye_pairs": pairs,
        "missing_requirements": missing,
        "scope": "detected_instances_only",
        "accuracy_verified": False,
    }
    assert "不代表分割或量測準確" in result["warnings"][-2]
    assert "未偵測動物未知" in result["warnings"][-1]
    assert len(result["warnings"]) == len(missing) + 2
    assert measurements == original


def test_missing_right_pair_cannot_be_hidden_by_full_eye_coverage():
    measurements = measurements_for([VISIBLE, OTHER_VISIBLE])
    measurements["right_eye_pairs"] = []
    measurements["coverage"] = {
        "inter_eye": {"fraction": 1.0, "available": 2, "expected": 2},
        "cross_animal_right_eye": {"fraction": 1.0, "available": 1, "expected": 1},
    }
    result = assess_completion(measurements)
    assert result["status"] == "partial"
    assert result["completion"]["requirements_met"] is False
    assert result["completion"]["missing_requirements"] == ["no_valid_right_eye_pair"]


@pytest.mark.parametrize("value", [None, float("nan"), float("inf"), -1.0, True, "5.0"])
def test_invalid_distance_never_counts_as_a_completed_animal(value):
    measurements = measurements_for([VISIBLE, OTHER_VISIBLE])
    measurements["animals"][0]["inter_eye_distance_px"] = value
    result = assess_completion(measurements)
    assert result["status"] == "partial"
    assert result["completion"]["measurable_animals"] == 1
    assert result["completion"]["accuracy_verified"] is False


def test_an_eye_center_must_exist_even_when_a_distance_was_reported():
    measurements = measurements_for([VISIBLE, OTHER_VISIBLE])
    measurements["animals"][0]["right_eye_center"] = None
    result = assess_completion(measurements)
    assert result["completion"]["measurable_animals"] == 1
    assert result["completion"]["available_right_eye_pairs"] == 0


def test_duplicate_pair_does_not_inflate_available_pair_count():
    measurements = measurements_for([VISIBLE, OTHER_VISIBLE])
    measurements["right_eye_pairs"] *= 2
    assert assess_completion(measurements)["completion"]["available_right_eye_pairs"] == 1


def test_saved_second_image_is_insufficient_despite_legacy_full_eye_coverage():
    # Read only the previously saved measurement output. Do not infer, view the
    # held-out image, load reference labels, or rewrite historical artifacts.
    path = Path(__file__).resolve().parents[1] / "results/held_out/333772/result.json"
    original_bytes = path.read_bytes()
    historical = json.loads(original_bytes)
    assert historical["schema_version"] == "1.0"
    assert historical["status"] == "ok"
    assert historical["measurements"]["coverage"]["inter_eye"]["fraction"] == 1.0
    result = assess_completion(historical["measurements"])
    assert result["status"] == "insufficient_animals"
    assert result["completion"]["requirements_met"] is False
    assert result["completion"]["detected_animals"] == 1
    assert result["completion"]["measurable_animals"] == 1
    assert result["completion"]["available_right_eye_pairs"] == 0
    assert result["completion"]["missing_requirements"] == [
        "insufficient_animals", "no_valid_right_eye_pair",
    ]
    assert path.read_bytes() == original_bytes


@pytest.mark.parametrize(
    ("audit", "missing"),
    [
        ({"status": "unresolved", "unresolved_groups": [{"source_body_index": 2}],
          "unmatched_heads": []}, ["unresolved_body_instances"]),
        ({"status": "unresolved", "unresolved_groups": [],
          "unmatched_heads": [{"head_index": 2}]}, ["unmatched_head_candidates"]),
        ({"status": "unresolved", "unresolved_groups": [{"source_body_index": 2}],
          "unmatched_heads": [{"head_index": 4}]},
         ["unresolved_body_instances", "unmatched_head_candidates"]),
        ({"status": "unresolved", "unresolved_groups": [], "unmatched_heads": []},
         ["unresolved_body_instances"]),
    ],
)
def test_two_measurable_animals_do_not_hide_unresolved_detection_evidence(audit, missing):
    measurements = measurements_for([VISIBLE, OTHER_VISIBLE])
    original = deepcopy(audit)
    result = assess_completion(measurements, instance_guidance=audit)
    assert result["status"] == "partial"
    assert result["completion"]["requirements_met"] is False
    assert result["completion"]["measurable_animals"] == 2
    assert result["completion"]["available_right_eye_pairs"] == 1
    assert result["completion"]["missing_requirements"] == missing
    assert audit == original


@pytest.mark.parametrize("status", ["disabled", "ok"])
def test_resolved_or_disabled_guidance_does_not_change_legacy_completion(status):
    measurements = measurements_for([VISIBLE, OTHER_VISIBLE])
    audit = {"enabled": status != "disabled", "status": status,
             "unresolved_groups": [], "unmatched_heads": []}
    assert assess_completion(measurements, audit) == assess_completion(measurements)
