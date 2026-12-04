"""Synthetic instance ownership and split decisions, independent of checkpoints."""

from __future__ import annotations

import json

import numpy as np
import pytest

from animal_metrology.head_guidance import (
    associate_heads,
    build_split_prompt,
    refine_instances,
    select_split_candidate,
)

SHAPE = (40, 80)
HEADS = [[4, 4, 12, 12], [44, 4, 52, 12]]


def body(box=(0, 0, 70, 35), *, score=0.9, category="cat"):
    mask = np.zeros(SHAPE, bool)
    x0, y0, x1, y1 = box
    mask[y0:y1, x0:x1] = True
    return {"bbox": list(box), "mask": mask, "score": score, "category": category}


def raw_heads(boxes=HEADS):
    return {"boxes": boxes, "scores": [0.9] * len(boxes), "labels": ["cat head"] * len(boxes)}


def no_segmenter(prompt):
    pytest.fail("ordinary bodies must not trigger the body SAM")


def split_masks():
    first = body((0, 0, 25, 30))["mask"]
    second = body((40, 0, 65, 30))["mask"]
    return first, second


def test_two_heads_can_own_one_body_but_each_head_has_only_one_owner():
    broad, narrow = body(), body((0, 0, 30, 35), score=0.8)
    result = associate_heads([broad, narrow], HEADS, SHAPE)
    assert result["head_to_body"] == [1, 0]  # Smaller body wins an otherwise equal overlap.
    assert result["body_to_heads"] == [[1], [0]]
    assert len(result["pairs"]) == 4
    merged = associate_heads([broad], HEADS, SHAPE)
    assert merged["body_to_heads"] == [[0, 1]]


def test_specific_body_keeps_head_despite_lower_coverage_and_prevents_duplicate_split():
    fused = body()
    specific = body((0, 0, 30, 35), score=0.8)
    # Imperfect segmentation covers 75% of this head box but includes its center.
    # The much larger fused foreground covers 100%, including both head centers.
    specific["mask"][4:6, 4:12] = False
    result, audit = refine_instances([fused, specific], raw_heads(), SHAPE, no_segmenter)
    assert len(result) == 2
    assert audit["associations"]["head_to_body"] == [1, 0]
    assert audit["associations"]["body_to_heads"] == [[1], [0]]
    competing = [pair for pair in audit["associations"]["pairs"] if pair["head_index"] == 0]
    assert all(pair["center_in_mask"] for pair in competing)
    assert [pair["mask_coverage"] for pair in competing] == [1.0, 0.75]
    assert result[0]["mask"] is fused["mask"] and result[1]["mask"] is specific["mask"]
    assert all(group["status"] == "head_guided" for group in audit["body_groups"])


def test_association_center_and_coverage_are_independent_paths_and_threshold_is_inclusive():
    centered = body((0, 0, 1, 1))
    centered["mask"][:] = False
    centered["mask"][8, 8] = True
    covered = body((4, 4, 12, 8))  # Exactly half the head box, excluding its center.
    result = associate_heads([covered, centered], [HEADS[0]], SHAPE)
    assert all(pair["eligible"] for pair in result["pairs"])
    assert result["pairs"][0]["mask_coverage"] == 0.5
    assert result["head_to_body"] == [1]  # Center inclusion takes precedence over coverage.
    covered["mask"][4, 4] = False
    assert associate_heads([covered], [HEADS[0]], SHAPE)["head_to_body"] == [None]


def test_association_ties_use_body_score_then_input_order():
    assert associate_heads([body(score=0.7), body(score=0.9)], HEADS, SHAPE)["head_to_body"] == [1, 1]
    assert associate_heads([body(), body()], HEADS, SHAPE)["head_to_body"] == [0, 0]


def test_no_head_keeps_body_and_does_not_invent_pose_box():
    source = body()
    result, audit = refine_instances([source], raw_heads([]), SHAPE, no_segmenter)
    assert result[0]["mask"] is source["mask"] and result[0]["bbox"] == source["bbox"]
    assert "pose_bbox" not in result[0] and "instance_guidance" not in source
    assert result[0]["instance_guidance"]["status"] == "body_retained"
    assert audit["unresolved_groups"] == audit["unmatched_heads"] == []


def test_one_head_keeps_body_shape_and_uses_separate_pose_box():
    source = body()
    result, audit = refine_instances([source], raw_heads([HEADS[0]]), SHAPE, no_segmenter)
    assert result[0]["mask"] is source["mask"]
    assert result[0]["bbox"] == source["bbox"]
    assert result[0]["pose_bbox"] == result[0]["head_bbox"] == HEADS[0]
    assert audit["status"] == "ok" and audit["body_groups"][0]["status"] == "head_guided"


def test_unmatched_head_is_audited_without_creating_body_or_loading_sam():
    source = body((0, 0, 30, 35))
    result, audit = refine_instances([source], raw_heads(), SHAPE, no_segmenter)
    assert len(result) == 1 and audit["status"] == "unresolved"
    assert audit["unmatched_heads"][0]["bbox"] == HEADS[1]
    assert audit["unmatched_heads"][0]["reason"] == "no_eligible_body_mask"
    assert audit["unresolved_groups"] == []


def test_no_body_keeps_head_as_unmatched_instead_of_fabricating_an_instance():
    result, audit = refine_instances([], raw_heads(), SHAPE, no_segmenter)
    assert result == [] and len(audit["unmatched_heads"]) == 2


def test_cat_heads_are_never_applied_to_another_species():
    dog = body(category="dog")
    result, audit = refine_instances([dog], raw_heads(), SHAPE, no_segmenter)
    assert result[0]["mask"] is dog["mask"] and "pose_bbox" not in result[0]
    assert audit["associations"]["body_to_heads"] == [[]]
    assert len(audit["unmatched_heads"]) == 2


def test_multi_head_outer_box_is_omitted_and_all_other_heads_are_negative():
    candidates = [{"index": 7, "bbox": [0, 0, 70, 35]}]
    prompt = build_split_prompt(1, HEADS, candidates, SHAPE)
    assert prompt["point_coords"] == [[48, 8], [8, 8]]
    assert prompt["point_labels"] == [1, 0]
    assert prompt["box"] is None
    assert prompt["proposed_outer_candidate_index"] == 7
    assert prompt["head_indices_inside_proposed_outer"] == [0, 1]
    assert prompt["box_omission_reason"] == "outer_contains_multiple_heads"


def test_smallest_unambiguous_outer_is_used_and_no_outer_has_explicit_reason():
    candidates = [{"index": 0, "bbox": [0, 0, 70, 35]},
                  {"index": 1, "bbox": [1, 1, 20, 20]}]
    prompt = build_split_prompt(0, HEADS, candidates, SHAPE)
    assert prompt["box"] == [1, 1, 20, 20]
    assert prompt["box_omission_reason"] is None
    assert build_split_prompt(0, HEADS, [], SHAPE)["box_omission_reason"] == "no_containing_outer"


def test_candidate_must_obey_positive_negative_and_size_before_score_ranking():
    valid, wrong_head = split_masks()
    equal_to_head = body(tuple(HEADS[0]))["mask"]
    masks = np.stack([body()["mask"], wrong_head, equal_to_head, valid, valid])
    result = select_split_candidate(masks, [0.99, 0.98, 0.97, np.nan, 0.7], 0, HEADS, SHAPE)
    assert result["selected_index"] == 4
    reasons = [candidate["rejection_reasons"] for candidate in result["candidates"]]
    assert "negative_head_center_included" in reasons[0]
    assert "positive_head_center_excluded" in reasons[1]
    assert "mask_not_larger_than_head_box" in reasons[2]
    assert reasons[3] == ["nonfinite_sam_score"]
    json.dumps(result, allow_nan=False)  # Unusable scores are null, never NaN in the audit.


def test_candidate_selection_uses_highest_valid_score_and_preserves_tie_order():
    first, _ = split_masks()
    result = select_split_candidate(np.stack([first] * 3), [0.6, 0.9, 0.9], 0, HEADS, SHAPE)
    assert result["selected_index"] == 1
    assert select_split_candidate(np.empty((0, *SHAPE), bool), [], 0, HEADS, SHAPE)["selected_index"] is None


def test_successful_group_replaces_body_with_separate_masks_and_head_pose_boxes():
    masks = split_masks()
    source = body()
    source["mask"].setflags(write=False)
    calls = []

    def segment(prompt):
        calls.append(prompt)
        return masks[prompt["head_index"]][None], [0.8]

    result, audit = refine_instances([source], raw_heads(), SHAPE, segment)
    assert len(result) == 2 and len(calls) == 2
    assert result[0]["bbox"] == [0, 0, 25, 30]
    assert result[1]["bbox"] == [40, 0, 65, 30]
    for index, row in enumerate(result):
        np.testing.assert_array_equal(row["mask"], masks[index])
        assert row["pose_bbox"] == HEADS[index]
        assert row["instance_guidance"]["status"] == "split"
    assert source["bbox"] == [0, 0, 70, 35] and "pose_bbox" not in source
    assert audit["status"] == "ok" and not audit["unresolved_groups"]
    json.dumps(audit, allow_nan=False)


@pytest.mark.parametrize("available", [[], [0]])
def test_failed_or_partial_split_keeps_exactly_one_original_unresolved_body(available):
    masks = split_masks()
    source = body()

    def segment(prompt):
        index = prompt["head_index"]
        mask = masks[index] if index in available else np.zeros(SHAPE, bool)
        return mask[None], [0.9]

    result, audit = refine_instances([source], raw_heads(), SHAPE, segment)
    assert len(result) == 1 and result[0]["mask"] is source["mask"]
    assert result[0]["bbox"] == source["bbox"] and "pose_bbox" not in result[0]
    assert result[0]["instance_guidance"]["status"] == "unresolved"
    assert audit["status"] == "unresolved"
    assert audit["unresolved_groups"][0]["unavailable_head_indices"] == [
        index for index in range(2) if index not in available
    ]
    assert len(audit["body_groups"][0]["split_prompts"]) == 2


def test_split_checks_other_heads_even_when_they_belong_to_another_body():
    third_head = [70, 4, 78, 12]
    boxes = [*HEADS, third_head]
    prompt = build_split_prompt(0, boxes, [], SHAPE)
    assert prompt["point_labels"] == [1, 0, 0]
    mask = split_masks()[0]
    mask[8, 74] = True
    result = select_split_candidate(mask[None], [0.9], 0, boxes, SHAPE)
    assert result["selected_index"] is None


@pytest.mark.parametrize("bad_mask", [np.zeros((20, 20), bool), np.zeros(SHAPE, np.uint8)])
def test_association_rejects_wrong_mask_coordinates_or_dtype(bad_mask):
    source = body()
    source["mask"] = bad_mask
    with pytest.raises(ValueError, match="body masks"):
        associate_heads([source], HEADS, SHAPE)


def test_split_rejects_malformed_model_output_instead_of_zip_truncation():
    with pytest.raises(ValueError, match="scores"):
        select_split_candidate(np.zeros((2, *SHAPE), bool), [0.9], 0, HEADS, SHAPE)
