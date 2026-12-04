"""Head selection is geometric, deterministic, auditable and independent of GPU ops."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from animal_metrology.grounding import HEAD_PROMPT, GroundingHeadDetector, filter_head_boxes


def test_reject_outer_even_at_higher_confidence_and_keep_every_separate_head():
    boxes = [[0, 0, 40, 20], [2, 2, 12, 12], [25, 2, 35, 12], [50, 2, 60, 12]]
    scores = [0.99, 0.8, 0.9, 0.7]
    labels = ["outer", "head one", "head two", "head three"]
    result = filter_head_boxes(boxes, scores, labels)
    assert result["keep_indices"] == [2, 1, 3]
    assert result["labels"] == ["head two", "head one", "head three"]
    assert result["candidates"][0]["reason"] == "contains_smaller_head"
    assert result["candidates"][0]["contained_candidate_indices"] == [1, 2]
    assert len(result["candidates"]) == 4
    assert result["candidates"][0]["score"] == 0.99
    assert boxes[0] == [0, 0, 40, 20] and scores == [0.99, 0.8, 0.9, 0.7]


@pytest.mark.parametrize(
    "outer,expected_reason",
    [([1, 0, 19, 10], "contains_smaller_head"),  # Exactly 90% coverage and 1.8x area.
     ([1.01, 0, 19.01, 10], None),  # Coverage just below 90%.
     ([0, 0, 17.99, 10], None)],  # Area just below 1.8x, despite complete coverage.
)
def test_outer_thresholds_are_inclusive_and_both_are_required(outer, expected_reason):
    result = filter_head_boxes([outer, [0, 0, 10, 10]], [0.9, 0.8], nms_iou_threshold=1)
    assert result["candidates"][0]["reason"] == expected_reason


def test_duplicate_nms_keeps_highest_score_and_stably_resolves_ties():
    result = filter_head_boxes([[0, 0, 10, 10]] * 3, [0.5, 0.9, 0.9])
    assert result["keep_indices"] == [1]
    for index in (0, 2):
        assert result["candidates"][index]["reason"] == "nms_overlap"
        assert result["candidates"][index]["suppressed_by"] == 1


def test_iou_equal_to_nms_threshold_is_retained():
    result = filter_head_boxes([[0, 0, 3, 2], [1, 0, 4, 2]], [0.9, 0.8])
    assert result["keep_indices"] == [0, 1]  # intersection=4, union=8.


def test_nms_only_compares_with_kept_heads_not_already_rejected_neighbors():
    result = filter_head_boxes(
        [[0, 0, 10, 10], [2, 0, 12, 10], [4, 0, 14, 10]], [0.9, 0.8, 0.7],
    )
    assert result["keep_indices"] == [0, 2]
    assert result["candidates"][1]["suppressed_by"] == 0


def test_degenerate_candidates_are_preserved_for_audit_but_cannot_suppress_heads():
    boxes = np.array([[0, 0, 0, 8], [6, 8, 2, 1], [1, 1, 3, 4]], dtype=np.float32)
    original = boxes.copy()
    boxes.setflags(write=False)
    result = filter_head_boxes(boxes, [0.99, 0.95, 0.8])
    assert result["keep_indices"] == [2]
    assert [row["reason"] for row in result["candidates"]] == [
        "degenerate_box", "degenerate_box", None,
    ]
    np.testing.assert_array_equal(boxes, original)


def test_no_candidates_returns_empty_selection_and_audit():
    result = filter_head_boxes([], [], [])
    for field in ("boxes", "scores", "labels", "keep_indices", "candidates"):
        assert result[field] == []
    assert result["filter_parameters"] == {
        "containment_threshold": 0.9, "minimum_outer_area_ratio": 1.8,
        "nms_iou_threshold": 0.5,
    }


@pytest.mark.parametrize(
    "boxes,scores,labels",
    [([[0, 1, 2]], [0.9], None),
     ([[0, 0, 2, 2]], [], None),
     ([[0, 0, np.nan, 2]], [0.9], None),
     ([[0, 0, 2, 2]], [np.inf], None),
     ([[0, 0, 2, 2]], [1.1], None),
     ([[0, 0, 2, 2]], [0.9], []),
     ([[0, 0, 2, 2]], [0.9], "head")],
)
def test_malformed_candidate_data_fails_without_silent_truncation(boxes, scores, labels):
    with pytest.raises(ValueError):
        filter_head_boxes(boxes, scores, labels)


@pytest.mark.parametrize(
    "options",
    [{"containment_threshold": -0.1}, {"containment_threshold": True},
     {"nms_iou_threshold": 1.1}, {"nms_iou_threshold": np.nan},
     {"minimum_outer_area_ratio": 1}, {"minimum_outer_area_ratio": np.inf}],
)
def test_bad_filter_thresholds_are_rejected_even_for_empty_inputs(options):
    with pytest.raises(ValueError):
        filter_head_boxes([], [], **options)


@pytest.fixture
def local_model(tmp_path):
    for name in ("config.json", "model.safetensors"):
        (tmp_path / name).write_bytes(b"test fixture; no real model")
    return tmp_path


@pytest.fixture
def fake_transformers(monkeypatch):
    state = {"calls": [], "result": {
        "boxes": torch.tensor([[-5, -2, 100, 60], [10, 5, 20, 15], [90, 10, 100, 30]]),
        "scores": torch.tensor([0.9, 0.8, 0.7]),
        "text_labels": ["cat head"] * 3,
    }}

    class Batch(dict):
        input_ids = "synthetic tokens"

        def to(self, device):
            state["batch_device"] = device
            return self

    class Processor:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            state["calls"].append(("processor", path, kwargs))
            return cls()

        def __call__(self, **kwargs):
            state["processor_input"] = kwargs
            return Batch()

        def post_process_grounded_object_detection(self, outputs, tokens, **kwargs):
            assert outputs == "synthetic outputs" and tokens == "synthetic tokens"
            state["postprocess"] = kwargs
            return [state["result"]]

    class Model:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            state["calls"].append(("model", path, kwargs))
            return cls()

        def to(self, device):
            state["model_device"] = device
            return self

        def eval(self):
            state["eval"] = True
            return self

        def __call__(self, **kwargs):
            assert torch.is_inference_mode_enabled()
            return "synthetic outputs"

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoModelForZeroShotObjectDetection=Model, AutoProcessor=Processor,
    ))
    return state


def test_detector_uses_local_safe_weights_fixed_prompt_and_original_image_coordinates(
    local_model, fake_transformers,
):
    state = fake_transformers
    detector = GroundingHeadDetector(local_model, threshold=0.3, text_threshold=0.2)
    image = np.zeros((40, 80, 3), np.uint8)
    image[..., 0] = 250
    image.setflags(write=False)
    result = detector.predict(image)
    assert state["calls"] == [
        ("processor", str(local_model.resolve()),
         {"local_files_only": True, "trust_remote_code": False}),
        ("model", str(local_model.resolve()),
         {"local_files_only": True, "use_safetensors": True, "trust_remote_code": False}),
    ]
    assert state["processor_input"]["text"] == HEAD_PROMPT == "cat head."
    assert state["processor_input"]["images"].getpixel((0, 0)) == (250, 0, 0)
    assert state["postprocess"] == {
        "threshold": 0.3, "text_threshold": 0.2, "target_sizes": [(40, 80)],
    }
    assert set(result) == {"boxes", "scores", "labels"}
    assert result["boxes"] == [[0, 0, 80, 40], [10, 5, 20, 15], [80, 10, 80, 30]]
    # The clipped degenerate proposal remains available to downstream auditing.
    assert len(result["scores"]) == 3
    assert filter_head_boxes(**result)["candidates"][2]["reason"] == "degenerate_box"
    assert detector.model_info["prompt"] == HEAD_PROMPT
    assert detector.model_info["threshold"] == 0.3
    assert detector.model_info["source"].startswith("https://huggingface.co/")
    assert state["model_device"] == state["batch_device"] == "cpu" and state["eval"]
    assert np.all(image[..., 0] == 250)


def test_detector_empty_output_and_legacy_text_label_key(local_model, fake_transformers):
    fake_transformers["result"] = {
        "boxes": torch.empty((0, 4)), "scores": torch.empty(0), "labels": [],
    }
    detector = GroundingHeadDetector(local_model)
    assert detector.predict(np.zeros((10, 20, 3), np.uint8)) == {
        "boxes": [], "scores": [], "labels": [],
    }


@pytest.mark.parametrize(
    "image",
    [np.zeros((10, 10, 3), np.float32), np.zeros((10, 10), np.uint8),
     np.zeros((10, 10, 4), np.uint8), np.zeros((0, 10, 3), np.uint8), []],
)
def test_detector_validates_rgb_before_calling_model(image):
    detector = GroundingHeadDetector.__new__(GroundingHeadDetector)
    with pytest.raises(ValueError, match="image_rgb"):
        detector.predict(image)


def test_missing_transformers_is_an_explicit_optional_dependency_error(local_model, monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(ImportError, match="requires torch and transformers"):
        GroundingHeadDetector(local_model)


def test_missing_local_weights_fail_before_any_model_loader(tmp_path, fake_transformers):
    with pytest.raises(FileNotFoundError, match="Missing local Grounding DINO file"):
        GroundingHeadDetector(tmp_path)
    assert not fake_transformers["calls"]


@pytest.mark.parametrize("options", [{"threshold": -0.1}, {"text_threshold": True}])
def test_detector_rejects_invalid_thresholds_before_model_load(local_model, options):
    with pytest.raises(ValueError):
        GroundingHeadDetector(local_model, **options)
