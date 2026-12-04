"""Production hooks for optional head guidance without real model inference."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from animal_metrology.pipeline import AutomaticPipeline

SHAPE = (40, 80)
HEADS = [[4, 4, 12, 12], [44, 4, 52, 12]]


def mask(box):
    result = np.zeros(SHAPE, bool)
    x0, y0, x1, y1 = box
    result[y0:y1, x0:x1] = True
    return result


def make_pipeline(boxes, heads=HEADS):
    pipeline = AutomaticPipeline.__new__(AutomaticPipeline)
    pipeline.device = "cpu"
    pipeline.config = {
        "head_guidance": True, "body_score_threshold": 0.65,
        "body_mask_threshold": 0.5, "max_animals": 20,
        "pose_score_threshold": 0.2, "minimum_eye_distance_px": 1,
    }
    output = {
        "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
        "scores": torch.full((len(boxes),), 0.9),
        "labels": torch.full((len(boxes),), 17),
        "masks": torch.from_numpy(np.stack([mask(box) for box in boxes])[:, None]).float(),
    }
    pipeline.body = lambda images: [output]
    pipeline.head_detector = SimpleNamespace(predict=lambda image: {
        "boxes": heads, "scores": [0.9] * len(heads), "labels": ["cat head"] * len(heads),
    })
    pipeline.body_sam_predictor = None
    return pipeline


class FakeBodySam:
    def __init__(self, invalid_second=False, zero_boundary=False):
        self.images = []
        self.prompts = []
        self.invalid_second = invalid_second
        self.zero_boundary = zero_boundary
        self.mask_threshold = 0.0

    def set_image(self, image):
        self.images.append(image)

    def predict(self, **kwargs):
        assert torch.is_inference_mode_enabled()
        assert kwargs["return_logits"] is True
        self.prompts.append(kwargs)
        first = kwargs["point_coords"][0][0] < 40
        result = mask((0, 0, 25, 30) if first else (40, 0, 65, 30))
        if not first and self.invalid_second:
            result[:] = False
        logits = np.where(result, 1.0, -1.0).astype(np.float32)
        if self.zero_boundary:
            logits[0, 0] = 0.0
        return logits[None], np.array([0.9]), None


def forbid_body_sam():
    pytest.fail("body SAM must be lazy and used only for multiple associated heads")


def test_detect_retains_headless_body_and_never_loads_body_sam():
    pipeline = make_pipeline([[0, 0, 70, 35]], heads=[])
    pipeline._get_body_sam = forbid_body_sam
    animals = pipeline.detect(np.zeros((*SHAPE, 3), np.uint8))
    assert len(animals) == 1 and animals[0]["bbox"] == [0, 0, 70, 35]
    assert "pose_bbox" not in animals[0]
    assert pipeline.instance_guidance["status"] == "ok"


def test_detect_single_heads_keep_detector_masks_and_skip_sam():
    pipeline = make_pipeline([[40, 0, 65, 30], [0, 0, 25, 30]])
    pipeline._get_body_sam = forbid_body_sam
    animals = pipeline.detect(np.zeros((*SHAPE, 3), np.uint8))
    assert [animal["id"] for animal in animals] == ["animal_1", "animal_2"]
    assert [animal["pose_bbox"] for animal in animals] == HEADS
    np.testing.assert_array_equal(animals[0]["mask"], mask((0, 0, 25, 30)))
    assert animals[0]["bbox"] == [0, 0, 25, 30]


def test_detect_splits_merged_body_encodes_rgb_once_per_image_and_keeps_eye_predictor_separate():
    pipeline = make_pipeline([[0, 0, 70, 35]])
    body_sam = FakeBodySam()
    pipeline.body_sam_predictor = body_sam
    eye_sam = pipeline.eye_predictor = object()
    image = np.zeros((*SHAPE, 3), np.uint8)
    animals = pipeline.detect(image)
    assert len(animals) == 2 and body_sam.images == [image]
    assert pipeline.eye_predictor is eye_sam
    for prompt in body_sam.prompts:
        np.testing.assert_array_equal(prompt["point_labels"], [1, 0])
        assert prompt["box"] is None and prompt["multimask_output"] is True
    np.testing.assert_array_equal(body_sam.prompts[0]["point_coords"], [[8, 8], [48, 8]])
    assert pipeline.instance_guidance["body_groups"][0]["status"] == "split"
    # A new request must encode its own pixels even though the model is reused.
    second_image = image.copy()
    second_image[..., 0] = 123
    pipeline.detect(second_image)
    assert len(body_sam.images) == 2 and body_sam.images[1] is second_image
    json.dumps(pipeline.instance_guidance, allow_nan=False)


def test_partial_split_abstains_from_pose_and_eyes_and_preserves_one_body():
    pipeline = make_pipeline([[0, 0, 70, 35]])
    pipeline.body_sam_predictor = FakeBodySam(invalid_second=True)
    pipeline.pose = SimpleNamespace(predict=lambda *args: pytest.fail("ambiguous pose must not run"))
    pipeline._eye_mask = lambda *args: pytest.fail("ambiguous eye SAM must not run")
    animals = pipeline.predict(np.zeros((*SHAPE, 3), np.uint8))
    assert len(animals) == 1 and animals[0]["bbox"] == [0, 0, 70, 35]
    assert animals[0]["eyes"] == {"left": None, "right": None}
    assert animals[0]["pose"]["status"] == "not_run"
    for side in ("left", "right"):
        assert animals[0]["eye_details"][side]["reason"] == "multi_head_split_unresolved"
    assert len(pipeline.instance_guidance["unresolved_groups"]) == 1


def test_body_sam_float32_logits_are_thresholded_to_bool_with_zero_excluded():
    pipeline = make_pipeline([[0, 0, 70, 35]])
    pipeline.body_sam_predictor = FakeBodySam(zero_boundary=True)
    animals = pipeline.detect(np.zeros((*SHAPE, 3), np.uint8))
    assert len(animals) == 2
    for animal in animals:
        assert animal["mask"].dtype == bool and not animal["mask"][0, 0]
    assert animals[0]["mask"][0, 1]


def test_guided_pose_uses_head_box_without_replacing_body_geometry_or_original_eye_rgb():
    pipeline = make_pipeline([[0, 0, 25, 30]], heads=[HEADS[0]])
    pipeline._get_body_sam = forbid_body_sam
    pose_inputs, eye_inputs = [], []

    def pose_predict(image, bbox):
        pose_inputs.append((image, bbox))
        return {
            "keypoints": np.zeros((17, 2), np.float32), "scores": np.ones(17),
            "keypoint_names": ["test"] * 17,
            "eyes": {side: {"point": point, "valid": True, "score": 0.9}
                     for side, point in [("left", [6, 8]), ("right", [10, 8])]},
        }

    def eye_mask(image, point, separation):
        eye_inputs.append(image)
        output = np.zeros(SHAPE, bool)
        output[int(point[1]), int(point[0])] = True
        return output, {"status": "ok", "reason": None}

    pipeline.pose = SimpleNamespace(predict=pose_predict)
    pipeline._eye_mask = eye_mask
    image = np.zeros((*SHAPE, 3), np.uint8)
    animal = pipeline.predict(image)[0]
    assert pose_inputs[0][0] is image and pose_inputs[0][1] == HEADS[0]
    assert all(pixels is image for pixels in eye_inputs) and len(eye_inputs) == 2
    assert animal["bbox"] == [0, 0, 25, 30]
    assert animal["pose"]["input_bbox_xyxy"] == HEADS[0]
    assert animal["pose"]["input_bbox_source"] == "predicted_head"


def test_disabled_guidance_does_not_call_head_detector_and_clears_previous_audit():
    pipeline = make_pipeline([[0, 0, 25, 30]])
    pipeline.config.pop("head_guidance")
    pipeline.head_detector = SimpleNamespace(predict=lambda image: pytest.fail("guidance is disabled"))
    pipeline.instance_guidance = {"unresolved_groups": ["previous request"]}
    result = pipeline.detect(np.zeros((*SHAPE, 3), np.uint8))
    assert len(result) == 1 and "pose_bbox" not in result[0]
    assert pipeline.instance_guidance["status"] == "disabled"
    assert pipeline.instance_guidance["unresolved_groups"] == []


def test_large_body_model_is_loaded_once_with_its_matching_registered_architecture(tmp_path, monkeypatch):
    pipeline = make_pipeline([[0, 0, 70, 35]])
    pipeline.model_dir = tmp_path
    checkpoint = tmp_path / "sam2.1_hiera_large.pt"
    checkpoint.write_bytes(b"synthetic fixture")
    calls = []

    def build(config, path, **kwargs):
        calls.append((config, path, kwargs))
        return "large model"

    def predictor(model, **kwargs):
        calls.append((model, kwargs))
        return object()

    monkeypatch.setitem(sys.modules, "sam2.build_sam", SimpleNamespace(build_sam2=build))
    monkeypatch.setitem(sys.modules, "sam2.sam2_image_predictor", SimpleNamespace(SAM2ImagePredictor=predictor))
    first = pipeline._get_body_sam()
    assert pipeline._get_body_sam() is first
    assert calls == [
        ("configs/sam2.1/sam2.1_hiera_l.yaml", str(checkpoint),
         {"device": "cpu", "apply_postprocessing": False}),
        ("large model", {"mask_threshold": 0.0, "max_hole_area": 0, "max_sprinkle_area": 0}),
    ]


@pytest.mark.parametrize(
    "key,value",
    [("head_guidance", value) for value in (1, "true", None)]
    + [("body_sam_checkpoint", "other.pt"), ("body_sam_checkpoint", [])]
    + [("body_sam_config", "wrong_architecture.yaml")],
)
def test_guidance_configuration_is_validated_before_model_loading(tmp_path, key, value):
    config = tmp_path / "pipeline.json"
    config.write_text(json.dumps({key: value}), encoding="utf-8")
    with pytest.raises(ValueError, match=key):
        AutomaticPipeline(tmp_path, "cpu", config)
