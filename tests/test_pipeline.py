"""Automatic prompt geometry and abstention behavior without model weights."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from animal_metrology.geometry import mask_centroid
from animal_metrology.pipeline import AutomaticPipeline

CONFIG = {
    "body_score_threshold": 0.65,
    "body_mask_threshold": 0.5,
    "pose_score_threshold": 0.2,
    "sam_mask_threshold": 0.0,
    "max_animals": 20,
    "eye_crop_radius_in_eye_distances": 0.65,
    "eye_box_half_width_in_eye_distances": 0.23,
    "eye_box_half_height_in_eye_distances": 0.2,
    "minimum_eye_distance_px": 6.0,
    "minimum_eye_area_px": 3,
    "maximum_eye_area_fraction": 0.5,
    "minimum_sam_predicted_iou": 0.25,
}


class SyntheticSAM:
    def __init__(self, builder, scores=(0.9,)):
        self.builder = builder
        self.scores = np.asarray(scores, np.float32)
        self.crop = None
        self.prompt = None

    def set_image(self, image):
        self.crop = image.copy()

    def predict(self, **kwargs):
        self.prompt = kwargs
        return self.builder(self.crop.shape[:2]), self.scores, None


def pipeline_without_weights(sam=None):
    pipeline = AutomaticPipeline.__new__(AutomaticPipeline)
    pipeline.device = "cpu"
    pipeline.config = dict(CONFIG)
    pipeline.eye_predictor = sam
    return pipeline


def patch_masks(shape, *, patch=(12, 12, 15, 15)):
    masks = np.zeros((1, *shape), dtype=bool)
    x1, y1, x2, y2 = patch
    masks[0, y1:y2, x1:x2] = True
    return masks


@pytest.mark.parametrize(
    "point,local_patch,expected_patch,crop_box,local_point",
    [
        ((31, 22), (12, 12, 15, 15), (30, 21, 33, 24), (18, 9, 44, 35), (13, 13)),
        ((4, 4), (3, 3, 6, 6), (3, 3, 6, 6), (0, 0, 17, 17), (4, 4)),
    ],
)
def test_eye_mask_is_restored_to_original_pixels_including_clipped_crops(
    point, local_patch, expected_patch, crop_box, local_point
):
    image = np.arange(50 * 80 * 3, dtype=np.uint8).reshape(50, 80, 3)
    sam = SyntheticSAM(lambda shape: patch_masks(shape, patch=local_patch))
    pipeline = pipeline_without_weights(sam)
    mask, details = pipeline._eye_mask(image, np.asarray(point, dtype=float), 20.0)
    expected = np.zeros((50, 80), bool)
    x1, y1, x2, y2 = expected_patch
    expected[y1:y2, x1:x2] = True
    np.testing.assert_array_equal(mask, expected)
    assert mask.dtype == bool and mask.shape == image.shape[:2]
    assert mask_centroid(mask) == tuple(map(float, point))
    assert details["automatic_crop_xyxy"] == list(crop_box)
    np.testing.assert_allclose(sam.prompt["point_coords"], [local_point])
    np.testing.assert_array_equal(sam.prompt["point_labels"], [1])
    assert sam.prompt["multimask_output"] is True
    cx1, cy1, cx2, cy2 = crop_box
    np.testing.assert_array_equal(sam.crop, image[cy1:cy2, cx1:cx2])
    assert details["status"] == "ok" and details["area_px"] == 9


@pytest.mark.parametrize("score", [np.nan, np.inf, -np.inf, 0.1])
def test_unusable_sam_quality_score_cannot_yield_a_measurement(score):
    sam = SyntheticSAM(patch_masks, scores=(score,))
    pipeline = pipeline_without_weights(sam)
    mask, details = pipeline._eye_mask(np.zeros((50, 80, 3), np.uint8), np.array([31.0, 22.0]), 20)
    assert mask is None
    assert details["status"] == "unmeasurable"
    assert details["reason"] == "no_valid_eye_mask"


def test_empty_sam_mask_is_unavailable_even_with_high_predicted_quality():
    sam = SyntheticSAM(lambda shape: np.zeros((1, *shape), bool), scores=(0.99,))
    mask, details = pipeline_without_weights(sam)._eye_mask(
        np.zeros((50, 80, 3), np.uint8), np.array([31.0, 22.0]), 20
    )
    assert mask is None and details["reason"] == "no_valid_eye_mask"


def test_component_far_from_predicted_eye_is_rejected():
    sam = SyntheticSAM(lambda shape: patch_masks(shape, patch=(0, 0, 3, 3)))
    mask, details = pipeline_without_weights(sam)._eye_mask(
        np.zeros((50, 80, 3), np.uint8), np.array([31.0, 22.0]), 20
    )
    assert mask is None and details["reason"] == "no_valid_eye_mask"


class FixedPose:
    def __init__(self, left=None, right=None):
        self.eyes = {
            "left": left or {"point": [20.0, 20.0], "score": 0.8, "valid": True},
            "right": right or {"point": [40.0, 20.0], "score": 0.8, "valid": True},
        }

    def predict(self, image, bbox):
        return {
            "keypoints": np.zeros((17, 2), np.float32),
            "scores": np.ones(17, np.float32),
            "keypoint_names": ["test"] * 17,
            "eyes": deepcopy(self.eyes),
        }


def with_one_detection(pose):
    pipeline = pipeline_without_weights()
    pipeline.pose = pose
    pipeline.detect = lambda image: [
        {
            "id": "animal_1",
            "category": "cat",
            "score": 0.9,
            "bbox": [10.0, 10.0, 55.0, 45.0],
            "mask": np.ones(image.shape[:2], bool),
        }
    ]
    return pipeline


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("failure", ["invalid", "low_score"])
def test_one_unresolved_pose_eye_abstains_for_the_pair(side, failure):
    bad = {"point": [20.0, 20.0], "score": 0.8, "valid": True}
    if failure == "invalid":
        bad.update(point=[-1.0, -1.0], valid=False)
    else:
        bad["score"] = 0.01
    pipeline = with_one_detection(FixedPose(**{side: bad}))

    def unexpected_segmentation(*args):
        pytest.fail("An unresolved eye pair must not generate a crop from an invalid separation")

    pipeline._eye_mask = unexpected_segmentation
    animal = pipeline.predict(np.zeros((50, 80, 3), np.uint8))[0]
    assert animal["eyes"] == {"left": None, "right": None}
    assert all(d["reason"] == "eye_pair_not_resolved" for d in animal["eye_details"].values())


def test_unresolved_separation_abstains_before_segmentation():
    pipeline = with_one_detection(
        FixedPose(right={"point": [22.0, 20.0], "score": 0.9, "valid": True})
    )
    pipeline._eye_mask = lambda *args: pytest.fail("Nearly coincident landmarks must be rejected")
    animal = pipeline.predict(np.zeros((50, 80, 3), np.uint8))[0]
    assert animal["eyes"] == {"left": None, "right": None}
    assert all(
        d["reason"] == "eyes_too_close_or_not_resolved" for d in animal["eye_details"].values()
    )


def test_two_eye_masks_covering_the_same_region_are_rejected():
    pipeline = with_one_detection(FixedPose())
    mask = np.zeros((50, 80), bool)
    mask[18:23, 28:33] = True
    pipeline._eye_mask = lambda *args: (mask.copy(), {"status": "ok", "reason": None})
    animal = pipeline.predict(np.zeros((50, 80, 3), np.uint8))[0]
    assert animal["eyes"] == {"left": None, "right": None}
    assert all(d["reason"] == "eye_masks_overlap" for d in animal["eye_details"].values())


def test_an_empty_segmentation_on_one_side_is_preserved_as_missing():
    pipeline = with_one_detection(FixedPose())
    right = np.zeros((50, 80), bool)
    right[19:22, 39:42] = True

    def segment(image, point, separation):
        if point[0] == 20:
            return None, {"status": "unmeasurable", "reason": "no_valid_eye_mask"}
        return right.copy(), {"status": "ok", "reason": None}

    pipeline._eye_mask = segment
    animal = pipeline.predict(np.zeros((50, 80, 3), np.uint8))[0]
    assert animal["eyes"]["left"] is None
    np.testing.assert_array_equal(animal["eyes"]["right"], right)


@pytest.mark.parametrize("background", [None, "original", "black", "mean"])
def test_instance_isolation_changes_only_pose_input_not_eye_segmentation(background):
    image = np.full((50, 80, 3), (30, 70, 110), np.uint8)
    body = np.zeros(image.shape[:2], bool)
    body[10:35, 10:50] = True
    original_image, original_mask = image.copy(), body.copy()
    seen_pose = []

    class RecordingPose(FixedPose):
        def predict(self, pose_rgb, bbox):
            seen_pose.append(pose_rgb)
            return super().predict(pose_rgb, bbox)

    pipeline = pipeline_without_weights()
    pipeline.pose = RecordingPose()
    if background is not None:
        pipeline.config["pose_background"] = background
    pipeline.config["pose_mask_dilation_radius"] = 0
    pipeline.detect = lambda rgb: [{
        "id": "animal_1", "category": "cat", "score": 0.9,
        "bbox": [10.0, 10.0, 50.0, 35.0], "mask": body,
    }]
    seen_eyes = []

    def segment(eye_rgb, point, separation):
        seen_eyes.append(eye_rgb)
        mask = np.zeros(image.shape[:2], bool)
        x, y = map(int, point)
        mask[y - 1:y + 2, x - 1:x + 2] = True
        return mask, {"status": "ok", "reason": None}

    pipeline._eye_mask = segment
    animal = pipeline.predict(image)[0]
    assert len(seen_pose) == 1 and len(seen_eyes) == 2
    assert all(rgb is image for rgb in seen_eyes)
    np.testing.assert_array_equal(seen_pose[0][body], image[body])
    if background in (None, "original"):
        assert seen_pose[0] is image
    else:
        fill = (0, 0, 0) if background == "black" else (124, 116, 104)
        np.testing.assert_array_equal(
            seen_pose[0][~body], np.broadcast_to(fill, seen_pose[0][~body].shape)
        )
        assert not np.shares_memory(seen_pose[0], image)
    np.testing.assert_array_equal(image, original_image)
    np.testing.assert_array_equal(body, original_mask)
    assert mask_centroid(animal["eyes"]["left"]) == (20.0, 20.0)
    assert mask_centroid(animal["eyes"]["right"]) == (40.0, 20.0)
