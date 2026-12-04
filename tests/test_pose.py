"""Scientific geometry/semantics checks without downloading pose weights."""

from __future__ import annotations

import numpy as np
import pytest

from animal_metrology.pose import (
    AP10K_KEYPOINT_NAMES,
    AnimalPosePredictor,
    decode_simcc,
    prepare_pose_input,
)


def coordinate_image() -> np.ndarray:
    """Red/green pixels encode their original x/y coordinate."""
    yy, xx = np.indices((160, 160))
    return np.stack((xx, yy, np.full_like(xx, 100)), axis=-1).astype(np.uint8)


def response_peaks(
    model_xy: tuple[int, int], size: tuple[int, int] = (256, 256)
) -> tuple[np.ndarray, np.ndarray]:
    x = np.zeros((1, 17, size[0] * 2), dtype=np.float32)
    y = np.zeros((1, 17, size[1] * 2), dtype=np.float32)
    x[:, :, model_xy[0] * 2] = 0.8
    y[:, :, model_xy[1] * 2] = 0.6
    return x, y


@pytest.mark.parametrize(
    "input_size,model_xy,source_xy,expected_scale",
    [
        ((100, 100), (20, 30), (50, 50), (100, 100)),
        ((80, 160), (56, 96), (100, 90), (100, 200)),
    ],
)
def test_affine_and_decode_roundtrip_against_encoded_pixels(
    input_size, model_xy, source_xy, expected_scale
):
    """A coordinate-coded image detects xy swaps, channel swaps and scale bugs."""
    tensor, center, scale = prepare_pose_input(coordinate_image(), (40, 30, 120, 110), input_size)
    assert tensor.shape == (1, 3, input_size[1], input_size[0])
    assert tensor.dtype == np.float32 and tensor.flags.c_contiguous
    np.testing.assert_allclose(center, (80, 70))
    np.testing.assert_allclose(scale, expected_scale)
    pixel = tensor[0, :, model_xy[1], model_xy[0]]
    restored_rgb = pixel * [58.395, 57.12, 57.375] + [123.675, 116.28, 103.53]
    np.testing.assert_allclose(restored_rgb, (*source_xy, 100), atol=1e-5)
    points, scores = decode_simcc(*response_peaks(model_xy, input_size), center, scale, input_size)
    np.testing.assert_allclose(points, np.tile(source_xy, (17, 1)), atol=1e-5)
    np.testing.assert_allclose(scores, 0.6)


def test_outside_crop_is_zero_rgb_padding_instead_of_edge_repetition():
    image = np.full((20, 20, 3), 255, dtype=np.uint8)
    tensor, _, _ = prepare_pose_input(image, (0, 0, 10, 10), (20, 20))
    restored = tensor[0, :, 0, 0] * [58.395, 57.12, 57.375] + [123.675, 116.28, 103.53]
    np.testing.assert_allclose(restored, (0, 0, 0), atol=1e-5)


@pytest.mark.parametrize(
    "image,box",
    [
        (np.zeros((0, 20, 3), np.uint8), (0, 0, 10, 10)),
        (np.zeros((20, 20), np.uint8), (0, 0, 10, 10)),
        (np.zeros((20, 20, 4), np.uint8), (0, 0, 10, 10)),
        (np.zeros((20, 20, 3), np.float32), (0, 0, 10, 10)),
        (np.zeros((20, 20, 3), np.uint8), (0, 0, 0, 10)),
        (np.zeros((20, 20, 3), np.uint8), (5, 0, 4, 10)),
        (np.zeros((20, 20, 3), np.uint8), (np.nan, 0, 10, 10)),
        (np.zeros((20, 20, 3), np.uint8), (0, 0, np.inf, 10)),
        (np.zeros((20, 20, 3), np.uint8), (25, 0, 30, 10)),
        (np.zeros((20, 20, 3), np.uint8), (0, -20, 10, -1)),
        (np.zeros((20, 20, 3), np.uint8), (0, 0, 10)),
    ],
)
def test_prepare_rejects_empty_or_invalid_input(image, box):
    with pytest.raises(ValueError):
        prepare_pose_input(image, box, (256, 256))


@pytest.mark.parametrize("padding", [0, -1, np.nan, np.inf])
def test_prepare_rejects_invalid_padding(padding):
    with pytest.raises(ValueError):
        prepare_pose_input(coordinate_image(), (40, 30, 120, 110), (256, 256), padding)


@pytest.mark.parametrize("size", [(0, 256), (256, -1)])
def test_prepare_rejects_empty_model_shape(size):
    with pytest.raises(ValueError):
        prepare_pose_input(coordinate_image(), (40, 30, 120, 110), size)


@pytest.mark.parametrize(
    "shape_x,shape_y",
    [
        ((1, 16, 512), (1, 17, 512)),
        ((2, 17, 512), (2, 17, 512)),
        ((1, 17, 384), (1, 17, 512)),
        ((1, 17, 512), (1, 17, 0)),
        ((512,), (512,)),
    ],
)
def test_decode_rejects_incompatible_output_shapes(shape_x, shape_y):
    with pytest.raises(ValueError):
        decode_simcc(
            np.zeros(shape_x, np.float32),
            np.zeros(shape_y, np.float32),
            np.array([50, 50]),
            np.array([100, 100]),
            (256, 256),
        )


def test_decode_rejects_nonfinite_model_response():
    x, y = response_peaks((64, 128))
    x[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        decode_simcc(x, y, np.array([50, 50]), np.array([100, 100]), (256, 256))


@pytest.mark.parametrize(
    "center,scale,size,ratio",
    [
        ([np.nan, 50], [100, 100], (256, 256), 2),
        ([50, 50], [-1, 100], (256, 256), 2),
        ([50, 50], [100, np.inf], (256, 256), 2),
        ([50, 50], [100, 100], (0, 256), 2),
        ([50, 50], [100, 100], (256.5, 256), 2),
        ([50, 50], [100, 100], (256, 256), 0),
    ],
)
def test_decode_rejects_invalid_coordinate_transform(center, scale, size, ratio):
    with pytest.raises(ValueError):
        decode_simcc(*response_peaks((64, 128)), center, scale, size, ratio)


def test_missing_response_is_unavailable_not_a_plausible_origin_point():
    x, y = response_peaks((64, 128))
    x[0, 1, :] = 0
    points, scores = decode_simcc(x, y, np.array([50, 50]), np.array([100, 100]), (256, 256))
    np.testing.assert_array_equal(points[1], (-1, -1))
    assert scores[1] == 0
    assert scores[0] > 0


class FixedPoseSession:
    """Session stub exercising predict() without an ONNX checkpoint."""

    def __init__(self, outputs):
        self.outputs = outputs
        self.received_tensor = None

    def run(self, names, inputs):
        assert names == ["simcc_x", "simcc_y"]
        assert set(inputs) == {"input"}
        self.received_tensor = inputs["input"]
        return self.outputs

    def get_providers(self):
        return ["CPUExecutionProvider"]


def make_predictor(outputs):
    predictor = AnimalPosePredictor.__new__(AnimalPosePredictor)
    predictor.session = FixedPoseSession(outputs)
    predictor.input_name = "input"
    predictor.input_size = (256, 256)
    return predictor


def test_anatomical_sides_follow_model_indices_not_screen_sorting():
    x, y = response_peaks((128, 128))
    x[0, 0, :] = 0
    x[0, 1, :] = 0
    x[0, 0, 80] = 0.8  # left label deliberately lies LEFT on the image
    x[0, 1, 400] = 0.9
    predictor = make_predictor((x, y))
    result = predictor.predict(np.zeros((256, 256, 3), np.uint8), (0, 0, 256, 256))
    left, right = result["eyes"]["left"], result["eyes"]["right"]
    assert AP10K_KEYPOINT_NAMES[:2] == ("left_eye", "right_eye")
    np.testing.assert_allclose(left["point"], (18, 128))
    np.testing.assert_allclose(right["point"], (218, 128))
    assert left["point"][0] < right["point"][0]
    assert left["valid"] and right["valid"]
    np.testing.assert_allclose(result["keypoints"][0], left["point"])
    np.testing.assert_allclose(result["keypoints"][1], right["point"])


def test_prediction_outside_image_is_flagged_without_clipping_to_edge():
    predictor = make_predictor(response_peaks((0, 0)))
    result = predictor.predict(np.zeros((256, 256, 3), np.uint8), (0, 0, 256, 256))
    for eye in result["eyes"].values():
        assert eye["score"] > 0
        np.testing.assert_allclose(eye["point"], (-32, -32))
        assert not eye["in_image"] and not eye["valid"]


def test_missing_checkpoint_fails_explicitly(tmp_path):
    with pytest.raises(FileNotFoundError, match="weights not found"):
        AnimalPosePredictor(tmp_path / "missing.onnx")
