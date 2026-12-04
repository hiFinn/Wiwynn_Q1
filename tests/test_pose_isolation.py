"""Predicted-mask pose isolation keeps original coordinates and source pixels."""

from __future__ import annotations

import numpy as np
import pytest

from animal_metrology.pose_isolation import IMAGENET_MEAN_RGB, isolate_pose_instance


@pytest.mark.parametrize("background,fill", [("black", (0, 0, 0)), ("mean", (124, 116, 104))])
def test_only_outside_pixels_change_and_inputs_are_not_mutated(background, fill):
    yy, xx = np.indices((15, 17))
    image = np.stack((xx + 20, yy + 40, xx + yy + 60), axis=-1).astype(np.uint8)
    mask = np.zeros(image.shape[:2], bool)
    mask[3:8, 4:10] = True
    image_before, mask_before = image.copy(), mask.copy()
    # Read-only input also catches accidental in-place fills or dilation.
    image.setflags(write=False)
    mask.setflags(write=False)
    output = isolate_pose_instance(image, mask, background=background, dilation_radius=0)
    assert output.shape == image.shape and output.dtype == np.uint8
    assert output.flags.c_contiguous and not np.shares_memory(output, image)
    np.testing.assert_array_equal(output[mask], image_before[mask])
    np.testing.assert_array_equal(output[~mask], np.broadcast_to(fill, output[~mask].shape))
    np.testing.assert_array_equal(image, image_before)
    np.testing.assert_array_equal(mask, mask_before)


def test_default_radius_keeps_five_pixel_margin_but_not_square_corners():
    image = np.full((15, 15, 3), 211, np.uint8)
    mask = np.zeros((15, 15), bool)
    mask[7, 7] = True
    output = isolate_pose_instance(image, mask)
    for y, x in ((7, 7), (2, 7), (12, 7), (7, 2), (7, 12)):
        np.testing.assert_array_equal(output[y, x], (211, 211, 211))
    for y, x in ((1, 7), (13, 7), (7, 1), (7, 13), (2, 2), (12, 12)):
        np.testing.assert_array_equal(output[y, x], (0, 0, 0))
    assert mask.sum() == 1


def test_dilation_clips_at_image_edges_without_wrapping():
    image = np.full((15, 15, 3), 211, np.uint8)
    mask = np.zeros((15, 15), bool)
    mask[0, 0] = True
    output = isolate_pose_instance(image, mask)
    np.testing.assert_array_equal(output[0, 5], (211, 211, 211))
    np.testing.assert_array_equal(output[5, 0], (211, 211, 211))
    np.testing.assert_array_equal(output[-1, -1], (0, 0, 0))
    np.testing.assert_array_equal(output[0, -1], (0, 0, 0))


@pytest.mark.parametrize("filled", [False, True])
def test_empty_and_full_masks_still_return_separate_images(filled):
    image = np.full((4, 6, 3), 211, np.uint8)
    mask = np.full(image.shape[:2], filled, bool)
    output = isolate_pose_instance(image, mask, background="mean")
    expected = image if filled else np.broadcast_to(IMAGENET_MEAN_RGB, image.shape)
    np.testing.assert_array_equal(output, expected)
    assert not np.shares_memory(output, image)


def test_noncontiguous_views_are_supported_without_moving_pixels():
    source = np.arange(12 * 16 * 3, dtype=np.uint8).reshape(12, 16, 3)
    image = source[::2, ::2]
    mask = np.ones((12, 16), bool)[::2, ::2]
    output = isolate_pose_instance(image, mask, dilation_radius=np.int64(0))
    np.testing.assert_array_equal(output, image)
    assert output.flags.c_contiguous and not np.shares_memory(output, source)


@pytest.mark.parametrize(
    "image,mask",
    [
        (np.zeros((4, 5, 3), np.float32), np.zeros((4, 5), bool)),
        (np.zeros((4, 5), np.uint8), np.zeros((4, 5), bool)),
        (np.zeros((4, 5, 4), np.uint8), np.zeros((4, 5), bool)),
        (np.zeros((0, 5, 3), np.uint8), np.zeros((0, 5), bool)),
        (np.zeros((4, 5, 3), np.uint8), np.zeros((4, 5), np.uint8)),
        (np.zeros((4, 5, 3), np.uint8), np.zeros((5, 4), bool)),
        (np.zeros((4, 5, 3), np.uint8), np.zeros((4, 5, 1), bool)),
        ([], np.zeros((4, 5), bool)),
        (np.zeros((4, 5, 3), np.uint8), []),
    ],
)
def test_invalid_shapes_and_dtypes_are_rejected(image, mask):
    with pytest.raises(ValueError):
        isolate_pose_instance(image, mask)


@pytest.mark.parametrize("radius", [-1, 1.5, True, np.nan, "5"])
def test_invalid_dilation_radius_is_rejected(radius):
    with pytest.raises(ValueError, match="nonnegative integer"):
        isolate_pose_instance(np.zeros((4, 5, 3), np.uint8), np.ones((4, 5), bool),
                              dilation_radius=radius)


@pytest.mark.parametrize("background", ["white", None, []])
def test_unsupported_background_is_rejected(background):
    with pytest.raises(ValueError, match="background"):
        isolate_pose_instance(np.zeros((4, 5, 3), np.uint8), np.ones((4, 5), bool),
                              background=background)
