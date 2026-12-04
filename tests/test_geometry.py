"""Synthetic geometry tests; no prepared or held-out images are read."""

import json
import unittest

import numpy as np

from animal_metrology.geometry import (
    binary_mask,
    euclidean_distance,
    mask_centroid,
    mask_dice,
    mask_iou,
    measure_animals,
    validate_calibration,
)


def point_mask(x, y, shape=(15, 15)):
    mask = np.zeros(shape, dtype=bool)
    mask[y, x] = True
    return mask


class GeometryTests(unittest.TestCase):
    def test_centroid_uses_xy_in_original_pixel_frame(self):
        mask = np.zeros((6, 12), dtype=np.uint8)
        mask[2:4, 7:10] = 255
        self.assertEqual(mask_centroid(mask), (8.0, 2.5))

    def test_empty_masks_never_receive_perfect_overlap_or_zero_centers(self):
        empty = np.zeros((5, 6), dtype=bool)
        visible = empty.copy()
        visible[2, 3] = True
        self.assertIsNone(mask_centroid(empty))
        self.assertIsNone(mask_centroid(None))
        self.assertIsNone(mask_iou(empty, empty))
        self.assertIsNone(mask_dice(empty, empty))
        self.assertEqual(mask_iou(empty, visible), 0.0)
        self.assertEqual(mask_dice(empty, visible), 0.0)

    def test_overlap_metrics_have_known_values(self):
        first = [[1, 1], [0, 0]]
        second = [[1, 0], [1, 0]]
        self.assertAlmostEqual(mask_iou(first, second), 1 / 3)
        self.assertEqual(mask_dice(first, second), 0.5)

    def test_probability_maps_nonfinite_values_and_frame_mismatch_are_rejected(self):
        for mask in (
            np.array([[0.2, 0.8]]),
            np.array([[float("nan")]]),
            np.ones((2, 3, 1)),
            np.empty((0, 4)),
        ):
            with self.subTest(mask=mask):
                with self.assertRaises(ValueError):
                    binary_mask(mask)
        with self.assertRaises(ValueError):
            mask_iou(np.zeros((2, 2)), np.zeros((2, 3)))

    def test_euclidean_distance_distinguishes_missing_and_coincident_points(self):
        self.assertEqual(euclidean_distance((0, 0), (3, 4)), 5.0)
        self.assertEqual(euclidean_distance((3, 4), (3, 4)), 0.0)
        self.assertIsNone(euclidean_distance(None, (3, 4)))
        for point in ([1], [1, 2, 3], [float("inf"), 2]):
            with self.subTest(point=point):
                with self.assertRaises(ValueError):
                    euclidean_distance(point, (0, 0))
        with self.assertRaises(ValueError):
            euclidean_distance((-1e308, 0), (1e308, 0))

    def test_all_right_eye_pairs_and_missing_eye_coverage(self):
        animals = [
            {"id": "a", "eyes": {"left": point_mask(0, 2), "right": point_mask(0, 0)}},
            {"id": "b", "eyes": {"left": None, "right": point_mask(3, 4)}},
            {"id": "c", "eyes": {"left": point_mask(6, 10), "right": point_mask(6, 8)}},
        ]
        result = measure_animals(animals)
        self.assertEqual(
            [row["right_eye_distance_px"] for row in result["right_eye_pairs"]], [5.0, 10.0, 5.0]
        )
        self.assertEqual(result["coverage"]["inter_eye"]["fraction"], 2 / 3)
        self.assertEqual(result["coverage"]["cross_animal_right_eye"]["fraction"], 1.0)
        self.assertIsNone(result["animals"][1]["inter_eye_distance_px"])
        self.assertEqual(result["animals"][1]["status"], "unavailable")
        self.assertTrue(
            all(row["inter_eye_distance_physical"] is None for row in result["animals"])
        )
        json.dumps(result, allow_nan=False)

    def test_empty_right_eye_makes_cross_animal_measurement_unavailable(self):
        animals = [
            {"id": 1, "eyes": {"left": point_mask(1, 1), "right": np.zeros((15, 15), bool)}},
            {"id": 2, "eyes": {"left": point_mask(2, 2), "right": point_mask(3, 3)}},
        ]
        result = measure_animals(animals)
        self.assertIsNone(result["right_eye_pairs"][0]["right_eye_distance_px"])
        self.assertEqual(result["coverage"]["cross_animal_right_eye"]["fraction"], 0.0)

    def test_physical_conversion_requires_explicit_plane_calibration(self):
        animal = {"id": "a", "eyes": {"left": point_mask(0, 0), "right": point_mask(3, 4)}}
        calibration = {
            "reference_length": 10,
            "reference_pixels": 100,
            "unit": "mm",
            "same_plane": True,
        }
        measured = measure_animals([animal], calibration)
        self.assertEqual(measured["animals"][0]["inter_eye_distance_physical"], 0.5)
        self.assertEqual(measured["animals"][0]["physical_unit"], "mm")
        for invalid in (
            {},
            {**calibration, "same_plane": False},
            {**calibration, "reference_pixels": 0},
            {**calibration, "unit": ""},
            {**calibration, "reference_length": True},
            {**calibration, "reference_length": 1e308, "reference_pixels": 1e-308},
        ):
            with self.subTest(calibration=invalid):
                with self.assertRaises(ValueError):
                    validate_calibration(invalid)

    def test_duplicate_ids_and_mixed_coordinate_frames_are_rejected(self):
        with self.assertRaises(ValueError):
            measure_animals([{"id": 1}, {"id": 1}])
        with self.assertRaises(ValueError):
            measure_animals(
                [{"id": 1, "eyes": {"left": point_mask(1, 1), "right": point_mask(1, 1, (10, 10))}}]
            )

    def test_empty_animal_list_has_no_fabricated_measurements(self):
        result = measure_animals([])
        self.assertEqual(result["animals"], [])
        self.assertEqual(result["right_eye_pairs"], [])
        self.assertIsNone(result["coverage"]["inter_eye"]["fraction"])


if __name__ == "__main__":
    unittest.main()
