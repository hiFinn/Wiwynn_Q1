"""Independent synthetic cases for matching, failure coverage and error metrics."""

import copy
import itertools
import json
import unittest

import numpy as np

from animal_metrology.evaluation import evaluate_instances, match_instances
from animal_metrology.geometry import mask_iou


def point_mask(x, y, shape=(20, 30)):
    mask = np.zeros(shape, dtype=bool)
    mask[y, x] = True
    return mask


def reference_animals():
    first, second = np.zeros((20, 30), bool), np.zeros((20, 30), bool)
    first[:10, :10], second[:10, 10:20] = True, True
    return [
        {"id": 101, "mask": first, "eyes": {"left": point_mask(2, 2), "right": point_mask(6, 2)}},
        {
            "id": 202,
            "mask": second,
            "eyes": {"left": point_mask(12, 2), "right": point_mask(16, 2)},
        },
    ]


class EvaluationTests(unittest.TestCase):
    def test_global_iou_assignment_beats_greedy_matching(self):
        r1, r2, p1, p2 = [np.zeros((1, 30), bool) for _ in range(4)]
        r1[0, :10], r2[0, 10:20] = True, True
        p1[0, :6], p1[0, 10:15] = True, True
        p2[0, :3], p2[0, 20:25] = True, True
        result = match_instances([p1, p2], [r1, r2], min_iou=0.1)
        pairs = {(row["prediction_index"], row["reference_index"]) for row in result["matches"]}
        self.assertEqual(pairs, {(0, 1), (1, 0)})
        self.assertGreater(sum(row["iou"] for row in result["matches"]), mask_iou(p1, r1))

    def test_assignment_matches_exhaustive_optimum_on_small_masks(self):
        rng = np.random.default_rng(312)
        for _ in range(12):
            predictions = [rng.random((3, 4)) < 0.4 for _ in range(3)]
            references = [rng.random((3, 4)) < 0.4 for _ in range(3)]
            scores = np.zeros((3, 6))
            for i, pred in enumerate(predictions):
                for j, ref in enumerate(references):
                    iou = mask_iou(pred, ref) or 0
                    scores[i, j] = iou if iou >= 0.2 else 0
            optimum = max(
                sum(scores[i, assignment[i]] for i in range(3))
                for assignment in itertools.permutations(range(6), 3)
            )
            result = match_instances(predictions, references, min_iou=0.2)
            self.assertAlmostEqual(sum(row["iou"] for row in result["matches"]), optimum)

    def test_instance_order_does_not_change_correspondence(self):
        refs = reference_animals()
        preds = copy.deepcopy(list(reversed(refs)))
        preds[0]["id"], preds[1]["id"] = "animal_1", "animal_2"
        result = evaluate_instances(preds, refs)
        self.assertEqual(result["body"]["matched_count"], 2)
        self.assertEqual(result["body"]["per_instance"][0]["prediction_id"], "animal_2")
        self.assertEqual(result["eyes"]["mean_iou_available"], 1.0)
        self.assertEqual(result["distances"]["all"]["mae_px"], 0.0)
        self.assertEqual(result["distances"]["all"]["expected_count"], 3)
        json.dumps(result, allow_nan=False)

    def test_swapped_anatomical_sides_are_not_silently_corrected(self):
        refs = reference_animals()
        preds = copy.deepcopy(refs)
        for row in preds:
            row["eyes"]["left"], row["eyes"]["right"] = row["eyes"]["right"], row["eyes"]["left"]
        result = evaluate_instances(preds, refs)
        self.assertEqual(result["eyes"]["mean_iou_available"], 0.0)
        self.assertEqual(result["eyes"]["mean_centroid_error_px"], 4.0)
        # Symmetric distances alone would fail to reveal this semantic mistake.
        self.assertEqual(result["distances"]["inter_eye"]["mae_px"], 0.0)

    def test_missing_eye_reduces_coverage_and_remains_in_expected_cases(self):
        refs = reference_animals()
        preds = copy.deepcopy(refs)
        preds[0]["eyes"]["left"] = None
        result = evaluate_instances(preds, refs)
        self.assertEqual(result["eyes"]["coverage"], 0.75)
        self.assertEqual(result["eyes"]["mean_iou_available"], 1.0)
        self.assertEqual(result["eyes"]["mean_iou_all_reference_eyes"], 0.75)
        self.assertEqual(result["distances"]["inter_eye"]["coverage"], 0.5)
        self.assertEqual(result["distances"]["cross_animal_right_eye"]["coverage"], 1.0)
        self.assertEqual(result["distances"]["all"]["coverage"], 2 / 3)
        failed = result["distances"]["per_measurement"][0]
        self.assertEqual(failed["status"], "prediction_unavailable")
        self.assertIsNone(failed["absolute_error_px"])

    def test_missing_animal_and_false_positive_are_counted(self):
        refs = reference_animals()
        extra = {"id": "extra", "mask": np.zeros((20, 30), bool), "eyes": {}}
        extra["mask"][10:15, 20:25] = True
        result = evaluate_instances([copy.deepcopy(refs[0]), extra], refs)
        self.assertEqual(result["body"]["false_positive_count"], 1)
        self.assertEqual(result["body"]["missed_reference_count"], 1)
        self.assertEqual(result["body"]["mean_iou_all_references"], 0.5)
        self.assertEqual(result["eyes"]["coverage"], 0.5)
        self.assertEqual(result["distances"]["all"]["coverage"], 1 / 3)

    def test_no_predictions_reports_failures_not_nan_or_perfect_scores(self):
        result = evaluate_instances([], reference_animals())
        self.assertEqual(result["body"]["recall"], 0)
        self.assertEqual(result["eyes"]["coverage"], 0)
        self.assertEqual(result["eyes"]["mean_iou_all_reference_eyes"], 0)
        self.assertIsNone(result["eyes"]["mean_iou_available"])
        self.assertEqual(result["distances"]["all"]["unavailable_count"], 3)
        self.assertIsNone(result["distances"]["all"]["mae_px"])
        json.dumps(result, allow_nan=False)

    def test_known_center_and_distance_errors(self):
        refs = reference_animals()
        preds = copy.deepcopy(refs)
        preds[0]["eyes"]["left"] = point_mask(3, 2)
        result = evaluate_instances(preds, refs)
        self.assertEqual(result["eyes"]["mean_centroid_error_px"], 0.25)
        self.assertEqual(result["distances"]["inter_eye"]["mae_px"], 0.5)
        self.assertAlmostEqual(result["distances"]["all"]["mae_px"], 1 / 3)
        self.assertEqual(result["distances"]["per_measurement"][0]["relative_error_percent"], 25)

    def test_zero_reference_distance_does_not_divide_by_zero(self):
        refs = reference_animals()[:1]
        refs[0]["eyes"]["left"] = refs[0]["eyes"]["right"].copy()
        result = evaluate_instances(copy.deepcopy(refs), refs)
        self.assertEqual(result["distances"]["all"]["mae_px"], 0)
        self.assertEqual(result["distances"]["all"]["zero_reference_distance_count"], 1)
        self.assertIsNone(result["distances"]["all"]["mean_relative_error_percent"])
        json.dumps(result, allow_nan=False)

    def test_missing_reference_eyes_are_unscorable_and_not_counted_as_failures(self):
        refs = reference_animals()[:1]
        refs[0]["eyes"] = {}
        result = evaluate_instances(copy.deepcopy(refs), refs)
        self.assertEqual(result["eyes"]["expected_count"], 0)
        self.assertIsNone(result["eyes"]["coverage"])
        self.assertEqual(result["distances"]["all"]["expected_count"], 0)
        self.assertEqual(
            result["distances"]["per_measurement"][0]["status"], "reference_unavailable"
        )

    def test_invalid_reference_masks_and_dimensions_are_rejected(self):
        refs = reference_animals()
        refs[0]["mask"][:] = False
        with self.assertRaises(ValueError):
            evaluate_instances([], refs)
        with self.assertRaises(ValueError):
            match_instances([np.ones((2, 2))], [np.ones((3, 3))])
        with self.assertRaises(ValueError):
            match_instances([], [], min_iou=float("nan"))

    def test_empty_sets_have_no_fabricated_scores(self):
        result = evaluate_instances([], [])
        self.assertIsNone(result["body"]["mean_iou_all_references"])
        self.assertIsNone(result["eyes"]["coverage"])
        self.assertIsNone(result["distances"]["all"]["mae_px"])
        self.assertEqual(result["distances"]["per_measurement"], [])
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
