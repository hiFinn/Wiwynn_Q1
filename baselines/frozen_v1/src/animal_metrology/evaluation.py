"""Reference-only evaluation of animal/eye masks and image-plane measurements.

There is deliberately no annotation loading or model inference in this module.
The caller supplies predictions and references separately. References must never
be used to generate the predictions that are evaluated here.
"""

from __future__ import annotations

from itertools import combinations
from math import isfinite, sqrt
from typing import Any, Mapping, Sequence

import numpy as np

from .geometry import binary_mask, euclidean_distance, mask_centroid, mask_dice, mask_iou


def _maximum_weight_assignment(weights: np.ndarray) -> list[int]:
    """Rectangular Hungarian assignment; rows <= columns, without SciPy.

    The caller appends zero-weight dummy columns so every prediction can remain
    unmatched. This optimizes the total eligible IoU, rather than greedily
    taking overlaps or depending on instance order.
    """
    n, m = weights.shape
    if not n:
        return []
    if n > m:
        raise ValueError("Assignment requires at least as many columns as rows.")
    cost = -weights
    u, v = np.zeros(n + 1), np.zeros(m + 1)
    owner, way = np.zeros(m + 1, dtype=int), np.zeros(m + 1, dtype=int)
    for row in range(1, n + 1):
        owner[0] = row
        minimum = np.full(m + 1, np.inf)
        used = np.zeros(m + 1, dtype=bool)
        column = 0
        while True:
            used[column] = True
            current_row = owner[column]
            delta, next_column = np.inf, 0
            for candidate in range(1, m + 1):
                if used[candidate]:
                    continue
                residual = cost[current_row - 1, candidate - 1] - u[current_row] - v[candidate]
                if residual < minimum[candidate]:
                    minimum[candidate], way[candidate] = residual, column
                if minimum[candidate] < delta:
                    delta, next_column = minimum[candidate], candidate
            for candidate in range(m + 1):
                if used[candidate]:
                    u[owner[candidate]] += delta
                    v[candidate] -= delta
                else:
                    minimum[candidate] -= delta
            column = next_column
            if owner[column] == 0:
                break
        while column:
            previous = way[column]
            owner[column] = owner[previous]
            column = previous
    assigned = [-1] * n
    for column in range(1, m + 1):
        if owner[column]:
            assigned[owner[column] - 1] = column - 1
    return assigned


def match_instances(
    prediction_masks: Sequence[Any], reference_masks: Sequence[Any], min_iou: float = 0.1
) -> dict:
    """Maximum-total-IoU one-to-one body-mask assignment with optional misses.

    Only overlaps with ``IoU > 0`` and ``IoU >= min_iou`` are eligible. Empty
    masks and below-threshold overlaps remain unmatched. Both empty lists are
    legal. The threshold must be fixed before evaluating a held-out image.
    """
    if not isfinite(min_iou) or not 0 <= min_iou <= 1:
        raise ValueError("min_iou must be a finite number between zero and one.")
    predictions = [binary_mask(mask) for mask in prediction_masks]
    references = [binary_mask(mask) for mask in reference_masks]
    all_masks = predictions + references
    if all_masks and any(mask.shape != all_masks[0].shape for mask in all_masks):
        raise ValueError("All instance masks must use the same image dimensions.")
    n, m = len(predictions), len(references)
    scores = np.zeros((n, m + n), dtype=float)
    for i, predicted in enumerate(predictions):
        for j, reference in enumerate(references):
            overlap = mask_iou(predicted, reference)
            if overlap is not None and overlap > 0 and overlap >= min_iou:
                scores[i, j] = overlap
    matches = []
    for i, j in enumerate(_maximum_weight_assignment(scores)):
        if j < m and scores[i, j] > 0:
            matches.append(
                {"prediction_index": i, "reference_index": j, "iou": float(scores[i, j])}
            )
    matched_predictions = {match["prediction_index"] for match in matches}
    matched_references = {match["reference_index"] for match in matches}
    return {
        "method": "maximum_total_iou_one_to_one",
        "min_iou": float(min_iou),
        "matches": matches,
        "unmatched_prediction_indices": [i for i in range(n) if i not in matched_predictions],
        "unmatched_reference_indices": [i for i in range(m) if i not in matched_references],
    }


def _mean(values: Sequence[float]) -> float | None:
    return float(sum(values) / len(values)) if values else None


def _ratio(numerator: int, denominator: int) -> float | None:
    return float(numerator / denominator) if denominator else None


def _instances(items: Sequence[Mapping[str, Any]], reference: bool) -> list[dict]:
    output, ids = [], set()
    for item in items:
        item_id = item["id"]
        if isinstance(item_id, bool) or not isinstance(item_id, (str, int)):
            raise ValueError("Instance ids must be strings or integers.")
        if item_id in ids:
            raise ValueError("Instance ids must be unique within each input list.")
        ids.add(item_id)
        body = binary_mask(item["mask"])
        if reference and not body.any():
            raise ValueError("An empty reference body mask is invalid ground-truth data.")
        eyes = item.get("eyes") or {}
        if not isinstance(eyes, Mapping):
            raise ValueError("eyes must map anatomical left/right to masks or None.")
        normalized_eyes = {}
        for side in ("left", "right"):
            eye = eyes.get(side)
            normalized_eyes[side] = binary_mask(eye) if eye is not None else None
            if eye is not None and normalized_eyes[side].shape != body.shape:
                raise ValueError("Eye masks must have the same dimensions as the body mask.")
        output.append({"id": item_id, "mask": body, "eyes": normalized_eyes})
    return output


def _distance_record(
    kind: str, refs: list, preds: list, reference_distance, predicted_distance
) -> dict:
    error = None
    relative = None
    if reference_distance is not None and predicted_distance is not None:
        error = float(abs(predicted_distance - reference_distance))
        if reference_distance > 0:
            relative = float(100 * error / reference_distance)
    status = "ok"
    if reference_distance is None:
        status = "reference_unavailable"
    elif predicted_distance is None:
        status = "prediction_unavailable"
    return {
        "kind": kind,
        "reference_animal_ids": refs,
        "prediction_animal_ids": preds,
        "reference_distance_px": reference_distance,
        "predicted_distance_px": predicted_distance,
        "absolute_error_px": error,
        "relative_error_percent": relative,
        "status": status,
    }


def _distance_summary(records: Sequence[dict]) -> dict:
    expected = [row for row in records if row["reference_distance_px"] is not None]
    available = [row for row in expected if row["predicted_distance_px"] is not None]
    errors = [row["absolute_error_px"] for row in available]
    relative = [
        row["relative_error_percent"]
        for row in available
        if row["relative_error_percent"] is not None
    ]
    return {
        "total_case_count": len(records),
        "expected_count": len(expected),
        "available_count": len(available),
        "unavailable_count": len(expected) - len(available),
        "coverage": _ratio(len(available), len(expected)),
        "mae_px": _mean(errors),
        "rmse_px": float(sqrt(sum(error * error for error in errors) / len(errors)))
        if errors
        else None,
        "max_absolute_error_px": max(errors) if errors else None,
        "mean_relative_error_percent": _mean(relative),
        "relative_error_count": len(relative),
        "zero_reference_distance_count": sum(row["reference_distance_px"] == 0 for row in expected),
    }


def evaluate_instances(
    predictions: Sequence[Mapping[str, Any]],
    references: Sequence[Mapping[str, Any]],
    min_match_iou: float = 0.1,
) -> dict:
    """Evaluate separately supplied original-image animal and eye masks.

    Instances use ``{id, mask, eyes: {left: mask|None, right: mask|None}}``.
    Whole-animal references come from COCO; eye references come from the
    separately reviewed annotation set. Missing/low-confidence eye predictions
    must be None or empty masks. Eye comparisons follow their anatomical side
    after maximum-total-IoU body assignment; no left/right permutation or index
    matching is allowed. Missing reference eyes are unscorable, not negatives.

    Accuracy among available predictions is always accompanied by coverage.
    Additional all-reference IoU/Dice means give zero to missing predictions.
    Unmatched predicted bodies are reported as false positives. All expected
    distances, including failures, appear in ``distances.per_measurement``.
    These per-image case metrics are not COCO AP or a generalization estimate.
    """
    pred = _instances(predictions, reference=False)
    ref = _instances(references, reference=True)
    matching = match_instances(
        [row["mask"] for row in pred], [row["mask"] for row in ref], min_match_iou
    )
    by_reference = {row["reference_index"]: row["prediction_index"] for row in matching["matches"]}
    body_rows, eye_rows, reference_centers, predicted_centers = [], [], {}, {}
    for ref_index, reference in enumerate(ref):
        pred_index = by_reference.get(ref_index)
        predicted = pred[pred_index] if pred_index is not None else None
        body_rows.append(
            {
                "reference_id": reference["id"],
                "prediction_id": predicted["id"] if predicted is not None else None,
                "iou": mask_iou(predicted["mask"], reference["mask"])
                if predicted is not None
                else 0.0,
                "dice": mask_dice(predicted["mask"], reference["mask"])
                if predicted is not None
                else 0.0,
                "status": "matched" if predicted is not None else "prediction_unavailable",
            }
        )
        reference_centers[ref_index], predicted_centers[ref_index] = {}, {}
        for side in ("left", "right"):
            reference_eye = reference["eyes"][side]
            predicted_eye = predicted["eyes"][side] if predicted is not None else None
            reference_center, predicted_center = (
                mask_centroid(reference_eye),
                mask_centroid(predicted_eye),
            )
            reference_centers[ref_index][side] = reference_center
            predicted_centers[ref_index][side] = predicted_center
            scoreable = reference_center is not None and predicted_center is not None
            if reference_center is None:
                status, reason = "reference_unavailable", "reference_eye_missing_or_empty"
            elif predicted_center is None:
                status = "prediction_unavailable"
                reason = (
                    "animal_unmatched" if predicted is None else "predicted_eye_missing_or_empty"
                )
            else:
                status, reason = "ok", None
            eye_rows.append(
                {
                    "reference_id": reference["id"],
                    "prediction_id": predicted["id"] if predicted is not None else None,
                    "side": side,
                    "reference_center_xy": list(reference_center)
                    if reference_center is not None
                    else None,
                    "predicted_center_xy": list(predicted_center)
                    if predicted_center is not None
                    else None,
                    "iou": mask_iou(predicted_eye, reference_eye) if scoreable else None,
                    "dice": mask_dice(predicted_eye, reference_eye) if scoreable else None,
                    "centroid_error_px": euclidean_distance(predicted_center, reference_center),
                    "status": status,
                    "reason": reason,
                }
            )
    distances = []
    for index, reference in enumerate(ref):
        predicted_index = by_reference.get(index)
        distances.append(
            _distance_record(
                "inter_eye",
                [reference["id"]],
                [pred[predicted_index]["id"] if predicted_index is not None else None],
                euclidean_distance(
                    reference_centers[index]["left"], reference_centers[index]["right"]
                ),
                euclidean_distance(
                    predicted_centers[index]["left"], predicted_centers[index]["right"]
                ),
            )
        )
    for first, second in combinations(range(len(ref)), 2):
        distances.append(
            _distance_record(
                "cross_animal_right_eye",
                [ref[first]["id"], ref[second]["id"]],
                [
                    pred[by_reference[i]]["id"] if i in by_reference else None
                    for i in (first, second)
                ],
                euclidean_distance(
                    reference_centers[first]["right"], reference_centers[second]["right"]
                ),
                euclidean_distance(
                    predicted_centers[first]["right"], predicted_centers[second]["right"]
                ),
            )
        )
    expected_eyes = [row for row in eye_rows if row["reference_center_xy"] is not None]
    available_eyes = [row for row in expected_eyes if row["status"] == "ok"]
    errors = [row["centroid_error_px"] for row in available_eyes]
    matched_bodies = [row for row in body_rows if row["status"] == "matched"]
    return {
        "matching": matching,
        "body": {
            "reference_count": len(ref),
            "prediction_count": len(pred),
            "matched_count": len(matched_bodies),
            "false_positive_count": len(matching["unmatched_prediction_indices"]),
            "missed_reference_count": len(matching["unmatched_reference_indices"]),
            "precision": _ratio(len(matched_bodies), len(pred)),
            "recall": _ratio(len(matched_bodies), len(ref)),
            "mean_iou_matched": _mean([row["iou"] for row in matched_bodies]),
            "mean_dice_matched": _mean([row["dice"] for row in matched_bodies]),
            "mean_iou_all_references": _mean([row["iou"] for row in body_rows]),
            "mean_dice_all_references": _mean([row["dice"] for row in body_rows]),
            "unmatched_prediction_ids": [
                pred[i]["id"] for i in matching["unmatched_prediction_indices"]
            ],
            "per_instance": body_rows,
        },
        "eyes": {
            "total_reference_eye_slots": 2 * len(ref),
            "expected_count": len(expected_eyes),
            "available_count": len(available_eyes),
            "unavailable_count": len(expected_eyes) - len(available_eyes),
            "coverage": _ratio(len(available_eyes), len(expected_eyes)),
            "prediction_eye_count_including_unmatched_animals": sum(
                mask_centroid(eye) is not None for animal in pred for eye in animal["eyes"].values()
            ),
            "mean_iou_available": _mean([row["iou"] for row in available_eyes]),
            "mean_dice_available": _mean([row["dice"] for row in available_eyes]),
            "mean_iou_all_reference_eyes": _mean(
                [row["iou"] if row["iou"] is not None else 0.0 for row in expected_eyes]
            ),
            "mean_dice_all_reference_eyes": _mean(
                [row["dice"] if row["dice"] is not None else 0.0 for row in expected_eyes]
            ),
            "mean_centroid_error_px": _mean(errors),
            "centroid_rmse_px": float(sqrt(sum(error * error for error in errors) / len(errors)))
            if errors
            else None,
            "max_centroid_error_px": max(errors) if errors else None,
            "per_eye": eye_rows,
        },
        "distances": {
            "inter_eye": _distance_summary(
                [row for row in distances if row["kind"] == "inter_eye"]
            ),
            "cross_animal_right_eye": _distance_summary(
                [row for row in distances if row["kind"] == "cross_animal_right_eye"]
            ),
            "all": _distance_summary(distances),
            "per_measurement": distances,
        },
        "metric_scope": "Per-image matched-instance metrics, not COCO AP. Errors are conditional on availability; always report coverage.",
    }
