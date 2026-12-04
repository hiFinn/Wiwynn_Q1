"""Image-plane geometry, independent of models, annotations and image filenames.

Coordinates are ``(x, y)`` in the *original* image, with pixel centers indexed
from ``(0, 0)``. A mask centroid is not a pupil center or a 3-D anatomical point.
"""

from __future__ import annotations

from itertools import combinations
from math import hypot, isfinite
from typing import Any, Mapping, Sequence

import numpy as np


def binary_mask(mask: Any) -> np.ndarray:
    """Validate a 2-D binary mask and return bool pixels without resizing.

    Bool, 0/1 and 0/255 masks are accepted. Probability maps are rejected: callers
    must select their threshold explicitly before invoking a measurement.
    """
    array = np.asarray(mask)
    if array.ndim != 2 or 0 in array.shape:
        raise ValueError("A mask must be a nonempty two-dimensional array.")
    if array.dtype.kind not in "buif" or not np.isfinite(array).all():
        raise ValueError("Mask pixels must be finite binary numeric values.")
    if not np.isin(array, (0, 1, 255)).all():
        raise ValueError("Expected a binary mask; threshold probability maps first.")
    return array != 0


def mask_centroid(mask: Any | None) -> tuple[float, float] | None:
    """Return the binary-mask centroid as ``(x, y)``; missing/empty means None."""
    if mask is None:
        return None
    y, x = np.nonzero(binary_mask(mask))
    if not len(x):
        return None
    return float(x.mean()), float(y.mean())


def _mask_pair(first: Any, second: Any) -> tuple[np.ndarray, np.ndarray]:
    first_array, second_array = binary_mask(first), binary_mask(second)
    if first_array.shape != second_array.shape:
        raise ValueError("Masks must use the same original-image coordinate frame.")
    return first_array, second_array


def mask_iou(first: Any, second: Any) -> float | None:
    """Intersection over union; two empty masks are unscorable, not perfect."""
    first_array, second_array = _mask_pair(first, second)
    union = int(np.count_nonzero(first_array | second_array))
    if union == 0:
        return None
    return float(np.count_nonzero(first_array & second_array) / union)


def mask_dice(first: Any, second: Any) -> float | None:
    """Dice overlap; two empty masks return None, one empty mask returns zero."""
    first_array, second_array = _mask_pair(first, second)
    total = int(first_array.sum()) + int(second_array.sum())
    if total == 0:
        return None
    return float(2 * np.count_nonzero(first_array & second_array) / total)


def _point(point: Sequence[float]) -> tuple[float, float]:
    try:
        if len(point) != 2:
            raise ValueError
        x, y = float(point[0]), float(point[1])
    except (TypeError, ValueError, IndexError) as exc:
        raise ValueError("A point must contain exactly two numeric coordinates.") from exc
    if not isfinite(x) or not isfinite(y):
        raise ValueError("Point coordinates must be finite.")
    return x, y


def euclidean_distance(
    first: Sequence[float] | None, second: Sequence[float] | None
) -> float | None:
    """Return distance in the input coordinate units; a missing point means None."""
    if first is None or second is None:
        return None
    x1, y1 = _point(first)
    x2, y2 = _point(second)
    distance = float(hypot(x2 - x1, y2 - y1))
    if not isfinite(distance):
        raise ValueError("Point coordinates overflow the supported distance range.")
    return distance


def validate_calibration(calibration: Mapping[str, Any] | None) -> dict | None:
    """Validate an explicit, isotropic image-plane scale.

    Expected dictionary::

        {"reference_length": 10.0, "reference_pixels": 200.0,
         "unit": "mm", "same_plane": True}

    ``same_plane=True`` asserts that both measured points and the reference are
    in the calibrated plane and a single isotropic scale is applicable (e.g.
    perspective/lens distortion have already been addressed). The software
    cannot infer or verify this from an uncalibrated photograph. Do not share a
    scale across animals at different depths. Without this dictionary, only
    pixel distances are reported. No physical measurement is guessed.
    """
    if calibration is None:
        return None
    if not isinstance(calibration, Mapping) or calibration.get("same_plane") is not True:
        raise ValueError("Calibration requires an explicit same_plane=True assertion.")
    try:
        length = float(calibration["reference_length"])
        pixels = float(calibration["reference_pixels"])
        unit = calibration["unit"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Calibration needs reference_length, reference_pixels and unit.") from exc
    if any(isinstance(calibration[key], bool) for key in ("reference_length", "reference_pixels")):
        raise ValueError("Calibration lengths must be numbers, not booleans.")
    if not isfinite(length) or not isfinite(pixels) or length <= 0 or pixels <= 0:
        raise ValueError("Calibration lengths must be finite and strictly positive.")
    if not isinstance(unit, str) or not unit.strip():
        raise ValueError("Calibration unit must be a nonempty string.")
    scale = length / pixels
    if not isfinite(scale) or scale <= 0:
        raise ValueError("Calibration scale is outside the supported numeric range.")
    return {
        "reference_length": length,
        "reference_pixels": pixels,
        "unit": unit.strip(),
        "same_plane": True,
        "units_per_pixel": scale,
    }


def _physical(distance: float | None, calibration: dict | None) -> float | None:
    if distance is None or calibration is None:
        return None
    value = float(distance * calibration["units_per_pixel"])
    if not isfinite(value):
        raise ValueError("Physical distance exceeds the supported numeric range.")
    return value


def _coverage(available: int, expected: int) -> dict:
    return {
        "available": available,
        "expected": expected,
        "fraction": float(available / expected) if expected else None,
    }


def measure_animals(
    animals: Sequence[Mapping[str, Any]], calibration: Mapping[str, Any] | None = None
) -> dict:
    """Measure each animal's two eyes and every unordered pair of right eyes.

    Each instance has ``id`` and ``eyes={"left": mask|None, "right": mask|None}``.
    Optional ``mask`` is the whole-animal mask. All present masks must have the
    same 2-D image dimensions. Low-confidence/undetectable eyes must be passed
    as None; an empty mask is also treated as unavailable. Left/right labels
    are *anatomical*, supplied by the pose pipeline, never sorted by x here.

    The result contains JSON-compatible lists/numbers. A zero distance is a
    valid coincident-center measurement; absent eyes always yield None, a
    status/reason, and reduced coverage instead of a fabricated zero.
    """
    calibrated = validate_calibration(calibration)
    seen_ids: set = set()
    shape = None
    output = []
    for animal in animals:
        animal_id = animal["id"]
        if isinstance(animal_id, bool) or not isinstance(animal_id, (str, int)):
            raise ValueError("Animal ids must be strings or integers.")
        if animal_id in seen_ids:
            raise ValueError("Animal ids must be unique.")
        seen_ids.add(animal_id)
        eyes = animal.get("eyes") or {}
        if not isinstance(eyes, Mapping):
            raise ValueError("eyes must map anatomical left/right to masks or None.")
        for mask in (animal.get("mask"), eyes.get("left"), eyes.get("right")):
            if mask is not None:
                current = binary_mask(mask).shape
                if shape is not None and current != shape:
                    raise ValueError("All masks must be mapped back to the same original image.")
                shape = current
        left, right = mask_centroid(eyes.get("left")), mask_centroid(eyes.get("right"))
        distance = euclidean_distance(left, right)
        missing = [side for side, center in (("left", left), ("right", right)) if center is None]
        output.append(
            {
                "animal_id": animal_id,
                "left_eye_center": list(left) if left is not None else None,
                "right_eye_center": list(right) if right is not None else None,
                "inter_eye_distance_px": distance,
                "inter_eye_distance_physical": _physical(distance, calibrated),
                "physical_unit": calibrated["unit"] if calibrated else None,
                "status": "ok" if distance is not None else "unavailable",
                "reason": "missing_or_empty_" + "_and_".join(missing) + "_eye" if missing else None,
            }
        )
    pairs = []
    for first, second in combinations(output, 2):
        distance = euclidean_distance(first["right_eye_center"], second["right_eye_center"])
        pairs.append(
            {
                "animal_a_id": first["animal_id"],
                "animal_b_id": second["animal_id"],
                "right_eye_distance_px": distance,
                "right_eye_distance_physical": _physical(distance, calibrated),
                "physical_unit": calibrated["unit"] if calibrated else None,
                "status": "ok" if distance is not None else "unavailable",
                "reason": None
                if distance is not None
                else "one_or_both_right_eyes_missing_or_empty",
            }
        )
    return {
        "coordinate_space": "original_image_pixels",
        "calibration": calibrated,
        "animals": output,
        "right_eye_pairs": pairs,
        "coverage": {
            "inter_eye": _coverage(sum(row["status"] == "ok" for row in output), len(output)),
            "cross_animal_right_eye": _coverage(
                sum(row["status"] == "ok" for row in pairs), len(pairs)
            ),
        },
    }
