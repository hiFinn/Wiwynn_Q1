"""Assess output completeness without claiming detection recall or accuracy."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import isfinite
from numbers import Real
from typing import Any

MINIMUM_ANIMALS = 2


def _finite_nonnegative(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        return isfinite(value) and value >= 0
    except OverflowError:
        return False


def _valid_center(point: Any) -> bool:
    return (
        isinstance(point, Sequence)
        and len(point) == 2
        and all(_finite_nonnegative(value) for value in point)
    )


def assess_completion(
    measurements: Mapping[str, Any],
    instance_guidance: Mapping[str, Any] | None = None,
) -> dict:
    """Return schema 1.1 status, completion metadata, and Chinese warnings.

    Input is the measurement dictionary produced by ``measure_animals``. Inspect
    its actual rows instead of trusting cached coverage fractions. A finite,
    nonnegative distance (including zero) and valid endpoints are required.
    Completion describes only detected instances; it never verifies accuracy
    or establishes that every animal in the original image was detected.
    Optional head-guidance diagnostics can expose unresolved instances beyond
    the returned measurement rows. Such evidence must also prevent completion.
    Legacy pipelines without these diagnostics retain their original behavior.
    """
    animals = measurements["animals"]
    by_id = {animal["animal_id"]: animal for animal in animals}
    detected = len(animals)
    measurable = sum(
        animal.get("status") == "ok"
        and _finite_nonnegative(animal.get("inter_eye_distance_px"))
        and _valid_center(animal.get("left_eye_center"))
        and _valid_center(animal.get("right_eye_center"))
        for animal in animals
    )
    valid_pairs = set()
    for pair in measurements["right_eye_pairs"]:
        first, second = pair["animal_a_id"], pair["animal_b_id"]
        if (
            first != second
            and first in by_id
            and second in by_id
            and pair.get("status") == "ok"
            and _finite_nonnegative(pair.get("right_eye_distance_px"))
            and _valid_center(by_id[first].get("right_eye_center"))
            and _valid_center(by_id[second].get("right_eye_center"))
        ):
            valid_pairs.add(frozenset((first, second)))
    available_pairs = len(valid_pairs)

    missing, warnings = [], []
    if detected < MINIMUM_ANIMALS:
        missing.append("insufficient_animals")
        warnings.append(
            f"目前偵測到 {detected} 隻動物；題目至少需要 {MINIMUM_ANIMALS} 隻。"
        )
    if measurable < detected:
        missing.append("missing_inter_eye_measurements")
        warnings.append(
            f"已偵測的 {detected} 隻動物中，有 {detected - measurable} 隻缺少有效的雙眼距離；"
            "可能有眼睛未成功分割，或量測值無效。"
        )
    if available_pairs < 1:
        missing.append("no_valid_right_eye_pair")
        warnings.append("目前沒有有效的跨動物右眼距離；至少需要 1 對。")
    if instance_guidance is not None:
        unresolved = instance_guidance.get("unresolved_groups", [])
        unmatched = instance_guidance.get("unmatched_heads", [])
        if unresolved or (
            instance_guidance.get("status") == "unresolved" and not unmatched
        ):
            missing.append("unresolved_body_instances")
            warnings.append(
                "頭部引導仍有未解決的動物實例分割；可能有多隻動物共用輪廓，"
                "即使其他動物量測齊全，也不能判定完成。"
            )
        if unmatched:
            missing.append("unmatched_head_candidates")
            warnings.append(
                f"有 {len(unmatched)} 個頭部候選未能對應有效的動物輪廓，可能有漏檢或誤檢；"
                "需要解決這些候選後才能判定完成。"
            )
    warnings.extend(
        [
            "完成狀態僅表示已偵測動物的必要量測項目齊全，不代表分割或量測準確；本次分析未驗證準確度。",
            "此判定僅涵蓋已偵測的動物；是否仍有未偵測動物未知。",
        ]
    )

    requirements_met = not missing
    if detected == 0:
        status = "no_supported_animals"
    elif detected < MINIMUM_ANIMALS:
        status = "insufficient_animals"
    elif requirements_met:
        status = "complete"
    elif measurable or available_pairs:
        status = "partial"
    else:
        status = "unmeasurable"
    return {
        "status": status,
        "completion": {
            "requirements_met": requirements_met,
            "minimum_animals": MINIMUM_ANIMALS,
            "detected_animals": detected,
            "measurable_animals": measurable,
            "available_right_eye_pairs": available_pairs,
            "missing_requirements": missing,
            "scope": "detected_instances_only",
            "accuracy_verified": False,
        },
        "warnings": warnings,
    }
