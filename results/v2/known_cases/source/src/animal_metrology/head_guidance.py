"""Model-only head/body association and all-or-none instance splitting.

Geometry and candidate decisions are independent of model runtimes. A caller
supplies a SAM callback; no references, image identities or files are read here.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from numbers import Real
from typing import Any

import numpy as np

from .grounding import filter_head_boxes

MINIMUM_HEAD_MASK_COVERAGE = 0.5
SPLIT_UNRESOLVED_REASON = "multi_head_split_unresolved"


def empty_guidance_audit(enabled: bool = False) -> dict[str, Any]:
    return {
        "enabled": enabled, "status": "ok" if enabled else "disabled",
        "unresolved_groups": [], "unmatched_heads": [], "head_candidates": [],
        "heads": [], "associations": {}, "body_groups": [],
    }


def _boxes(boxes: Sequence, image_shape: tuple[int, int]) -> np.ndarray:
    result = np.asarray(boxes, dtype=np.float64)
    if result.shape == (0,):
        result = result.reshape(0, 4)
    height, width = image_shape
    if height <= 0 or width <= 0:
        raise ValueError("image_shape must contain positive height and width")
    if result.ndim != 2 or result.shape[1] != 4 or not np.isfinite(result).all():
        raise ValueError("head boxes must be finite Nx4 xyxy coordinates")
    if (np.any(result[:, 2:] <= result[:, :2]) or np.any(result < 0)
            or np.any(result > [width, height, width, height])):
        raise ValueError("head boxes must be nondegenerate and clipped to the source image")
    return result


def _centers(boxes: np.ndarray) -> np.ndarray:
    return ((boxes[:, :2] + boxes[:, 2:]) / 2).astype(np.float32)


def _pixel_centers(boxes: np.ndarray, image_shape: tuple[int, int]) -> np.ndarray:
    height, width = image_shape
    return np.clip(np.rint(_centers(boxes)).astype(int), [0, 0], [width - 1, height - 1])


def associate_heads(
    bodies: Sequence[dict], head_boxes: Sequence, image_shape: tuple[int, int], *,
    minimum_mask_coverage: float = MINIMUM_HEAD_MASK_COVERAGE,
) -> dict[str, Any]:
    """Assign each head once, while allowing multiple heads to one merged body.

    A cat body qualifies if the sampled head center is in its predicted mask or
    the mask covers at least half the rasterized head box. Rank by center
    inclusion, smaller mask area, coverage, body score, then original index.
    A fused mask must not steal a head from a more specific body solely because
    the fused foreground covers more of that head box.
    The full pair matrix remains available to inspect competing assignments.
    Other categories are preserved by the caller but never receive cat heads.
    """
    if (isinstance(minimum_mask_coverage, bool) or not isinstance(minimum_mask_coverage, Real)
            or not np.isfinite(minimum_mask_coverage) or not 0 <= minimum_mask_coverage <= 1):
        raise ValueError("minimum_mask_coverage must be a finite number from 0 through 1")
    boxes = _boxes(head_boxes, image_shape)
    pixels = _pixel_centers(boxes, image_shape)
    pair_rows, by_head = [], [[] for _ in boxes]
    for body_index, body in enumerate(bodies):
        mask = body["mask"]
        if not isinstance(mask, np.ndarray) or mask.dtype != bool or mask.shape != image_shape:
            raise ValueError("body masks must be boolean arrays in original image dimensions")
        score = float(body["score"])
        if not np.isfinite(score):
            raise ValueError("body scores must be finite")
        area = int(mask.sum())
        for head_index, (box, pixel) in enumerate(zip(boxes, pixels)):
            x0, y0 = np.floor(box[:2]).astype(int)
            x1, y1 = np.ceil(box[2:]).astype(int)
            coverage = float(mask[y0:y1, x0:x1].mean())
            center_inside = bool(mask[pixel[1], pixel[0]])
            eligible = body.get("category") == "cat" and (
                center_inside or coverage >= minimum_mask_coverage
            )
            row = {"body_index": body_index, "head_index": head_index,
                   "center_in_mask": center_inside, "mask_coverage": coverage,
                   "body_area_px": area, "eligible": eligible}
            pair_rows.append(row)
            if eligible:
                rank = (center_inside, -area, coverage, score, -body_index)
                by_head[head_index].append((rank, body_index))
    head_to_body = [max(options)[1] if options else None for options in by_head]
    body_to_heads = [[] for _ in bodies]
    for head_index, body_index in enumerate(head_to_body):
        if body_index is not None:
            body_to_heads[body_index].append(head_index)
    return {
        "minimum_mask_coverage": float(minimum_mask_coverage),
        "head_to_body": head_to_body, "body_to_heads": body_to_heads,
        "pairs": pair_rows,
        "unmatched_head_indices": [i for i, body in enumerate(head_to_body) if body is None],
    }


def build_split_prompt(
    head_index: int, head_boxes: Sequence, raw_candidates: Sequence[dict],
    image_shape: tuple[int, int],
) -> dict[str, Any]:
    """Use one positive head, all other heads negative, and an unambiguous outer."""
    boxes = _boxes(head_boxes, image_shape)
    if not 0 <= head_index < len(boxes):
        raise ValueError("head_index is outside the detected head list")
    points = _centers(boxes)
    head = boxes[head_index]
    head_area = float(np.prod(head[2:] - head[:2]))
    outers = []
    for candidate in raw_candidates:
        box = np.asarray(candidate["bbox"], dtype=np.float64)
        if box.shape != (4,) or not np.isfinite(box).all() or np.any(box[2:] <= box[:2]):
            continue
        area = float(np.prod(box[2:] - box[:2]))
        intersection = np.prod(np.maximum(0, np.minimum(box[2:], head[2:])
                                           - np.maximum(box[:2], head[:2])))
        if intersection / head_area >= 0.9 and area >= 1.8 * head_area:
            outers.append((area, candidate["index"], box))
    outer = min(outers, key=lambda item: (item[0], item[1])) if outers else None
    proposed = None if outer is None else outer[2]
    included = [] if proposed is None else [
        index for index, point in enumerate(points)
        if np.all(point >= proposed[:2]) and np.all(point <= proposed[2:])
    ]
    chosen = proposed if len(included) <= 1 else None
    point_order = [head_index] + [index for index in range(len(points)) if index != head_index]
    return {
        "head_index": head_index, "point_head_indices": point_order,
        "point_coords": points[point_order].tolist(),
        "point_labels": [1] + [0] * (len(points) - 1),
        "box": None if chosen is None else chosen.tolist(),
        "proposed_outer_box": None if proposed is None else proposed.tolist(),
        "proposed_outer_candidate_index": None if outer is None else outer[1],
        "head_indices_inside_proposed_outer": included,
        "box_omission_reason": (
            "no_containing_outer" if proposed is None else
            "outer_contains_multiple_heads" if chosen is None else None
        ),
    }


def select_split_candidate(
    masks: np.ndarray, scores: Sequence[float], head_index: int,
    head_boxes: Sequence, image_shape: tuple[int, int],
) -> dict[str, Any]:
    """Require head ownership and a body-sized mask before ranking SAM scores."""
    boxes = _boxes(head_boxes, image_shape)
    if not 0 <= head_index < len(boxes):
        raise ValueError("head_index is outside the detected head list")
    if (not isinstance(masks, np.ndarray) or masks.dtype != bool or masks.ndim != 3
            or masks.shape[1:] != image_shape):
        raise ValueError("SAM masks must be NxHxW boolean arrays in original image coordinates")
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(masks),):
        raise ValueError("SAM scores must have one value per candidate mask")
    points = _pixel_centers(boxes, image_shape)
    head_area = float(np.prod(boxes[head_index, 2:] - boxes[head_index, :2]))
    candidates = []
    for index, (mask, score) in enumerate(zip(masks, scores)):
        inclusion = mask[points[:, 1], points[:, 0]].tolist()
        area = int(mask.sum())
        reasons = []
        if not np.isfinite(score):
            reasons.append("nonfinite_sam_score")
        if not inclusion[head_index]:
            reasons.append("positive_head_center_excluded")
        if any(included for other, included in enumerate(inclusion) if other != head_index):
            reasons.append("negative_head_center_included")
        if area <= head_area:
            reasons.append("mask_not_larger_than_head_box")
        candidates.append({
            "index": index, "sam_score": float(score) if np.isfinite(score) else None,
            "area_px": area, "head_center_inclusion": inclusion,
            "rejection_reasons": reasons, "eligible": not reasons,
        })
    eligible = [candidate for candidate in candidates if candidate["eligible"]]
    selection = max(eligible, key=lambda candidate: candidate["sam_score"]) if eligible else None
    return {"selected_index": None if selection is None else selection["index"],
            "candidates": candidates}


def refine_instances(
    bodies: Sequence[dict], raw_heads: dict, image_shape: tuple[int, int],
    segment_body: Callable[[dict], tuple[np.ndarray, Sequence[float]]],
) -> tuple[list[dict], dict]:
    """Retain ordinary bodies and replace a merged group only if every split works.

    The SAM callback is invoked only for bodies assigned more than one head.
    Inputs and masks are never modified. Failed groups keep one original mask,
    marked unresolved; the pipeline must abstain from their eye measurements.
    """
    filtered = filter_head_boxes(**raw_heads)
    heads = [
        {"bbox": box, "score": score, "label": label, "candidate_index": candidate_index}
        for box, score, label, candidate_index in zip(
            filtered["boxes"], filtered["scores"], filtered["labels"], filtered["keep_indices"]
        )
    ]
    heads.sort(key=lambda head: (head["bbox"][0], head["bbox"][1]))
    for index, head in enumerate(heads):
        head["index"] = index
    boxes = [head["bbox"] for head in heads]
    association = associate_heads(bodies, boxes, image_shape)
    audit = empty_guidance_audit(True)
    audit.update(head_candidates=filtered["candidates"], heads=heads, associations=association,
                 head_filter_parameters=filtered["filter_parameters"])
    audit["unmatched_heads"] = [
        {**heads[index], "reason": "no_eligible_body_mask"}
        for index in association["unmatched_head_indices"]
    ]
    output = []
    for body_index, body in enumerate(bodies):
        indices = association["body_to_heads"][body_index]
        group = {"source_body_index": body_index, "head_indices": indices, "split_prompts": []}
        if len(indices) < 2:
            row = dict(body)
            if indices:
                head = heads[indices[0]]
                row.update(head_bbox=list(head["bbox"]), pose_bbox=list(head["bbox"]))
            status = "head_guided" if indices else "body_retained"
            row["instance_guidance"] = {
                "status": status, "source_body_index": body_index, "head_indices": indices,
                "reason": None if indices else "no_associated_head",
            }
            group.update(status=status)
            output.append(row)
        else:
            splits, unavailable = [], []
            for head_index in indices:
                prompt = build_split_prompt(head_index, boxes, filtered["candidates"], image_shape)
                masks, scores = segment_body(prompt)
                selection = select_split_candidate(masks, scores, head_index, boxes, image_shape)
                group["split_prompts"].append({**prompt, **selection})
                chosen = selection["selected_index"]
                if chosen is None:
                    unavailable.append(head_index)
                    continue
                mask = masks[chosen].copy()
                yy, xx = np.nonzero(mask)
                head = heads[head_index]
                row = dict(body)
                row.update(mask=mask, bbox=[float(xx.min()), float(yy.min()),
                                           float(xx.max() + 1), float(yy.max() + 1)],
                           head_bbox=list(head["bbox"]), pose_bbox=list(head["bbox"]))
                row["instance_guidance"] = {
                    "status": "split", "source_body_index": body_index,
                    "head_indices": [head_index], "head_score": head["score"],
                    "sam_predicted_iou": selection["candidates"][chosen]["sam_score"],
                    "reason": None,
                }
                splits.append(row)
            if unavailable:
                unresolved = {"source_body_index": body_index, "head_indices": indices,
                              "unavailable_head_indices": unavailable,
                              "reason": SPLIT_UNRESOLVED_REASON}
                audit["unresolved_groups"].append(unresolved)
                group.update(status="unresolved", reason=SPLIT_UNRESOLVED_REASON,
                             unavailable_head_indices=unavailable)
                row = dict(body)
                row["instance_guidance"] = {"status": "unresolved", **unresolved}
                output.append(row)
            else:
                output.extend(splits)
                group.update(status="split")
        audit["body_groups"].append(group)
    if audit["unmatched_heads"] or audit["unresolved_groups"]:
        audit["status"] = "unresolved"
    return output, audit
