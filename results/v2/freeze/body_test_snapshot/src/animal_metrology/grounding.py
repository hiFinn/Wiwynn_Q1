"""Offline, image-only Grounding DINO head proposals and auditable selection.

Model loading is optional and lazy. This module never downloads weights, reads
reference annotations, changes import paths, or guesses an expected head count.
"""

from __future__ import annotations

from numbers import Real
from pathlib import Path
from typing import Any, Sequence

import numpy as np

GROUNDING_REPO = "IDEA-Research/grounding-dino-tiny"
HEAD_PROMPT = "cat head."


def _fraction(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number between 0 and 1")
    if not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be a finite number between 0 and 1")
    return float(value)


def _candidates(
    boxes: Sequence[Sequence[float]], scores: Sequence[float], labels: Sequence[str] | None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    boxes_array = np.asarray(boxes, dtype=np.float64)
    if boxes_array.shape == (0,):
        boxes_array = boxes_array.reshape(0, 4)
    scores_array = np.asarray(scores, dtype=np.float64)
    if boxes_array.ndim != 2 or boxes_array.shape[1] != 4:
        raise ValueError("boxes must have shape Nx4 in original-image xyxy coordinates")
    count = len(boxes_array)
    if scores_array.shape != (count,):
        raise ValueError("scores must have shape N matching boxes")
    if not np.isfinite(boxes_array).all() or not np.isfinite(scores_array).all():
        raise ValueError("boxes and scores must be finite")
    if np.any((scores_array < 0) | (scores_array > 1)):
        raise ValueError("scores must be between 0 and 1")
    if labels is None:
        labels_list = ["cat head"] * count
    else:
        if isinstance(labels, (str, bytes)):
            raise ValueError("labels must be a sequence of N strings")
        labels_list = list(labels)
        if len(labels_list) != count or any(not isinstance(label, str) for label in labels_list):
            raise ValueError("labels must be a sequence of N strings")
    return boxes_array, scores_array, labels_list


def _intersection(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    extent = np.maximum(0.0, np.minimum(box[2:], boxes[:, 2:])
                        - np.maximum(box[:2], boxes[:, :2]))
    return extent[:, 0] * extent[:, 1]


def filter_head_boxes(
    boxes: Sequence[Sequence[float]],
    scores: Sequence[float],
    labels: Sequence[str] | None = None,
    *,
    containment_threshold: float = 0.9,
    minimum_outer_area_ratio: float = 1.8,
    nms_iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Select head proposals while retaining every input proposal for audit.

    First reject degenerate boxes. Remove an outer box if it covers at least
    ``containment_threshold`` of a smaller box and its area is at least
    ``minimum_outer_area_ratio`` times that smaller area. Then apply greedy NMS
    with IoU strictly greater than the threshold. Equal scores retain input
    order. No maximum count or reference labels enter selection.

    The returned boxes/scores/labels are selected in descending score order.
    ``keep_indices`` maps them to input order; ``candidates`` records all input
    boxes and each rejection reason, including the responsible candidate index.
    Coordinates use continuous xyxy edges, so area is (x2-x1)*(y2-y1).
    """
    containment_threshold = _fraction(containment_threshold, "containment_threshold")
    nms_iou_threshold = _fraction(nms_iou_threshold, "nms_iou_threshold")
    if (
        isinstance(minimum_outer_area_ratio, bool)
        or not isinstance(minimum_outer_area_ratio, Real)
        or not np.isfinite(minimum_outer_area_ratio)
        or minimum_outer_area_ratio <= 1
    ):
        raise ValueError("minimum_outer_area_ratio must be finite and greater than 1")
    boxes_array, scores_array, labels_list = _candidates(boxes, scores, labels)
    extents = boxes_array[:, 2:] - boxes_array[:, :2]
    valid = np.all(extents > 0, axis=1)
    areas = np.prod(np.maximum(extents, 0), axis=1)
    audit = [
        {"index": index, "bbox": box.tolist(), "score": float(scores_array[index]),
         "label": labels_list[index], "status": "kept" if valid[index] else "rejected",
         "reason": None if valid[index] else "degenerate_box", "suppressed_by": None,
         "contained_candidate_indices": []}
        for index, box in enumerate(boxes_array)
    ]
    for outer in np.flatnonzero(valid):
        smaller = np.flatnonzero(valid & (areas[outer] >= minimum_outer_area_ratio * areas))
        covered = _intersection(boxes_array[outer], boxes_array[smaller]) / areas[smaller]
        contained = smaller[covered >= containment_threshold].tolist()
        if contained:
            audit[outer].update(status="rejected", reason="contains_smaller_head",
                                contained_candidate_indices=contained)

    eligible = [index for index, candidate in enumerate(audit) if candidate["status"] == "kept"]
    ordered = sorted(eligible, key=lambda index: (-scores_array[index], index))
    kept = []
    for index in ordered:
        if kept:
            intersection = _intersection(boxes_array[index], boxes_array[kept])
            iou = intersection / (areas[index] + areas[kept] - intersection)
            overlapping = np.flatnonzero(iou > nms_iou_threshold)
            if overlapping.size:
                audit[index].update(status="rejected", reason="nms_overlap",
                                    suppressed_by=kept[int(overlapping[0])])
                continue
        kept.append(index)
    return {
        "boxes": boxes_array[kept].tolist(),
        "scores": scores_array[kept].tolist(),
        "labels": [labels_list[index] for index in kept],
        "keep_indices": kept,
        "candidates": audit,
        "filter_parameters": {
            "containment_threshold": containment_threshold,
            "minimum_outer_area_ratio": float(minimum_outer_area_ratio),
            "nms_iou_threshold": nms_iou_threshold,
        },
    }


class GroundingHeadDetector:
    """Predict head boxes using fixed text and locally provisioned safe weights.

    ``predict`` returns every threshold-passing proposal, including degenerate
    boxes created by clipping. Call ``filter_head_boxes`` separately to obtain
    selected heads and an audit record. No proposals are silently count-limited.
    """

    def __init__(
        self, model_dir: str | Path, device: str = "cpu", *,
        threshold: float = 0.25, text_threshold: float = 0.25,
    ) -> None:
        self.threshold = _fraction(threshold, "threshold")
        self.text_threshold = _fraction(text_threshold, "text_threshold")
        if not isinstance(device, str) or device not in {"cpu", "cuda", "auto"}:
            raise ValueError("device must be cpu, cuda, or auto")
        model_dir = Path(model_dir).resolve()
        for filename in ("config.json", "model.safetensors"):
            if not (model_dir / filename).is_file():
                raise FileNotFoundError(f"Missing local Grounding DINO file: {model_dir / filename}")
        try:
            import torch
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        except ImportError as error:
            raise ImportError(
                "Grounding DINO requires torch and transformers. Install the project's "
                "Grounding DINO dependencies before selecting this detector."
            ) from error
        self.torch = torch
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        self.device = "cuda" if device == "auto" and torch.cuda.is_available() else device
        if self.device == "auto":
            self.device = "cpu"
        self.processor = AutoProcessor.from_pretrained(
            str(model_dir), local_files_only=True, trust_remote_code=False,
        )
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            str(model_dir), local_files_only=True, use_safetensors=True, trust_remote_code=False,
        ).to(self.device).eval()
        self.model_info = {
            "name": "Grounding DINO Tiny / fixed cat-head text prompt",
            "repo_id": GROUNDING_REPO,
            "source": f"https://huggingface.co/{GROUNDING_REPO}",
            "weights_file": str(model_dir / "model.safetensors"),
            "prompt": HEAD_PROMPT,
            "threshold": self.threshold,
            "text_threshold": self.text_threshold,
            "device": self.device,
            "local_files_only": True,
            "safetensors_only": True,
            "coordinates": "original-image continuous xyxy, clipped to [0,width] x [0,height]",
            "selection": "all threshold-passing proposals; geometric filtering is separate",
        }

    def predict(self, image_rgb: np.ndarray) -> dict[str, list]:
        if not isinstance(image_rgb, np.ndarray) or image_rgb.dtype != np.uint8:
            raise ValueError("image_rgb must be a uint8 NumPy array")
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or not image_rgb.size:
            raise ValueError("image_rgb must be nonempty HxWx3 RGB")
        from PIL import Image

        image = Image.fromarray(image_rgb)
        inputs = self.processor(images=image, text=HEAD_PROMPT, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            output = self.model(**inputs)
        result = self.processor.post_process_grounded_object_detection(
            output, inputs.input_ids, threshold=self.threshold, text_threshold=self.text_threshold,
            target_sizes=[image.size[::-1]],
        )[0]
        labels = result.get("text_labels")
        if labels is None:
            labels = result.get("labels")
        if labels is None:
            raise ValueError("Grounding DINO postprocessor did not return text labels")
        boxes, scores, labels = _candidates(
            result["boxes"].detach().cpu().numpy(), result["scores"].detach().cpu().numpy(), labels,
        )
        height, width = image_rgb.shape[:2]
        boxes = np.clip(boxes, [0, 0, 0, 0], [width, height, width, height])
        return {"boxes": boxes.tolist(), "scores": scores.tolist(), "labels": labels}
