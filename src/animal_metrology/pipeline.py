"""Image-only automatic instance -> pose -> eye segmentation pipeline.

Reference polygons, image identifiers and reference centers are deliberately
absent from this module. Every prompt is derived from detector/pose inference.
"""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import nullcontext
from numbers import Integral
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torchvision.models.detection import maskrcnn_resnet50_fpn, maskrcnn_resnet50_fpn_v2

from .geometry import mask_centroid
from .head_guidance import SPLIT_UNRESOLVED_REASON, empty_guidance_audit, refine_instances
from .pose import AP10K_KEYPOINT_NAMES, AnimalPosePredictor
from .pose_isolation import isolate_pose_instance

ROOT = Path(os.getenv("PROJECT_ROOT", str(Path.cwd()))).resolve()

# Keep the architecture and its incompatible checkpoint together. Older
# configurations omit body_model and retain the original v1 detector.
DEFAULT_BODY_MODEL = "maskrcnn_resnet50_fpn"
BODY_MODEL_REGISTRY = {
    "maskrcnn_resnet50_fpn": {
        "builder": maskrcnn_resnet50_fpn,
        "filename": "maskrcnn_resnet50_fpn_coco.pth",
        "description": "Torchvision Mask R-CNN ResNet50-FPN / COCO_V1",
    },
    "maskrcnn_resnet50_fpn_v2": {
        "builder": maskrcnn_resnet50_fpn_v2,
        "filename": "maskrcnn_resnet50_fpn_v2_coco.pth",
        "description": "Torchvision Mask R-CNN ResNet50-FPN V2 / COCO_V1",
    },
}
BODY_SAM_REGISTRY = {
    "sam2.1_hiera_large.pt": "configs/sam2.1/sam2.1_hiera_l.yaml",
}


class AutomaticPipeline:
    def __init__(
        self,
        model_dir: str | Path = "models",
        device: str = "auto",
        config_path: str | Path | None = None,
    ) -> None:
        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be auto, cpu, or cuda")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        self.device = (
            "cuda"
            if (device == "cuda" or device == "auto" and torch.cuda.is_available())
            else "cpu"
        )
        self.config_path = Path(config_path or ROOT / "configs/pipeline.json").resolve()
        config_bytes = self.config_path.read_bytes()
        self.config = json.loads(config_bytes)
        self.config_sha256 = hashlib.sha256(config_bytes).hexdigest()
        pose_background = self.config.get("pose_background", "original")
        if not isinstance(pose_background, str) or pose_background not in {
            "original", "black", "mean"
        }:
            raise ValueError("pose_background must be original, black, or mean")
        pose_radius = self.config.get("pose_mask_dilation_radius", 5)
        if (
            isinstance(pose_radius, bool)
            or not isinstance(pose_radius, Integral)
            or not 0 <= pose_radius <= 32
        ):
            raise ValueError("pose_mask_dilation_radius must be an integer from 0 through 32")
        pose_flip_test = self.config.get("pose_flip_test", False)
        if not isinstance(pose_flip_test, bool):
            raise ValueError("pose_flip_test must be a boolean")
        head_guidance = self.config.get("head_guidance", False)
        if not isinstance(head_guidance, bool):
            raise ValueError("head_guidance must be a boolean")
        body_sam_checkpoint = self.config.get("body_sam_checkpoint", "sam2.1_hiera_large.pt")
        if not isinstance(body_sam_checkpoint, str) or body_sam_checkpoint not in BODY_SAM_REGISTRY:
            raise ValueError("body_sam_checkpoint must select a registered body SAM checkpoint")
        body_sam_config = self.config.get("body_sam_config", BODY_SAM_REGISTRY[body_sam_checkpoint])
        if body_sam_config != BODY_SAM_REGISTRY[body_sam_checkpoint]:
            raise ValueError("body_sam_config must match the registered body_sam_checkpoint")
        body_model = self.config.get("body_model", DEFAULT_BODY_MODEL)
        if not isinstance(body_model, str) or body_model not in BODY_MODEL_REGISTRY:
            raise ValueError(
                f"Unsupported body_model {body_model!r}; choose from {sorted(BODY_MODEL_REGISTRY)}"
            )
        body_spec = BODY_MODEL_REGISTRY[body_model]
        model_dir = Path(model_dir)
        self.model_dir = model_dir
        self.body_sam_predictor = None
        self.head_detector = None
        self.instance_guidance = empty_guidance_audit(head_guidance)
        paths = {
            "body": model_dir / body_spec["filename"],
            "pose": model_dir / "rtmpose_ap10k/model.onnx",
            "eye": model_dir / "sam2.1_hiera_tiny.pt",
        }
        for path in paths.values():
            if not path.is_file():
                raise FileNotFoundError(
                    f"Missing model weights: {path}. Run python scripts/download_models.py"
                )
        self.body = body_spec["builder"](
            weights=None,
            weights_backbone=None,
            box_detections_per_img=max(20, int(self.config["max_animals"])),
        )
        self.body.load_state_dict(torch.load(paths["body"], map_location="cpu", weights_only=True))
        self.body.to(self.device).eval()
        self.pose = AnimalPosePredictor(paths["pose"], device="cpu", flip_test=pose_flip_test)
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        sam = build_sam2(
            "configs/sam2.1/sam2.1_hiera_t.yaml",
            str(paths["eye"]),
            device=self.device,
            apply_postprocessing=False,
        )
        self.eye_predictor = SAM2ImagePredictor(
            sam,
            mask_threshold=self.config["sam_mask_threshold"],
            max_hole_area=0,
            max_sprinkle_area=0,
        )
        self.model_info = {
            "body": body_spec["description"],
            "body_model": body_model,
            "body_weights_file": body_spec["filename"],
            "pose": "RTMPose-m AP-10K / official ONNX, 256x256",
            "pose_background": pose_background,
            "pose_mask_dilation_radius": pose_radius,
            "pose_flip_test": pose_flip_test,
            "eyes": "SAM 2.1 Hiera Tiny / automatically generated point+box prompts",
            "device": self.device,
            "supported_species": ["cat"],
            "inference_inputs": "image pixels only; no reference labels or manual clicks",
            "anatomical_sides": "AP-10K model keypoints: index 0=left, index 1=right",
            "head_guidance": head_guidance,
        }
        if head_guidance:
            from .grounding import GroundingHeadDetector

            self.head_detector = GroundingHeadDetector(model_dir / "grounding_dino_tiny", self.device)
            self.model_info["instance_guidance"] = {
                "head_detector": self.head_detector.model_info,
                "supported_species": ["cat"],
                "association": "head center in body mask or head-box mask coverage >= 0.5",
                "association_ranking": "center, smaller body mask, coverage, body score, input order",
                "head_filter": {"containment_threshold": 0.9, "minimum_outer_area_ratio": 1.8,
                                "nms_iou_threshold": 0.5},
                "body_sam_checkpoint": body_sam_checkpoint,
                "body_sam_config": body_sam_config,
                "body_sam_loaded_lazily": True,
                "body_sam_mask_threshold": 0.0,
                "body_sam_prompts": "positive own head center; all other head centers negative; unambiguous outer box only",
                "body_sam_selection": "highest finite SAM score after head ownership and area > head-box area",
                "split_policy": "all heads must have valid masks; otherwise retain one unresolved body and abstain",
                "pose_bbox_source": "associated predicted head; original body box when no associated head",
            }

    def _get_body_sam(self):
        """Load the larger segmenter only when an image needs a multi-head split."""
        if self.body_sam_predictor is None:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor

            checkpoint = self.config.get("body_sam_checkpoint", "sam2.1_hiera_large.pt")
            path = self.model_dir / checkpoint
            if not path.is_file():
                raise FileNotFoundError(f"Missing body SAM weights: {path}. Run scripts/download_models.py")
            model = build_sam2(
                BODY_SAM_REGISTRY[checkpoint], str(path), device=self.device,
                apply_postprocessing=False,
            )
            self.body_sam_predictor = SAM2ImagePredictor(
                model, mask_threshold=0.0, max_hole_area=0, max_sprinkle_area=0,
            )
        return self.body_sam_predictor

    def _apply_head_guidance(self, image_rgb: np.ndarray, bodies: list[dict]) -> list[dict]:
        raw_heads = self.head_detector.predict(image_rgb)
        image_encoded = False

        def segment_body(prompt: dict):
            nonlocal image_encoded
            predictor = self._get_body_sam()
            autocast = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if self.device == "cuda" and torch.cuda.is_bf16_supported() else nullcontext()
            )
            with torch.inference_mode(), autocast:
                if not image_encoded:
                    predictor.set_image(image_rgb)
                    image_encoded = True
                logits, scores, _ = predictor.predict(
                    point_coords=np.asarray(prompt["point_coords"], np.float32),
                    point_labels=np.asarray(prompt["point_labels"], np.int32),
                    box=None if prompt["box"] is None else np.asarray(prompt["box"], np.float32),
                    multimask_output=True,
                    return_logits=True,
                )
            return logits > predictor.mask_threshold, scores

        result, self.instance_guidance = refine_instances(
            bodies, raw_heads, image_rgb.shape[:2], segment_body,
        )
        return result

    def detect(self, image_rgb: np.ndarray) -> list[dict[str, Any]]:
        self.instance_guidance = empty_guidance_audit(self.config.get("head_guidance", False))
        tensor = (
            torch.from_numpy(np.array(image_rgb, copy=True, order="C"))
            .permute(2, 0, 1)
            .float()
            .div(255)
            .to(self.device)
        )
        with torch.inference_mode():
            output = self.body([tensor])[0]
        result = []
        for index in range(len(output["scores"])):
            score = float(output["scores"][index])
            # This project selects cats, as allowed by the assignment.
            if (
                not np.isfinite(score)
                or int(output["labels"][index]) != 17
                or score < self.config["body_score_threshold"]
            ):
                continue
            result.append(
                {
                    "category": "cat",
                    "score": score,
                    "bbox": output["boxes"][index].detach().cpu().numpy().tolist(),
                    "mask": output["masks"][index, 0].detach().cpu().numpy()
                    >= self.config["body_mask_threshold"],
                }
            )
            if len(result) >= self.config["max_animals"]:
                break
        if self.config.get("head_guidance", False):
            result = self._apply_head_guidance(image_rgb, result)
        # Stable display IDs do not define eye laterality or evaluation matching.
        result.sort(key=lambda a: (a["bbox"][0], a["bbox"][1]))
        for index, animal in enumerate(result, start=1):
            animal["id"] = f"animal_{index}"
        return result

    def _eye_mask(
        self, image_rgb: np.ndarray, point: np.ndarray, eye_distance: float
    ) -> tuple[np.ndarray | None, dict]:
        height, width = image_rgb.shape[:2]
        radius = max(12.0, eye_distance * self.config["eye_crop_radius_in_eye_distances"])
        x0, y0 = max(0, int(np.floor(point[0] - radius))), max(0, int(np.floor(point[1] - radius)))
        x1, y1 = (
            min(width, int(np.ceil(point[0] + radius))),
            min(height, int(np.ceil(point[1] + radius))),
        )
        if x1 - x0 < 4 or y1 - y0 < 4:
            return None, {"status": "unmeasurable", "reason": "eye_crop_outside_image"}
        crop = np.ascontiguousarray(image_rgb[y0:y1, x0:x1])
        local = point - [x0, y0]
        half_w = max(3.0, eye_distance * self.config["eye_box_half_width_in_eye_distances"])
        half_h = max(3.0, eye_distance * self.config["eye_box_half_height_in_eye_distances"])
        box = np.array(
            [
                max(0, local[0] - half_w),
                max(0, local[1] - half_h),
                min(crop.shape[1] - 1, local[0] + half_w),
                min(crop.shape[0] - 1, local[1] + half_h),
            ],
            dtype=np.float32,
        )
        autocast = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if self.device == "cuda" and torch.cuda.is_bf16_supported()
            else nullcontext()
        )
        with torch.inference_mode(), autocast:
            self.eye_predictor.set_image(crop)
            masks, scores, _ = self.eye_predictor.predict(
                point_coords=np.asarray([local], np.float32),
                point_labels=np.array([1], np.int32),
                box=box,
                multimask_output=True,
            )
        candidates = []
        for mask, score in zip(masks, scores):
            if not np.isfinite(score):
                continue
            # Keep the connected component nearest the automatically predicted eye.
            count, components, stats, centers = cv2.connectedComponentsWithStats(
                mask.astype(np.uint8), 8
            )
            if count <= 1:
                continue
            at_x = min(max(int(round(float(local[0]))), 0), crop.shape[1] - 1)
            at_y = min(max(int(round(float(local[1]))), 0), crop.shape[0] - 1)
            component_id = int(components[at_y, at_x])
            if component_id == 0:
                component_id = 1 + int(np.argmin(np.linalg.norm(centers[1:] - local, axis=1)))
            component = components == component_id
            area = int(component.sum())
            center = np.asarray(mask_centroid(component))
            displacement = float(np.linalg.norm(center - local))
            if (
                area < self.config["minimum_eye_area_px"]
                or area > self.config["maximum_eye_area_fraction"] * eye_distance**2
            ):
                continue
            if (
                displacement > 0.3 * eye_distance
                or float(score) < self.config["minimum_sam_predicted_iou"]
            ):
                continue
            candidates.append((float(score), component, area, displacement))
        common = {
            "automatic_prompt_point_px": point.tolist(),
            "automatic_crop_xyxy": [x0, y0, x1, y1],
            "automatic_box_in_crop": box.tolist(),
        }
        if not candidates:
            return None, {**common, "status": "unmeasurable", "reason": "no_valid_eye_mask"}
        score, component, area, displacement = max(candidates, key=lambda c: c[0])
        full = np.zeros((height, width), dtype=bool)
        full[y0:y1, x0:x1] = component
        return full, {
            **common,
            "status": "ok",
            "reason": None,
            "sam_predicted_iou": score,
            "area_px": area,
            "prompt_to_centroid_px": displacement,
        }

    def predict(self, image_rgb: np.ndarray) -> list[dict[str, Any]]:
        if (not isinstance(image_rgb, np.ndarray) or image_rgb.dtype != np.uint8
                or image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or not image_rgb.size):
            raise ValueError("image_rgb must be HxWx3 uint8 RGB")
        self.instance_guidance = empty_guidance_audit(self.config.get("head_guidance", False))
        animals = self.detect(image_rgb)
        for animal in animals:
            if animal.get("instance_guidance", {}).get("status") == "unresolved":
                animal["eyes"] = {"left": None, "right": None}
                animal["eye_details"] = {
                    side: {"status": "unmeasurable", "reason": SPLIT_UNRESOLVED_REASON}
                    for side in ("left", "right")
                }
                animal["pose"] = {
                    "keypoints": [], "scores": [], "keypoint_names": list(AP10K_KEYPOINT_NAMES),
                    "status": "not_run", "reason": SPLIT_UNRESOLVED_REASON,
                    "input_bbox_xyxy": None, "input_bbox_source": None,
                }
                continue
            pose_rgb = image_rgb
            pose_background = self.config.get("pose_background", "original")
            if pose_background != "original":
                pose_rgb = isolate_pose_instance(
                    image_rgb,
                    animal["mask"],
                    background=pose_background,
                    dilation_radius=self.config.get("pose_mask_dilation_radius", 5),
                )
            pose_bbox = animal.get("pose_bbox", animal["bbox"])
            pose = self.pose.predict(pose_rgb, pose_bbox)
            animal["pose"] = {
                "keypoints": pose["keypoints"].tolist(),
                "scores": pose["scores"].tolist(),
                "keypoint_names": list(pose["keypoint_names"]),
                "input_bbox_xyxy": list(pose_bbox),
                "input_bbox_source": "predicted_head" if "pose_bbox" in animal else "predicted_body",
            }
            animal["eyes"] = {"left": None, "right": None}
            animal["eye_details"] = {}
            left, right = (pose["eyes"][side] for side in ("left", "right"))
            separation = float(np.linalg.norm(np.asarray(left["point"]) - right["point"]))
            pair_resolved = all(
                eye["valid"] and eye["score"] >= self.config["pose_score_threshold"]
                for eye in (left, right)
            )
            for side in ("left", "right"):
                landmark = pose["eyes"][side]
                if not pair_resolved:
                    details = {"status": "unmeasurable", "reason": "eye_pair_not_resolved"}
                elif separation < self.config["minimum_eye_distance_px"]:
                    details = {"status": "unmeasurable", "reason": "eyes_too_close_or_not_resolved"}
                else:
                    animal["eyes"][side], details = self._eye_mask(
                        image_rgb, np.asarray(landmark["point"]), separation
                    )
                details["pose_response_score"] = landmark["score"]
                details["pose_point_px"] = landmark["point"]
                animal["eye_details"][side] = details
            if all(animal["eyes"][s] is not None for s in ("left", "right")):
                overlap = np.logical_and(animal["eyes"]["left"], animal["eyes"]["right"]).sum()
                smaller = min(animal["eyes"][s].sum() for s in ("left", "right"))
                if overlap / max(1, smaller) > 0.25:
                    for side in ("left", "right"):
                        animal["eyes"][side] = None
                        animal["eye_details"][side].update(
                            status="unmeasurable", reason="eye_masks_overlap"
                        )
        return animals
