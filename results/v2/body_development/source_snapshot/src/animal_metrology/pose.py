"""Automatic AP-10K animal landmarks with the official RTMPose ONNX model.

This module consumes pixels and a detector-produced animal box only.  It does
not load reference annotations or use image-specific landmark coordinates.

Model/config: https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose
Landmark order: https://github.com/open-mmlab/mmpose/blob/main/configs/_base_/datasets/ap10k.py
The inference equations follow the documented RTMPose preprocessing and SimCC
codec, implemented here without the MMCV/MMPose runtime dependencies.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import onnxruntime as ort

AP10K_KEYPOINT_NAMES = (
    "left_eye",
    "right_eye",
    "nose",
    "neck",
    "tail_root",
    "left_shoulder",
    "left_elbow",
    "left_front_paw",
    "right_shoulder",
    "right_elbow",
    "right_front_paw",
    "left_hip",
    "left_knee",
    "left_back_paw",
    "right_hip",
    "right_knee",
    "right_back_paw",
)
# AP-10K anatomical swap pairs; nose, neck and tail root stay in place.
AP10K_FLIP_INDICES = (1, 0, 2, 3, 4, 8, 9, 10, 5, 6, 7, 14, 15, 16, 11, 12, 13)
RTMPOSE_AP10K_URL = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
    "rtmpose-m_simcc-ap10k_pt-aic-coco_210e-256x256-7a041aa1_20230206.zip"
)
RTMPOSE_AP10K_ONNX_SHA256 = "1cfd1c86e0d9e5d5f95178bcd95ee9a4e8386a624cd3c57519f27ff58cac7f28"


def prepare_pose_input(
    image_rgb: np.ndarray,
    bbox_xyxy: Sequence[float],
    input_size: tuple[int, int],
    padding: float = 1.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return RGB-normalized NCHW input and the original-image crop transform.

    ``input_size`` is (width, height).  The detector box is expanded to the
    model's aspect ratio with the official 1.25 padding, then warped.  The
    returned ``scale`` denotes that expanded rectangle's original-pixel
    width and height; ``center`` is its center in the original image.
    """
    if not isinstance(image_rgb, np.ndarray) or image_rgb.dtype != np.uint8:
        raise ValueError("image_rgb must be a uint8 NumPy array")
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("image_rgb must have shape (height, width, 3)")
    if not image_rgb.size:
        raise ValueError("image_rgb cannot be empty")
    box = np.asarray(bbox_xyxy, dtype=np.float32)
    if box.shape != (4,) or not np.isfinite(box).all():
        raise ValueError("bbox_xyxy must contain four finite coordinates")
    wh = box[2:] - box[:2]
    if np.any(wh <= 0) or not np.isfinite(padding) or padding <= 0:
        raise ValueError("bbox extent and padding must be positive")
    image_height, image_width = image_rgb.shape[:2]
    if box[2] <= 0 or box[3] <= 0 or box[0] >= image_width or box[1] >= image_height:
        raise ValueError("bbox_xyxy must intersect the source image")
    width, height = map(int, input_size)
    if width <= 0 or height <= 0:
        raise ValueError("model input dimensions must be positive")

    center = (box[:2] + box[2:]) / 2.0
    scale = wh * np.float32(padding)
    aspect = width / height
    if scale[0] / scale[1] > aspect:
        scale[1] = scale[0] / aspect
    else:
        scale[0] = scale[1] * aspect
    # Zero-rotation equivalent of the usual three-point affine transform.
    gain = np.array([width, height], np.float32) / scale
    offset = np.array([width, height], np.float32) / 2.0 - gain * center
    matrix = np.array(
        [[gain[0], 0.0, offset[0]], [0.0, gain[1], offset[1]]],
        dtype=np.float32,
    )
    crop = cv2.warpAffine(
        image_rgb,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    ).astype(np.float32)
    # Public input is already RGB; do not reverse channels a second time.
    crop = (crop - np.array([123.675, 116.28, 103.53], np.float32)) / np.array(
        [58.395, 57.12, 57.375], np.float32
    )
    tensor = np.ascontiguousarray(crop.transpose(2, 0, 1)[None], dtype=np.float32)
    return tensor, center, scale


def decode_simcc(
    simcc_x: np.ndarray,
    simcc_y: np.ndarray,
    center: np.ndarray,
    scale: np.ndarray,
    input_size: tuple[int, int],
    split_ratio: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode one animal's SimCC responses into original-image coordinates.

    Scores are minimum x/y response peaks, as in the official decoder.  They
    are response strengths rather than calibrated probabilities or visibility
    guarantees.  An output with nonpositive response is represented by (-1,-1)
    with score zero.
    """
    x = np.asarray(simcc_x, dtype=np.float32)
    y = np.asarray(simcc_y, dtype=np.float32)
    if x.ndim == 3 and x.shape[0] == 1:
        x = x[0]
    if y.ndim == 3 and y.shape[0] == 1:
        y = y[0]
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != 17 or y.shape[0] != 17:
        raise ValueError("RTMPose AP-10K must output 17 x/y SimCC responses")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Pose model returned non-finite SimCC responses")
    if not np.isfinite(split_ratio) or split_ratio <= 0:
        raise ValueError("split_ratio must be positive")
    center = np.asarray(center, dtype=np.float32)
    scale = np.asarray(scale, dtype=np.float32)
    dimensions = np.asarray(input_size, dtype=np.float32)
    if center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError("crop center must contain two finite coordinates")
    if scale.shape != (2,) or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("crop scale must contain two positive finite extents")
    if (
        dimensions.shape != (2,)
        or not np.isfinite(dimensions).all()
        or np.any(dimensions <= 0)
        or np.any(dimensions != np.floor(dimensions))
    ):
        raise ValueError("model input dimensions must be positive integers")
    # Guard against silently decoding an incompatible model/export.
    expected = dimensions * split_ratio
    if (x.shape[1], y.shape[1]) != tuple(expected.astype(int)):
        raise ValueError(
            f"SimCC dimensions {(x.shape[1], y.shape[1])} do not match "
            f"input {input_size} and split ratio {split_ratio}"
        )
    model_xy = np.column_stack((np.argmax(x, axis=1), np.argmax(y, axis=1)))
    model_xy = model_xy.astype(np.float32) / np.float32(split_ratio)
    scores = np.minimum(x.max(axis=1), y.max(axis=1))
    keypoints = (model_xy / dimensions * scale + center - scale / 2.0).astype(np.float32)
    invalid = scores <= 0
    keypoints[invalid] = -1.0
    scores = np.maximum(scores, 0.0).astype(np.float32)
    return keypoints, scores


def flip_simcc_distributions(
    simcc_x: np.ndarray, simcc_y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Restore a flipped AP-10K forward pass before averaging distributions.

    Match MMPose's ``flip_vectors``: exchange anatomical left/right channels,
    reverse only x bins, and leave y bins in their existing spatial order.
    There is no heatmap-style one-bin shift and no coordinate averaging.
    https://github.com/open-mmlab/mmpose/blob/main/mmpose/models/utils/tta.py
    """
    x, y = np.asarray(simcc_x, np.float32), np.asarray(simcc_y, np.float32)
    if (
        x.ndim != 3 or y.ndim != 3
        or x.shape[:2] != (1, 17) or y.shape[:2] != (1, 17)
        or not x.shape[2] or not y.shape[2]
    ):
        raise ValueError("Flip TTA requires one batch of 17 AP-10K x/y SimCC distributions")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Pose model returned non-finite flipped SimCC responses")
    return (
        np.ascontiguousarray(x[:, AP10K_FLIP_INDICES, ::-1]),
        np.ascontiguousarray(y[:, AP10K_FLIP_INDICES, :]),
    )


class AnimalPosePredictor:
    """Predict anatomically labeled animal eyes from an automatic animal box.

    AP-10K index 0 is the animal's LEFT eye, index 1 its RIGHT eye.  This is
    model semantics, not a rule sorting points by screen x coordinate.
    """

    def __init__(
        self, model_path: str | Path, device: str = "cpu", *, flip_test: bool = False
    ) -> None:
        if not isinstance(flip_test, bool):
            raise ValueError("flip_test must be a boolean")
        self.flip_test = flip_test
        path = Path(model_path)
        if path.is_dir():
            path = path / "model.onnx"
        if not path.is_file():
            raise FileNotFoundError(f"RTMPose AP-10K weights not found: {path}")
        if device not in {"cpu", "cuda", "auto"}:
            raise ValueError("pose device must be cpu, cuda, or auto")
        available = ort.get_available_providers()
        if device == "cuda" and "CUDAExecutionProvider" not in available:
            raise RuntimeError("CUDA ONNX Runtime provider is not installed")
        use_cuda = device in {"cuda", "auto"} and "CUDAExecutionProvider" in available
        providers = (["CUDAExecutionProvider"] if use_cuda else []) + ["CPUExecutionProvider"]
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
        self.model_path = path
        inputs = self.session.get_inputs()
        if len(inputs) != 1 or len(inputs[0].shape) != 4:
            raise ValueError("Expected one NCHW image tensor as the pose input")
        channels, height, width = inputs[0].shape[1:]
        if channels != 3 or not isinstance(height, int) or not isinstance(width, int):
            raise ValueError("Pose model requires static RGB image dimensions")
        self.input_size = (width, height)
        self.input_name = inputs[0].name
        names = {output.name for output in self.session.get_outputs()}
        if not {"simcc_x", "simcc_y"}.issubset(names):
            raise ValueError("Pose model must provide simcc_x and simcc_y outputs")

    def predict(self, image_rgb: np.ndarray, bbox_xyxy: Sequence[float]) -> dict[str, Any]:
        tensor, center, scale = prepare_pose_input(image_rgb, bbox_xyxy, self.input_size)
        x, y = self.session.run(["simcc_x", "simcc_y"], {self.input_name: tensor})
        if self.flip_test:
            flipped_tensor = np.ascontiguousarray(tensor[..., ::-1])
            x_flip, y_flip = self.session.run(
                ["simcc_x", "simcc_y"], {self.input_name: flipped_tensor}
            )
            x_flip, y_flip = flip_simcc_distributions(x_flip, y_flip)
            if np.shape(x) != x_flip.shape or np.shape(y) != y_flip.shape:
                raise ValueError("Original and flipped SimCC shapes must agree")
            # RTMCCHead averages raw responses before its standard decoder.
            x = (np.asarray(x, np.float32) + x_flip) * np.float32(0.5)
            y = (np.asarray(y, np.float32) + y_flip) * np.float32(0.5)
        keypoints, scores = decode_simcc(x, y, center, scale, self.input_size)
        height, width = image_rgb.shape[:2]
        eyes = {}
        for side, index in (("left", 0), ("right", 1)):
            point = keypoints[index]
            in_image = bool(0 <= point[0] < width and 0 <= point[1] < height)
            eyes[side] = {
                "point": point.tolist(),
                "score": float(scores[index]),
                "in_image": in_image,
                "valid": bool(scores[index] > 0 and in_image),
            }
        return {
            "keypoints": keypoints,
            "scores": scores,
            "eyes": eyes,
            "keypoint_names": AP10K_KEYPOINT_NAMES,
            "input_size": self.input_size,
            "crop_center": center,
            "crop_scale": scale,
            "provider": self.session.get_providers()[0],
            "flip_test": self.flip_test,
        }
