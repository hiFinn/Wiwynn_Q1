"""Suppress other instances in a pose input using only a predicted body mask.

This transformation preserves original-image dimensions and coordinates. It is
for pose localization only: eye segmentation and metrology should continue to
use the untouched source RGB image. No references or image identities are read.
"""

from __future__ import annotations

from numbers import Integral

import cv2
import numpy as np

# The pose preprocessor subtracts [123.675, 116.28, 103.53]. Round to the closest
# representable uint8 RGB values; the returned image keeps the input's contract.
IMAGENET_MEAN_RGB = (124, 116, 104)


def isolate_pose_instance(
    image_rgb: np.ndarray,
    body_mask: np.ndarray,
    *,
    background: str = "black",
    dilation_radius: int = 5,
) -> np.ndarray:
    """Return a separate RGB image with pixels outside one instance replaced.

    ``body_mask`` must be a predicted HxW boolean mask in original coordinates.
    Radius 0 preserves only that mask. Radius 5 uses one 11x11 OpenCV elliptical
    dilation, retaining a small context margin around the predicted silhouette.
    Background is either zero RGB or rounded ImageNet mean RGB. Inputs are never
    modified, including when the mask covers the full image or is empty.
    """
    if not isinstance(image_rgb, np.ndarray) or image_rgb.dtype != np.uint8:
        raise ValueError("image_rgb must be a uint8 NumPy array")
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or not image_rgb.size:
        raise ValueError("image_rgb must be nonempty HxWx3 RGB")
    if not isinstance(body_mask, np.ndarray) or body_mask.dtype != np.bool_:
        raise ValueError("body_mask must be a boolean NumPy array")
    if body_mask.ndim != 2 or body_mask.shape != image_rgb.shape[:2]:
        raise ValueError("body_mask must match the image's original HxW dimensions")
    if not isinstance(background, str) or background not in {"black", "mean"}:
        raise ValueError("background must be black or mean")
    if isinstance(dilation_radius, bool) or not isinstance(dilation_radius, Integral):
        raise ValueError("dilation_radius must be a nonnegative integer")
    if dilation_radius < 0:
        raise ValueError("dilation_radius must be a nonnegative integer")

    keep = body_mask
    if dilation_radius:
        diameter = 2 * int(dilation_radius) + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
        keep = cv2.dilate(
            body_mask.astype(np.uint8),
            kernel,
            iterations=1,
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        ).astype(bool)
    isolated = np.empty(image_rgb.shape, dtype=np.uint8)
    isolated[:] = (0, 0, 0) if background == "black" else IMAGENET_MEAN_RGB
    isolated[keep] = image_rgb[keep]
    return isolated
