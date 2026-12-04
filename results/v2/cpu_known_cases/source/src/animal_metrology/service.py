"""Serializable measurement results, overlays and CSV exports."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import threading
import time
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .completion import assess_completion
from .geometry import mask_centroid, measure_animals

CSV_FIELDS = [
    "measurement_type",
    "animal_a_id",
    "eye_a",
    "animal_b_id",
    "eye_b",
    "x1_px",
    "y1_px",
    "x2_px",
    "y2_px",
    "distance_px",
    "unit",
    "status",
    "reason",
]


def measurement_rows(measurements: dict) -> list[dict]:
    """Flat numeric rows; unavailable values remain blank in the CSV."""
    rows = []
    animals = {a["animal_id"]: a for a in measurements["animals"]}
    for animal in measurements["animals"]:
        first, second = animal["left_eye_center"], animal["right_eye_center"]
        rows.append(
            {
                "measurement_type": "inter_eye",
                "animal_a_id": animal["animal_id"],
                "eye_a": "left",
                "animal_b_id": animal["animal_id"],
                "eye_b": "right",
                "x1_px": first[0] if first else None,
                "y1_px": first[1] if first else None,
                "x2_px": second[0] if second else None,
                "y2_px": second[1] if second else None,
                "distance_px": animal["inter_eye_distance_px"],
                "unit": "px",
                "status": animal["status"],
                "reason": animal["reason"],
            }
        )
    for pair in measurements["right_eye_pairs"]:
        first, second = (
            animals[pair[key]]["right_eye_center"] for key in ("animal_a_id", "animal_b_id")
        )
        rows.append(
            {
                "measurement_type": "cross_animal_right_eye",
                "animal_a_id": pair["animal_a_id"],
                "eye_a": "right",
                "animal_b_id": pair["animal_b_id"],
                "eye_b": "right",
                "x1_px": first[0] if first else None,
                "y1_px": first[1] if first else None,
                "x2_px": second[0] if second else None,
                "y2_px": second[1] if second else None,
                "distance_px": pair["right_eye_distance_px"],
                "unit": "px",
                "status": pair["status"],
                "reason": pair["reason"],
            }
        )
    return rows


def write_measurements_csv(path: Path, measurements: dict) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(measurement_rows(measurements))


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def render_overlay(image: Image.Image, animals: list[dict], measurements: dict) -> Image.Image:
    """Show predicted contours and distances on untouched-size source pixels."""
    original = np.array(image.convert("RGB"), copy=True)
    canvas = original.copy()
    palette = [(43, 183, 210), (242, 174, 57), (160, 120, 239), (83, 188, 117)]
    for index, animal in enumerate(animals):
        color = palette[index % len(palette)]
        body = animal["mask"]
        canvas[body] = (canvas[body] * 0.84 + np.array(color) * 0.16).astype(np.uint8)
        contours, _ = cv2.findContours(
            body.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(canvas, contours, -1, color, 1)
        for side, eye in animal["eyes"].items():
            if eye is not None:
                eye_color = (87, 245, 144) if side == "left" else (255, 105, 99)
                canvas[eye] = (original[eye] * 0.35 + np.array(eye_color) * 0.65).astype(np.uint8)
                contours, _ = cv2.findContours(
                    eye.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                cv2.drawContours(canvas, contours, -1, eye_color, 1)
    overlay = Image.fromarray(canvas)
    draw = ImageDraw.Draw(overlay)
    font = _font(max(11, min(image.size) // 28))

    def text_at(point, message, color="white"):
        x, y = point
        bounds = draw.textbbox((0, 0), message, font=font)
        w, h = bounds[2] - bounds[0] + 8, bounds[3] - bounds[1] + 8
        x, y = max(0, min(x, overlay.width - w)), max(0, min(y, overlay.height - h))
        draw.rectangle((x, y, x + w, y + h), fill=(15, 23, 42))
        draw.text((x + 4, y + 2 - bounds[1]), message, fill=color, font=font)

    for animal in animals:
        text_at((animal["bbox"][0], animal["bbox"][1]), animal["id"])
        for side in ("left", "right"):
            center = mask_centroid(animal["eyes"][side])
            if center:
                x, y = center
                draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill="white")
                text_at((x - 5, y - 23), "L" if side == "left" else "R")
    for row in measurement_rows(measurements):
        if row["distance_px"] is None:
            continue
        p, q = (row["x1_px"], row["y1_px"]), (row["x2_px"], row["y2_px"])
        cross = row["measurement_type"] == "cross_animal_right_eye"
        color = (255, 224, 102) if cross else (255, 255, 255)
        draw.line((p, q), fill=color, width=2 if cross else 1)
        text_at(
            ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + (28 if cross else 12)),
            f"{row['distance_px']:.2f} px",
            color,
        )
    return overlay


class AnalysisService:
    def __init__(
        self,
        model_dir: str | Path = "models",
        device: str = "auto",
        config_path: str | Path | None = None,
    ):
        from .pipeline import AutomaticPipeline

        self.pipeline = AutomaticPipeline(
            model_dir=model_dir, device=device, config_path=config_path
        )

    def analyze(self, image: Image.Image, output_dir: Path) -> dict:
        if image.width * image.height > 20_000_000:
            raise ValueError("Image exceeds 20 megapixels")
        image = image.convert("RGB")
        rgb = np.array(image, dtype=np.uint8, copy=True)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        mask_dir = output_dir / "masks"
        mask_dir.mkdir(exist_ok=True)
        started = time.perf_counter()
        animals = self.pipeline.predict(rgb)
        inference_seconds = time.perf_counter() - started
        instance_guidance = deepcopy(getattr(self.pipeline, "instance_guidance", None))
        measurements = measure_animals(animals)
        serial_animals, npz_masks = [], {}
        for animal in animals:
            animal_id = animal["id"]
            body_name = f"{animal_id}_body"
            npz_masks[body_name] = animal["mask"]
            Image.fromarray(animal["mask"].astype(np.uint8) * 255).save(
                mask_dir / f"{body_name}.png"
            )
            eyes = {}
            for side in ("left", "right"):
                eye = animal["eyes"][side]
                center = mask_centroid(eye)
                details = dict(animal["eye_details"][side])
                details["centroid_px"] = list(center) if center else None
                details["mask_path"] = None
                if eye is not None:
                    name = f"{animal_id}_{side}"
                    npz_masks[name] = eye
                    Image.fromarray(eye.astype(np.uint8) * 255).save(mask_dir / f"{name}.png")
                    details["mask_path"] = f"masks/{name}.png"
                eyes[side] = details
            serial_animal = {
                "id": animal_id,
                "category": animal["category"],
                "bbox": animal["bbox"],
                "score": animal["score"],
                "body_mask_path": f"masks/{body_name}.png",
                "eyes": eyes,
                "pose": animal["pose"],
            }
            # Keep body geometry separate from the head/pose localization boxes.
            # These fields are optional so historical pipelines remain valid.
            for key in ("head_bbox", "pose_bbox", "instance_guidance"):
                if key in animal:
                    serial_animal[key] = deepcopy(animal[key])
            serial_animals.append(serial_animal)
        np.savez_compressed(output_dir / "masks.npz", **npz_masks)
        render_overlay(image, animals, measurements).save(output_dir / "overlay.png")
        write_measurements_csv(output_dir / "measurements.csv", measurements)
        result = {
            "schema_version": "1.1",
            "image": {"width": image.width, "height": image.height},
            "image_rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
            "pipeline_config_sha256": self.pipeline.config_sha256,
            "model_info": self.pipeline.model_info,
            "inference_seconds": inference_seconds,
            "animal_count": len(animals),
            "animals": serial_animals,
            "measurements": measurements,
            **assess_completion(measurements, instance_guidance=instance_guidance),
            "limitations": [
                "Distances are 2D pixel distances between predicted eye-mask centroids, not physical or pupil distances.",
                "Only cats with two visible, resolvable eyes are within the demonstrated scope.",
                "Pose response scores and SAM predicted IoU are model scores, not calibrated measurement uncertainty.",
            ],
            "artifacts": {
                "overlay": "overlay.png",
                "measurements_csv": "measurements.csv",
                "result_json": "result.json",
                "masks_npz": "masks.npz",
            },
        }
        if instance_guidance is not None:
            result["instance_guidance"] = instance_guidance
        (output_dir / "result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )
        return result


_service: AnalysisService | None = None
_service_lock = threading.Lock()


def analyze_image(image: Image.Image, output_dir: Path) -> dict:
    """API adapter. Initialization and SAM's mutable image cache are serialized."""
    global _service
    with _service_lock:
        if _service is None:
            root = Path(os.getenv("PROJECT_ROOT", str(Path.cwd()))).resolve()
            model_dir = Path(os.getenv("MODEL_DIR", "models"))
            if not model_dir.is_absolute():
                model_dir = root / model_dir
            _service = AnalysisService(
                model_dir=model_dir,
                device=os.getenv("DEVICE", "auto"),
                config_path=root / "configs/pipeline.json",
            )
        return _service.analyze(image, output_dir)
