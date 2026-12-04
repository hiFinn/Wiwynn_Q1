"""Compare registered body models on the fixed v2 DEVELOPMENT images only.

The five fixed body-test images are deliberately unsupported by this entry point.
No SAM, pose model, eye labels, or oracle bounding boxes are used for inference.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from animal_metrology.evaluation import match_instances  # noqa: E402
from animal_metrology.geometry import mask_dice  # noqa: E402
from animal_metrology.pipeline import BODY_MODEL_REGISTRY, AutomaticPipeline  # noqa: E402
from animal_metrology.reference import rasterize_polygons, sha256_file  # noqa: E402

DEVELOPMENT_IDS = [39769, 49810, 63552, 77396, 187236, 402473, 411665, 413395, 551815, 570664]
CANDIDATES = {"v1": "maskrcnn_resnet50_fpn", "v2": "maskrcnn_resnet50_fpn_v2"}
MATCH_THRESHOLDS = (0.5, 0.1)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def body_metrics(predictions: list[dict], references: list[dict], threshold: float) -> dict:
    matching = match_instances(
        [row["mask"] for row in predictions],
        [row["mask"] for row in references],
        min_iou=threshold,
    )
    by_reference = {row["reference_index"]: row for row in matching["matches"]}
    rows = []
    for index, reference in enumerate(references):
        match = by_reference.get(index)
        prediction = predictions[match["prediction_index"]] if match is not None else None
        rows.append({
            "reference_annotation_id": reference["id"],
            "prediction_id": prediction["id"] if prediction else None,
            "iou": match["iou"] if match else 0.0,
            "dice": mask_dice(reference["mask"], prediction["mask"]) if prediction else 0.0,
        })
    tp = len(matching["matches"])
    iou_sum, dice_sum = sum(row["iou"] for row in rows), sum(row["dice"] for row in rows)
    return {
        "matching_iou_threshold": threshold,
        "reference_count": len(references),
        "prediction_count": len(predictions),
        "true_positives": tp,
        "false_positives": len(predictions) - tp,
        "misses": len(references) - tp,
        "precision": tp / len(predictions) if predictions else None,
        "recall": tp / len(references) if references else None,
        "all_reference_iou_sum": iou_sum,
        "all_reference_dice_sum": dice_sum,
        "all_reference_mean_iou": iou_sum / len(references) if references else None,
        "all_reference_mean_dice": dice_sum / len(references) if references else None,
        "matching": matching,
        "per_reference": rows,
    }


def aggregate(reports: list[dict], threshold: float) -> dict:
    rows = [report["metrics"][str(threshold)] for report in reports]
    references = sum(row["reference_count"] for row in rows)
    predictions = sum(row["prediction_count"] for row in rows)
    tp = sum(row["true_positives"] for row in rows)
    return {
        "matching_iou_threshold": threshold,
        "image_count": len(rows),
        "reference_count": references,
        "prediction_count": predictions,
        "true_positives": tp,
        "false_positives": predictions - tp,
        "misses": references - tp,
        "micro_precision": tp / predictions if predictions else None,
        "micro_recall": tp / references if references else None,
        "all_reference_mean_iou": sum(row["all_reference_iou_sum"] for row in rows) / references,
        "all_reference_mean_dice": sum(row["all_reference_dice_sum"] for row in rows) / references,
        "images_with_every_reference_matched": sum(row["misses"] == 0 for row in rows),
        "images_with_exact_reference_count": sum(row["prediction_count"] == row["reference_count"] for row in rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", choices=["all", "v1", "v2"], default="all")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/validation_v2")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models")
    parser.add_argument(
        "--config", type=Path,
        default=ROOT / "baselines/frozen_v1/configs/pipeline.json",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/v2_body_development")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    config_bytes = args.config.read_bytes()
    base_config = json.loads(config_bytes)
    manifest_path = args.data_dir / "manifest.json"
    selection_path = args.data_dir / "selection.json"
    annotations_path = args.data_dir / "coco_instances.json"
    manifest, selection, coco = map(read_json, (manifest_path, selection_path, annotations_path))
    if sha256_file(selection_path) != manifest["selection_sha256"]:
        raise ValueError("Selection hash differs from manifest.")
    if sha256_file(annotations_path) != manifest["body_annotations_sha256"]:
        raise ValueError("Body reference hash differs from manifest.")
    images = [row for row in manifest["images"] if row["split"] == "development_body"]
    if sorted(row["coco_image_id"] for row in images) != DEVELOPMENT_IDS or selection["development_image_ids"] != DEVELOPMENT_IDS:
        raise ValueError("Only the ten registered development images are permitted.")
    images.sort(key=lambda row: row["coco_image_id"])
    weight_manifest_path = ROOT / "configs/models.json"
    weight_manifest = read_json(weight_manifest_path)
    snapshots = {
        "scripts/experiments/evaluate_body_candidates.py": Path(__file__).read_bytes(),
        **{f"src/animal_metrology/{name}.py": (ROOT / "src/animal_metrology" / f"{name}.py").read_bytes() for name in ("pipeline", "geometry", "evaluation", "reference")},
    }
    candidates = list(CANDIDATES) if args.candidate == "all" else [args.candidate]
    for candidate in candidates:
        output = args.output / candidate
        if output.exists():
            raise ValueError(f"Refusing to overwrite an existing experiment: {output}")
        architecture = CANDIDATES[candidate]
        spec = BODY_MODEL_REGISTRY[architecture]
        weights = args.model_dir / spec["filename"]
        manifest_item = next(item for item in weight_manifest["models"] if item["path"] == spec["filename"])
        weights_hash = sha256_file(weights)
        if weights_hash != manifest_item["sha256"]:
            raise ValueError("Body model weights fail official manifest SHA256 check.")
        config = {
            **copy.deepcopy(base_config), "body_model": architecture,
            "head_guidance": False,
        }
        output.mkdir(parents=True)
        write_json(output / "effective_config.json", config)
        for path, content in snapshots.items():
            target = output / "source_snapshot" / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        provenance = {
            "candidate": candidate,
            "body_architecture": architecture,
            "body_description": spec["description"],
            "weights_file": spec["filename"],
            "weights_sha256": weights_hash,
            "weights_source": manifest_item,
            "model_manifest_sha256": sha256_file(weight_manifest_path),
            "input_config_sha256": hashlib.sha256(config_bytes).hexdigest(),
            "effective_config_sha256": sha256_file(output / "effective_config.json"),
            "manifest_sha256": sha256_file(manifest_path),
            "selection_sha256": sha256_file(selection_path),
            "body_annotations_sha256": sha256_file(annotations_path),
            "source_sha256": {path: hashlib.sha256(content).hexdigest() for path, content in snapshots.items()},
            "runtime": {"python": platform.python_version(), "torch": torch.__version__, "torchvision": torchvision.__version__, "device": "cpu", "dtype": "float32", "threads": args.threads},
            "split": "development_body",
            "image_ids": DEVELOPMENT_IDS,
            "fixed_body_test_used": False,
            "model_inputs": "image RGB pixels only",
            "reference_use": "Post-inference evaluation only; official cat body polygons, no eye references",
            "primary_matching_iou": 0.5,
            "supplementary_matching_iou": 0.1,
            "official_coco_ap": False,
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        write_json(output / "provenance.json", provenance)
        # Reuse the production detector's filtering and IDs without constructing
        # the pose/SAM stages or allowing references into its input interface.
        detector = AutomaticPipeline.__new__(AutomaticPipeline)
        detector.device, detector.config = "cpu", config
        detector.body = spec["builder"](
            weights=None, weights_backbone=None,
            box_detections_per_img=max(20, int(config["max_animals"])),
        )
        detector.body.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        detector.body.eval()
        reports = []
        for image in images:
            image_id = image["coco_image_id"]
            image_path = (args.data_dir / image["image_file"]).resolve()
            if not image_path.is_relative_to(args.data_dir.resolve()):
                raise ValueError("Image path escapes the validation directory.")
            if sha256_file(image_path) != image["image_sha256"]:
                raise ValueError(f"Image hash mismatch: {image_id}")
            with Image.open(image_path) as opened:
                if opened.size != (image["width"], image["height"]):
                    raise ValueError("Image dimensions changed.")
                pixels = np.array(opened.convert("RGB"))
            started = time.perf_counter()
            predictions = detector.detect(pixels)
            elapsed = time.perf_counter() - started
            case_dir = output / str(image_id)
            case_dir.mkdir()
            arrays = {row["id"]: row["mask"] for row in predictions}
            np.savez_compressed(case_dir / "masks.npz", **arrays)
            prediction_json = {
                "image_id": image_id,
                "image_sha256": image["image_sha256"],
                "image_rgb_sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
                "image": {"width": image["width"], "height": image["height"]},
                "inference_seconds": elapsed,
                "body_score_threshold": config["body_score_threshold"],
                "body_mask_threshold": config["body_mask_threshold"],
                "predictions": [{"id": row["id"], "category": row["category"], "bbox_xyxy": row["bbox"], "score": row["score"], "mask_key": row["id"]} for row in predictions],
            }
            write_json(case_dir / "predictions.json", prediction_json)
            references = [
                {"id": annotation["id"], "mask": rasterize_polygons(annotation["segmentation"], image["width"], image["height"])}
                for annotation in coco["annotations"] if annotation["image_id"] == image_id
            ]
            if sorted(row["id"] for row in references) != image["animal_annotation_ids"]:
                raise ValueError("Reference instance identities changed.")
            report = {
                "image_id": image_id,
                "prediction_masks_sha256": sha256_file(case_dir / "masks.npz"),
                "prediction_json_sha256": sha256_file(case_dir / "predictions.json"),
                "inference_seconds": elapsed,
                "metrics": {str(threshold): body_metrics(predictions, references, threshold) for threshold in MATCH_THRESHOLDS},
            }
            write_json(case_dir / "evaluation.json", report)
            reports.append(report)
            primary = report["metrics"]["0.5"]
            print(json.dumps({"candidate": candidate, "image_id": image_id, "predictions": len(predictions), "tp": primary["true_positives"], "fp": primary["false_positives"], "misses": primary["misses"], "mean_iou": primary["all_reference_mean_iou"]}), flush=True)
        summary = {
            "provenance": provenance,
            "aggregate": {str(threshold): aggregate(reports, threshold) for threshold in MATCH_THRESHOLDS},
            "per_image": reports,
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        write_json(output / "summary.json", summary)
        print(json.dumps({"candidate": candidate, "aggregate": summary["aggregate"]}), flush=True)
        del detector


if __name__ == "__main__":
    main()
