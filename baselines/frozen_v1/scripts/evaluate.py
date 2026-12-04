"""Evaluate a saved run without loading models or generating predictions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from animal_metrology.evaluation import evaluate_instances  # noqa: E402
from animal_metrology.reference import (  # noqa: E402
    is_held_out,
    load_manifest_entry,
    load_prediction_instances,
    load_reference_instances,
    sha256_file,
    verify_frozen_pipeline,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-dir", type=Path, required=True)
    parser.add_argument("--image-id", type=int, required=True)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/manifest.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--allow-heldout",
        action="store_true",
        help="Explicitly allow a frozen-pipeline held-out evaluation",
    )
    args = parser.parse_args(argv)
    try:
        # Only metadata is read until the held-out gate has passed.
        entry = load_manifest_entry(args.manifest, args.image_id)
        held_out = is_held_out(args.manifest, args.image_id)
        if held_out and not args.allow_heldout:
            raise ValueError("Held-out data requires --allow-heldout and a frozen pipeline.")
        result_path = args.prediction_dir / "result.json"
        result = json.loads(result_path.read_text(encoding="utf-8-sig"))
        if not isinstance(result, dict):
            raise ValueError("result.json must contain a JSON object.")
        freeze_validation = None
        if held_out:
            freeze_validation = verify_frozen_pipeline(
                result, ROOT / "configs/frozen_pipeline.json", ROOT
            )
        predictions, result = load_prediction_instances(
            args.prediction_dir, args.manifest, args.image_id, result
        )
        references = load_reference_instances(args.manifest, args.image_id)
        report = evaluate_instances(predictions, references, min_match_iou=0.1)
        report["evaluation_metadata"] = {
            "image_id": args.image_id,
            "split": entry["split"],
            "manifest_sha256": sha256_file(args.manifest),
            "reviewed_eye_annotation_sha256": entry["eye_annotation_sha256"],
            "prediction_result_sha256": sha256_file(result_path),
            "prediction_masks_sha256": sha256_file(args.prediction_dir / "masks.npz"),
            "pipeline_config_sha256": result.get("pipeline_config_sha256"),
            "image_rgb_sha256": result["image_rgb_sha256"],
            "held_out_guard": freeze_validation,
            "reference_provenance": "Human-reviewed AI-assisted eye annotations; official COCO body polygons.",
            "rasterization": "Pillow polygon fill; nearest integer pixel-center vertices; boundaries included.",
            "model_inference_performed_by_evaluator": False,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(
            json.dumps(
                {
                    "output": str(args.output),
                    "image_id": args.image_id,
                    "eye_coverage": report["eyes"]["coverage"],
                    "distance_coverage": report["distances"]["all"]["coverage"],
                    "distance_mae_px": report["distances"]["all"]["mae_px"],
                },
                ensure_ascii=False,
                allow_nan=False,
            )
        )
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"Evaluation refused: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
