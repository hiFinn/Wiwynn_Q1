"""Evaluate a saved run without loading models or generating predictions."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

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
    verify_historical_run,
)


def _select_source_root(args, held_out: bool) -> Path | None:
    """Use the archive automatically for original runs, including copied runs."""
    if args.source_root is not None:
        return args.source_root.resolve()
    baseline_root = ROOT / "baselines/frozen_v1"
    if not (baseline_root / "baseline.json").is_file():
        return None
    baseline = json.loads((baseline_root / "baseline.json").read_text(encoding="utf-8"))
    record = baseline.get("saved_runs", {}).get(str(args.image_id))
    if held_out:
        return baseline_root
    if record:
        if args.prediction_dir.resolve() == (ROOT / record["prediction_path"]).resolve():
            return baseline_root
        if (
            sha256_file(args.prediction_dir / "result.json") == record["result_sha256"]
            and sha256_file(args.prediction_dir / "masks.npz") == record["masks_sha256"]
        ):
            return baseline_root
    return None


@contextmanager
def _historical_modules(source_root: Path):
    """Load only verified geometry/evaluation/reference, never inference modules.

    A temporary package namespace avoids mixing current and archived modules.
    Its __init__.py is preserved in the snapshot but is not executed here.
    Call this only after verify_historical_run has validated all source bytes.
    """
    namespace = "_animal_metrology_historical_evaluation"
    previous = {
        name: module
        for name, module in sys.modules.items()
        if name == namespace or name.startswith(namespace + ".")
    }
    for name in previous:
        del sys.modules[name]
    package = ModuleType(namespace)
    package.__path__ = [str(source_root / "src/animal_metrology")]
    sys.modules[namespace] = package
    loaded = {}
    try:
        for name in ("geometry", "evaluation", "reference"):
            qualified = f"{namespace}.{name}"
            spec = importlib.util.spec_from_file_location(
                qualified, source_root / "src/animal_metrology" / f"{name}.py"
            )
            module = importlib.util.module_from_spec(spec)
            sys.modules[qualified] = module
            spec.loader.exec_module(module)
            loaded[name] = module
        yield loaded["reference"], loaded["evaluation"]
    finally:
        for name in list(sys.modules):
            if name == namespace or name.startswith(namespace + "."):
                del sys.modules[name]
        sys.modules.update(previous)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-dir", type=Path, required=True)
    parser.add_argument("--image-id", type=int, required=True)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/manifest.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--source-root",
        type=Path,
        help="Verified historical source snapshot (original saved runs default to baselines/frozen_v1)",
    )
    parser.add_argument(
        "--allow-heldout",
        action="store_true",
        help="Allow re-evaluation of the original frozen held-out run; not a new blind test",
    )
    args = parser.parse_args(argv)
    try:
        # Only metadata is read until the held-out gate has passed.
        entry = load_manifest_entry(args.manifest, args.image_id)
        held_out = is_held_out(args.manifest, args.image_id)
        if held_out and not args.allow_heldout:
            raise ValueError("Held-out data requires --allow-heldout and a frozen pipeline.")
        output_path = args.output.resolve()
        if any(
            output_path.is_relative_to(ROOT / directory) for directory in ("results", "baselines")
        ):
            raise ValueError(
                "Write re-evaluations outside preserved results/ and baselines/, e.g. outputs/."
            )
        result_path = args.prediction_dir / "result.json"
        if output_path in {
            (ROOT / "configs/frozen_pipeline.json").resolve(),
            args.manifest.resolve(),
            result_path.resolve(),
            (args.prediction_dir / "masks.npz").resolve(),
        }:
            raise ValueError("Evaluation output cannot overwrite its input or original freeze.")
        result = json.loads(result_path.read_text(encoding="utf-8-sig"))
        if not isinstance(result, dict):
            raise ValueError("result.json must contain a JSON object.")
        freeze_validation, source_validation = None, None
        source_root = _select_source_root(args, held_out)
        if source_root is not None and output_path.is_relative_to(source_root):
            raise ValueError("Evaluation output cannot overwrite its historical source snapshot.")
        if source_root is not None:
            source_validation = verify_historical_run(
                result, args.prediction_dir, args.image_id, source_root, ROOT, args.manifest
            )
            if held_out:
                freeze_validation = source_validation
        elif held_out:
            freeze_validation = verify_frozen_pipeline(
                result, ROOT / "configs/frozen_pipeline.json", ROOT, args.manifest
            )
        if source_root is not None:
            with _historical_modules(source_root) as (historical_reference, historical_evaluation):
                predictions, result = historical_reference.load_prediction_instances(
                    args.prediction_dir, args.manifest, args.image_id, result
                )
                references = historical_reference.load_reference_instances(
                    args.manifest, args.image_id
                )
                report = historical_evaluation.evaluate_instances(
                    predictions, references, min_match_iou=0.1
                )
        else:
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
            "source_validation": source_validation,
            "evaluator_source_root": (
                str(source_root.relative_to(ROOT))
                if source_root is not None and source_root.is_relative_to(ROOT)
                else str(source_root)
                if source_root is not None
                else "current_checkout"
            ),
            "evaluation_cli_sha256": sha256_file(Path(__file__)),
            "historical_re_evaluation": source_validation is not None,
            "new_blind_test": False,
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
