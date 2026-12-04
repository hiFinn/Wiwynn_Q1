"""Production body development runs and a frozen, single-attempt paired body test.

No test images are inferred by `development` or `freeze`. `test` requires a
verified freeze and an explicit acknowledgement, and evaluates BOTH candidates.
"""

from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

DEVELOPMENT_IDS = [39769, 49810, 63552, 77396, 187236, 402473, 411665, 413395, 551815, 570664]
TEST_IDS = [117374, 375493, 398810, 409867, 478393]
MATCH_THRESHOLDS = (0.5, 0.1)
DATA_RELATIVE = "data/validation_v2"
MODEL_RELATIVE = "models"
ACCEPTANCE = {
    "matching_iou_threshold": 0.5,
    "metrics_not_below_baseline": ["micro_precision", "micro_recall", "all_reference_mean_iou"],
    "floating_point_tolerance": 1e-9,
    "known_case_minimum_body_iou": 0.7,
    "known_case_minimum_eye_iou": 0.5,
    "known_case_maximum_distance_mae_px": 2.0,
    "known_case_complete_measurement_coverage": 1.0,
    "known_case_matching_iou_threshold": 0.1,
    "scope": "Body test only; known-case eye results are development regressions, not independent eye validation.",
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict, *, exclusive: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x" if exclusive else "w", encoding="utf-8", newline="\n") as target:
        target.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def relative(path: Path, root: Path = ROOT) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def contained(root: Path, name: str) -> Path:
    path = (root / name).resolve()
    if Path(name).is_absolute() or not path.is_relative_to(root.resolve()):
        raise ValueError("A frozen input path escapes the project directory.")
    return path


def runtime() -> dict:
    packages = {}
    for name in ("torch", "torchvision", "numpy", "Pillow", "opencv-python-headless", "onnxruntime", "sam-2", "transformers", "safetensors", "tokenizers", "hydra-core"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"python": platform.python_version(), "packages": packages}


def source_dependencies(root: Path = ROOT) -> list[Path]:
    """Follow local imports of inference/evaluation, excluding unrelated UI/API."""
    package = root / "src/animal_metrology"
    pending = [package / (name + ".py") for name in ("__init__", "pipeline", "evaluation", "reference")]
    paths = set()
    while pending:
        path = pending.pop().resolve()
        if path in paths:
            continue
        paths.add(path)
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level:
                if node.level != 1:
                    raise ValueError("Review a newly introduced parent-package dependency before freezing.")
                names = [node.module] if node.module else [alias.name for alias in node.names]
                for name in names:
                    dependency = package / (name.replace(".", "/") + ".py")
                    if dependency.is_file():
                        pending.append(dependency)
                    else:
                        raise ValueError(f"Unresolved local source dependency: {name}")
    paths.update(root / "scripts/experiments" / name for name in (
        "evaluate_hybrid_body.py", "evaluate_body_candidates.py", "prepare_validation.py",
    ))
    paths.add(root / "scripts/download_models.py")
    return sorted(paths)


def load_dataset(directory: Path) -> tuple[dict, dict, dict]:
    manifest = read_json(directory / "manifest.json")
    selection = read_json(directory / "selection.json")
    coco = read_json(directory / "coco_instances.json")
    if digest(directory / "selection.json") != manifest["selection_sha256"]:
        raise ValueError("Selection hash differs from the dataset manifest.")
    if digest(directory / "coco_instances.json") != manifest["body_annotations_sha256"]:
        raise ValueError("COCO subset hash differs from the dataset manifest.")
    if selection["development_image_ids"] != DEVELOPMENT_IDS or selection["fixed_body_test_image_ids"] != TEST_IDS:
        raise ValueError("The fixed image selection changed.")
    for split, ids in (("development_body", DEVELOPMENT_IDS), ("fixed_body_test", TEST_IDS)):
        if sorted(row["coco_image_id"] for row in manifest["images"] if row["split"] == split) != ids:
            raise ValueError("Manifest split identities differ from the fixed selection.")
    return manifest, selection, coco


def validate_configs(baseline: dict, selected: dict) -> None:
    if baseline.get("body_model") != "maskrcnn_resnet50_fpn_v2" or baseline.get("head_guidance", False) is not False:
        raise ValueError("The comparator must be ordinary Mask R-CNN v2 without head guidance.")
    if selected.get("body_model") != "maskrcnn_resnet50_fpn_v2" or selected.get("head_guidance") is not True:
        raise ValueError("The selected candidate must enable the production v2 hybrid head guidance.")
    for key in ("body_score_threshold", "body_mask_threshold", "max_animals"):
        if baseline[key] != selected[key]:
            raise ValueError(f"Body comparison requires identical {key}.")


def registered_weights(model_dir: Path, model_manifest: Path, configs: list[dict]) -> list[Path]:
    spec = importlib.util.spec_from_file_location(
        "body_protocol_model_selection", ROOT / "scripts/download_models.py"
    )
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)
    selected = set().union(*(helpers.required_model_names(config) for config in configs))
    models = {item["name"]: item for item in read_json(model_manifest)["models"]}
    if selected - set(models):
        raise ValueError("Required runtime models are absent from the model manifest.")
    paths = []
    for name in sorted(selected):
        for record in helpers.file_records(models[name]):
            path = contained(model_dir, record["path"])
            if digest(path) != record["sha256"]:
                raise ValueError(f"Registered weight failed SHA256: {path.name}")
            paths.append(path)
    return sorted(paths)


def validate_known_provenance(directory: Path, config_sha256: str) -> list[Path]:
    recorded = read_json(directory / "protocol.json")
    if recorded.get("config_sha256") != config_sha256 or digest(directory / "config.json") != config_sha256:
        raise ValueError("Known-case run configuration differs from the selected candidate.")
    model_manifest = ROOT / "configs/models.json"
    if recorded.get("model_manifest_sha256") != digest(model_manifest):
        raise ValueError("Known-case model manifest differs from the current registered models.")
    required_sources = [path for path in source_dependencies() if path.is_relative_to(ROOT / "src/animal_metrology")]
    paths = [directory / "protocol.json", directory / "config.json"]
    for path in required_sources:
        name = relative(path)
        expected = recorded.get("source_sha256", {}).get(name)
        snapshot = directory / "source" / name
        if expected != digest(path) or not snapshot.is_file() or digest(snapshot) != expected:
            raise ValueError(f"Known-case inference source differs: {name}")
        paths.append(snapshot)
    weights = registered_weights(ROOT / "models", model_manifest, [recorded["config"]])
    for path in weights:
        if recorded.get("model_files_sha256", {}).get(relative(path)) != digest(path):
            raise ValueError("Known-case model-file hashes differ from current runtime weights.")
    current_runtime = runtime()["packages"]
    required_packages = ("torch", "torchvision", "numpy", "Pillow", "onnxruntime", "sam-2", "transformers")
    if any(recorded.get("runtime", {}).get(name) != current_runtime[name] for name in required_packages):
        raise ValueError("Known-case runtime differs from the current inference environment.")
    return paths


def validate_known_cases(directory: Path, config_sha256: str) -> tuple[dict, list[Path]]:
    """Recompute saved known cases; never generate predictions from references."""
    from animal_metrology.evaluation import evaluate_instances
    from animal_metrology.reference import load_prediction_instances, load_reference_instances

    manifest = ROOT / "data/manifest.json"
    records, paths = {}, [manifest, *validate_known_provenance(directory, config_sha256)]
    original_manifest = read_json(manifest)
    paths.append(contained(manifest.parent, original_manifest["official_body_annotation_file"]))
    for image_id in (555705, 333772):
        case = directory / str(image_id)
        result = read_json(case / "result.json")
        if result.get("pipeline_config_sha256") != config_sha256:
            raise ValueError("Known cases were not produced with the selected configuration.")
        if result.get("status") != "complete" or result.get("completion", {}).get("requirements_met") is not True:
            raise ValueError("A known case did not complete all required measurements.")
        predictions, _ = load_prediction_instances(case, manifest, image_id)
        references = load_reference_instances(manifest, image_id)
        report = evaluate_instances(predictions, references, min_match_iou=0.1)
        saved = read_json(case / "evaluation.json")
        for key in ("body", "eyes", "distances"):
            if report[key] != saved[key]:
                raise ValueError("Saved known-case evaluation does not reproduce from its masks.")
        body, eyes, distances = report["body"], report["eyes"], report["distances"]["all"]
        valid = (
            result["animal_count"] == 2
            and body["reference_count"] == body["prediction_count"] == body["matched_count"] == 2
            and eyes["expected_count"] == eyes["available_count"] == 4
            and distances["expected_count"] == distances["available_count"] == 3
            and body["mean_iou_all_references"] >= ACCEPTANCE["known_case_minimum_body_iou"]
            and eyes["mean_iou_all_reference_eyes"] >= ACCEPTANCE["known_case_minimum_eye_iou"]
            and distances["coverage"] == 1.0
            and distances["mae_px"] <= ACCEPTANCE["known_case_maximum_distance_mae_px"]
        )
        if not valid:
            raise ValueError(f"Known case {image_id} fails the predeclared engineering criteria.")
        records[str(image_id)] = {"body_mean_iou": body["mean_iou_all_references"], "eye_mean_iou": eyes["mean_iou_all_reference_eyes"], "distance_mae_px": distances["mae_px"], "distance_coverage": distances["coverage"], "role": "known_development_regression_not_new_blind_test"}
        paths.extend(case / name for name in ("result.json", "masks.npz", "evaluation.json"))
        entry = next(row for row in original_manifest["images"] if row["coco_image_id"] == image_id)
        paths.extend(contained(manifest.parent, entry[key]) for key in ("image_file", "reviewed_eye_annotation_file"))
    return records, paths


def validate_integrity(plan: dict, root: Path = ROOT, *, compare_runtime: bool = True) -> None:
    if plan["test_image_ids"] != TEST_IDS or plan["acceptance"] != ACCEPTANCE:
        raise ValueError("Frozen test identities or acceptance rules differ from this runner.")
    if plan["candidate_order"] != ["baseline_v2", "selected_hybrid"] or set(plan["candidates"]) != {"baseline_v2", "selected_hybrid"}:
        raise ValueError("The frozen test must include both candidates in the registered order.")
    for path in source_dependencies(root):
        if relative(path, root) not in plan["tracked_files"]:
            raise ValueError("The freeze omits a required inference or evaluation source.")
    configs = {}
    for label, candidate in plan["candidates"].items():
        expected = plan["tracked_files"].get(candidate["config"])
        if not expected or plan["snapshot_files"].get(candidate["snapshot_config"]) != expected:
            raise ValueError("Frozen candidate configuration lacks an identical source snapshot.")
        configs[label] = read_json(contained(root, candidate["config"]))
    validate_configs(configs["baseline_v2"], configs["selected_hybrid"])
    if plan["data_dir"] != DATA_RELATIVE or plan["model_dir"] != MODEL_RELATIVE:
        raise ValueError("Frozen data/model locations cannot be redirected to another collection.")
    data_dir = root / DATA_RELATIVE
    manifest, _, _ = load_dataset(data_dir)
    required_assets = [root / "configs/models.json", root / "requirements.txt", root / "pyproject.toml"]
    required_assets.extend(data_dir / name for name in ("manifest.json", "selection.json", "coco_instances.json"))
    required_assets.extend(contained(data_dir, row["image_file"]) for row in manifest["images"])
    required_assets.extend(registered_weights(root / MODEL_RELATIVE, root / "configs/models.json", list(configs.values())))
    if any(relative(path, root) not in plan["tracked_files"] for path in required_assets):
        raise ValueError("The freeze omits required data, weights, or runtime manifests.")
    for name, expected in plan["tracked_files"].items():
        if digest(contained(root, name)) != expected:
            raise ValueError(f"Frozen input changed: {name}")
    for name, expected in plan["snapshot_files"].items():
        if digest(contained(root, name)) != expected:
            raise ValueError(f"Frozen snapshot changed: {name}")
    if compare_runtime and runtime() != plan["runtime"]:
        raise ValueError("The Python or installed model runtime differs from the frozen environment.")


def execution_receipt(root: Path = ROOT) -> Path:
    return root / DATA_RELATIVE / "body_test_execution.json"


def ensure_test_unused(root: Path = ROOT) -> None:
    if execution_receipt(root).exists():
        raise ValueError("This fixed body-test cohort already has an execution record; use recheck for offline evaluation.")


def claim_execution(path: Path, freeze_path: Path, output: Path) -> dict:
    receipt = {"status": "running", "started_at_utc": now(), "freeze_sha256": digest(freeze_path), "freeze_file": relative(freeze_path), "output": relative(output), "policy": "One paired test attempt per fixed cohort, independent of freeze filename; failures remain recorded and are not silently retried."}
    write_json(path, receipt, exclusive=True)
    return receipt


def compare_acceptance(baseline: dict, selected: dict) -> dict:
    tolerance = ACCEPTANCE["floating_point_tolerance"]
    checks = {}
    deltas = {}
    for key in ACCEPTANCE["metrics_not_below_baseline"]:
        old, new = baseline.get(key), selected.get(key)
        valid = all(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) for value in (old, new))
        deltas[key] = new - old if valid else None
        checks[key] = valid and new + tolerance >= old
    return {"body_non_regression_passed": all(checks.values()), "checks": checks, "selected_minus_baseline": deltas, "tolerance": tolerance, "eye_generalization_verified": False}


def freeze(args) -> None:
    relative(args.freeze)
    ensure_test_unused()
    if relative(args.data_dir) != DATA_RELATIVE or relative(args.model_dir) != MODEL_RELATIVE:
        raise ValueError("This protocol freezes the registered data/validation_v2 and models directories only.")
    if args.freeze.exists():
        raise ValueError("Refusing to overwrite an existing freeze or execution record.")
    baseline, selected = read_json(args.baseline_config), read_json(args.selected_config)
    validate_configs(baseline, selected)
    manifest, _, _ = load_dataset(args.data_dir)
    known, known_paths = validate_known_cases(args.known_cases_dir, digest(args.selected_config))
    model_manifest = ROOT / "configs/models.json"
    model_paths = registered_weights(args.model_dir, model_manifest, [baseline, selected])
    source_paths = source_dependencies()
    input_paths = [args.baseline_config, args.selected_config, model_manifest, ROOT / "requirements.txt", ROOT / "pyproject.toml"]
    data_paths = [args.data_dir / name for name in ("manifest.json", "selection.json", "coco_instances.json")]
    for row in manifest["images"]:
        path = contained(args.data_dir, row["image_file"])
        if digest(path) != row["image_sha256"]:
            raise ValueError("A registered validation image changed.")
        data_paths.append(path)
    tracked_paths = sorted(set(source_paths + input_paths + data_paths + known_paths + model_paths))
    tracked = {relative(path): digest(path) for path in tracked_paths}
    snapshot = args.freeze.parent / (args.freeze.stem + "_snapshot")
    if snapshot.exists():
        raise ValueError("Refusing to overwrite an existing source/config snapshot.")
    snapshots = {}
    for path in sorted(set(source_paths + input_paths)):
        destination = snapshot / relative(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(path.read_bytes())
        snapshots[relative(destination)] = digest(destination)
    plan = {
        "schema_version": "1.0",
        "created_at_utc": now(),
        "purpose": "One fixed paired body test after development; no independent eye annotations.",
        "data_dir": relative(args.data_dir),
        "model_dir": relative(args.model_dir),
        "test_image_ids": TEST_IDS,
        "development_image_ids": DEVELOPMENT_IDS,
        "candidate_order": ["baseline_v2", "selected_hybrid"],
        "candidates": {"baseline_v2": {"config": relative(args.baseline_config), "snapshot_config": relative(snapshot / relative(args.baseline_config))}, "selected_hybrid": {"config": relative(args.selected_config), "snapshot_config": relative(snapshot / relative(args.selected_config))}},
        "execution": {"device": args.device, "threads": args.threads},
        "runtime": runtime(),
        "acceptance": ACCEPTANCE,
        "known_case_evidence": known,
        "tracked_files": tracked,
        "snapshot_files": snapshots,
        "claim_policy": "An exclusive execution receipt is created before constructing either model; all five images and both candidates are mandatory.",
    }
    write_json(args.freeze, plan, exclusive=True)
    print(json.dumps({"freeze": str(args.freeze), "sha256": digest(args.freeze), "tracked_files": len(tracked), "test_inference_performed": False}), flush=True)


def run_candidate(config_path: Path, data_dir: Path, model_dir: Path, output: Path, image_ids: list[int], label: str, device: str, threads: int, freeze_plan: dict | None = None) -> dict:
    if image_ids != (TEST_IDS if freeze_plan is not None else DEVELOPMENT_IDS):
        raise ValueError("Development and fixed-test image identities cannot be substituted.")
    import numpy as np
    import torch
    from evaluate_body_candidates import aggregate, body_metrics
    from PIL import Image

    from animal_metrology.pipeline import AutomaticPipeline
    from animal_metrology.reference import rasterize_polygons

    if output.exists():
        raise ValueError(f"Refusing to overwrite prior results: {output}")
    manifest, _, coco = load_dataset(data_dir)
    by_id = {row["coco_image_id"]: row for row in manifest["images"]}
    config = read_json(config_path)
    weight_manifest = ROOT / "configs/models.json"
    weight_paths = registered_weights(model_dir, weight_manifest, [config])
    sources = source_dependencies()
    torch.set_num_threads(threads)
    torch.manual_seed(0)
    output.mkdir(parents=True)
    (output / "effective_config.json").write_bytes(config_path.read_bytes())
    for source in sources:
        snapshot = output / "source_snapshot" / relative(source)
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes(source.read_bytes())
    provenance = {
        "label": label,
        "image_ids": image_ids,
        "role": "fixed_body_test" if freeze_plan else "development_body",
        "config": config,
        "config_sha256": digest(config_path),
        "manifest_sha256": digest(data_dir / "manifest.json"),
        "source_sha256": {relative(path): digest(path) for path in sources},
        "model_manifest_sha256": digest(weight_manifest),
        "weights_sha256": {relative(path): digest(path) for path in weight_paths},
        "runtime": runtime(),
        "device": device,
        "threads": threads,
        "started_at_utc": now(),
        "reference_used_for_inference": False,
        "eye_accuracy_evaluated": False,
    }
    write_json(output / "provenance.json", provenance)
    pipeline = AutomaticPipeline(model_dir, device, config_path)
    reports = []
    try:
        for image_id in image_ids:
            image = by_id[image_id]
            path = contained(data_dir, image["image_file"])
            if digest(path) != image["image_sha256"]:
                raise ValueError("Input image checksum changed.")
            with Image.open(path) as opened:
                if opened.size != (image["width"], image["height"]):
                    raise ValueError("Input image dimensions changed.")
                pixels = np.array(opened.convert("RGB"))
            started = time.perf_counter()
            predictions = pipeline.detect(pixels)
            elapsed = time.perf_counter() - started
            case = output / str(image_id)
            case.mkdir()
            np.savez_compressed(case / "masks.npz", **{row["id"]: row["mask"] for row in predictions})
            value = {"image_id": image_id, "image_rgb_sha256": hashlib.sha256(pixels.tobytes()).hexdigest(), "image_sha256": image["image_sha256"], "image": {"width": image["width"], "height": image["height"]}, "inference_seconds": elapsed, "model_info": pipeline.model_info, "instance_guidance": getattr(pipeline, "instance_guidance", None), "predictions": [{"id": row["id"], "category": row["category"], "bbox_xyxy": row["bbox"], "score": row["score"], "mask_key": row["id"]} for row in predictions]}
            write_json(case / "predictions.json", value)
            references = [{"id": row["id"], "mask": rasterize_polygons(row["segmentation"], image["width"], image["height"])} for row in coco["annotations"] if row["image_id"] == image_id]
            report = {"image_id": image_id, "prediction_masks_sha256": digest(case / "masks.npz"), "prediction_json_sha256": digest(case / "predictions.json"), "inference_seconds": elapsed, "metrics": {str(t): body_metrics(predictions, references, t) for t in MATCH_THRESHOLDS}}
            write_json(case / "evaluation.json", report)
            reports.append(report)
            metric = report["metrics"]["0.5"]
            print(json.dumps({"candidate": label, "image_id": image_id, "tp": metric["true_positives"], "fp": metric["false_positives"], "misses": metric["misses"], "mean_iou": metric["all_reference_mean_iou"]}), flush=True)
        summary = {"provenance": provenance, "aggregate": {str(t): aggregate(reports, t) for t in MATCH_THRESHOLDS}, "per_image": reports, "finished_at_utc": now()}
        write_json(output / "summary.json", summary)
        return summary
    finally:
        del pipeline
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_test(args) -> None:
    if not args.acknowledge_fixed_test:
        raise ValueError("Explicit --acknowledge-fixed-test is required for the single paired test.")
    plan = read_json(args.freeze)
    ensure_test_unused()
    freeze_sha256 = digest(args.freeze)
    validate_integrity(plan)
    if args.output.exists():
        raise ValueError("Test output directory must be new.")
    receipt_path = execution_receipt()
    receipt = claim_execution(receipt_path, args.freeze, args.output)
    try:
        summaries = {}
        for label in plan["candidate_order"]:
            if digest(args.freeze) != freeze_sha256:
                raise ValueError("The freeze file changed during the paired test.")
            validate_integrity(plan)
            candidate = plan["candidates"][label]
            summaries[label] = run_candidate(contained(ROOT, candidate["snapshot_config"]), contained(ROOT, plan["data_dir"]), contained(ROOT, plan["model_dir"]), args.output / label, TEST_IDS, label, plan["execution"]["device"], plan["execution"]["threads"], plan)
        validate_integrity(plan)
        if digest(args.freeze) != freeze_sha256:
            raise ValueError("The freeze file changed during the paired test.")
        comparison = {
            "freeze_sha256": freeze_sha256,
            "role": "fixed_body_test",
            "image_ids": TEST_IDS,
            "acceptance": compare_acceptance(summaries["baseline_v2"]["aggregate"]["0.5"], summaries["selected_hybrid"]["aggregate"]["0.5"]),
            "candidates": {name: {"aggregate": summary["aggregate"], "summary_sha256": digest(args.output / name / "summary.json")} for name, summary in summaries.items()},
            "known_case_evidence": plan["known_case_evidence"],
            "finished_at_utc": now(),
        }
        write_json(args.output / "comparison.json", comparison)
        receipt.update(status="completed", finished_at_utc=now(), comparison_sha256=digest(args.output / "comparison.json"))
        print(json.dumps(comparison, allow_nan=False), flush=True)
    except BaseException as exc:
        receipt.update(status="failed", finished_at_utc=now(), failure_type=type(exc).__name__, failure_message=str(exc))
        raise
    finally:
        write_json(receipt_path, receipt)


def recheck_saved_candidate(output: Path, data_dir: Path, image_ids: list[int]) -> dict:
    """Recompute from saved masks only, including misses and extra predictions."""
    import numpy as np
    from evaluate_body_candidates import aggregate, body_metrics

    from animal_metrology.reference import rasterize_polygons

    manifest, _, coco = load_dataset(data_dir)
    by_id = {row["coco_image_id"]: row for row in manifest["images"]}
    saved_summary = read_json(output / "summary.json")
    if saved_summary["provenance"]["image_ids"] != image_ids:
        raise ValueError("Saved candidate does not contain every registered image.")
    reports = []
    for image_id in image_ids:
        case, image = output / str(image_id), by_id[image_id]
        saved = read_json(case / "evaluation.json")
        metadata = read_json(case / "predictions.json")
        if saved["prediction_masks_sha256"] != digest(case / "masks.npz") or saved["prediction_json_sha256"] != digest(case / "predictions.json"):
            raise ValueError("Saved prediction bytes changed.")
        if metadata["image_id"] != image_id or metadata["image_sha256"] != image["image_sha256"]:
            raise ValueError("Saved predictions refer to another image.")
        keys = [row["mask_key"] for row in metadata["predictions"]]
        predictions = []
        with np.load(case / "masks.npz", allow_pickle=False) as arrays:
            if len(keys) != len(set(keys)) or set(keys) != set(arrays.files):
                raise ValueError("Prediction records and saved masks differ.")
            for row in metadata["predictions"]:
                mask = arrays[row["mask_key"]]
                if mask.shape != (image["height"], image["width"]) or mask.dtype != np.bool_:
                    raise ValueError("Saved prediction mask has the wrong dimensions or type.")
                predictions.append({"id": row["id"], "mask": mask})
        references = [{"id": row["id"], "mask": rasterize_polygons(row["segmentation"], image["width"], image["height"])} for row in coco["annotations"] if row["image_id"] == image_id]
        metrics = {str(t): body_metrics(predictions, references, t) for t in MATCH_THRESHOLDS}
        if metrics != saved["metrics"]:
            raise ValueError("Saved metrics do not reproduce from prediction masks.")
        reports.append(saved)
    aggregates = {str(t): aggregate(reports, t) for t in MATCH_THRESHOLDS}
    if saved_summary["per_image"] != reports or saved_summary["aggregate"] != aggregates:
        raise ValueError("Saved summary does not reproduce from all image reports.")
    return aggregates


def recheck(args) -> None:
    """Verify published test evidence without weights, GPU, or another attempt."""
    plan = read_json(args.freeze)
    if plan["test_image_ids"] != TEST_IDS or plan["acceptance"] != ACCEPTANCE or plan["candidate_order"] != ["baseline_v2", "selected_hybrid"]:
        raise ValueError("Frozen test identities, candidates, or acceptance rules changed.")
    if plan["data_dir"] != DATA_RELATIVE:
        raise ValueError("The registered evaluation dataset cannot be redirected.")
    # Only inputs to offline metric calculation must match the original run.
    # Inference weights, CUDA and the training/inference runtime are not needed.
    required = [f"{DATA_RELATIVE}/{name}" for name in ("manifest.json", "selection.json", "coco_instances.json")]
    required.extend(f"src/animal_metrology/{name}.py" for name in ("geometry", "evaluation", "reference"))
    required.extend(("scripts/experiments/evaluate_body_candidates.py", "scripts/experiments/evaluate_hybrid_body.py"))
    for name in required:
        if plan["tracked_files"].get(name) != digest(contained(ROOT, name)):
            raise ValueError(f"An offline evaluation input differs from the freeze: {name}")
    receipt = read_json(execution_receipt())
    comparison = read_json(args.output / "comparison.json")
    freeze_sha256 = digest(args.freeze)
    if receipt.get("status") != "completed" or receipt.get("freeze_sha256") != freeze_sha256 or comparison.get("freeze_sha256") != freeze_sha256:
        raise ValueError("The completed execution record does not match this freeze.")
    if receipt.get("comparison_sha256") != digest(args.output / "comparison.json"):
        raise ValueError("Saved comparison differs from the completed execution record.")
    aggregates = {}
    for label in plan["candidate_order"]:
        case = args.output / label
        if comparison["candidates"][label]["summary_sha256"] != digest(case / "summary.json"):
            raise ValueError("Saved candidate summary changed.")
        aggregates[label] = recheck_saved_candidate(case, ROOT / DATA_RELATIVE, TEST_IDS)
        if aggregates[label] != comparison["candidates"][label]["aggregate"]:
            raise ValueError("Saved comparison differs from recalculated metrics.")
    acceptance = compare_acceptance(aggregates["baseline_v2"]["0.5"], aggregates["selected_hybrid"]["0.5"])
    if acceptance != comparison["acceptance"]:
        raise ValueError("The acceptance decision does not reproduce.")
    print(json.dumps({"verified": True, "model_inference_performed": False, "image_ids": TEST_IDS, "candidates": aggregates, "acceptance": acceptance}, allow_nan=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    development = actions.add_parser("development")
    development.add_argument("--config", type=Path, required=True)
    development.add_argument("--output", type=Path, required=True)
    development.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    development.add_argument("--threads", type=int, default=4)
    development.add_argument("--data-dir", type=Path, default=ROOT / "data/validation_v2")
    development.add_argument("--model-dir", type=Path, default=ROOT / "models")
    freezing = actions.add_parser("freeze")
    freezing.add_argument("--baseline-config", type=Path, required=True)
    freezing.add_argument("--selected-config", type=Path, required=True)
    freezing.add_argument("--known-cases-dir", type=Path, required=True)
    freezing.add_argument("--freeze", type=Path, required=True)
    freezing.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    freezing.add_argument("--threads", type=int, default=4)
    freezing.add_argument("--data-dir", type=Path, default=ROOT / "data/validation_v2")
    freezing.add_argument("--model-dir", type=Path, default=ROOT / "models")
    testing = actions.add_parser("test")
    testing.add_argument("--freeze", type=Path, required=True)
    testing.add_argument("--output", type=Path, required=True)
    testing.add_argument("--acknowledge-fixed-test", action="store_true")
    rechecking = actions.add_parser("recheck")
    rechecking.add_argument("--freeze", type=Path, required=True)
    rechecking.add_argument("--output", type=Path, required=True, help="Existing paired-test output directory; no files are modified.")
    args = parser.parse_args()
    if getattr(args, "threads", 1) < 1:
        parser.error("--threads must be positive")
    if args.action == "development":
        summary = run_candidate(args.config, args.data_dir, args.model_dir, args.output, DEVELOPMENT_IDS, "selected_hybrid", args.device, args.threads)
        print(json.dumps(summary["aggregate"], allow_nan=False), flush=True)
    elif args.action == "freeze":
        freeze(args)
    elif args.action == "test":
        run_test(args)
    else:
        recheck(args)


if __name__ == "__main__":
    main()
