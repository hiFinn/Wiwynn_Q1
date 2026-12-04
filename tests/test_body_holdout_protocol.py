"""Frozen body-test gates must fail before models or held-out images are used."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "hybrid_body_protocol", ROOT / "scripts/experiments/evaluate_hybrid_body.py"
)
protocol = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(protocol)


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    baseline = {"body_model": "maskrcnn_resnet50_fpn_v2", "head_guidance": False, "body_score_threshold": 0.65, "body_mask_threshold": 0.5, "max_animals": 20}
    selected = {**baseline, "head_guidance": True}
    tracked = {}
    snapshots = {}
    candidates = {}
    for label, config in (("baseline_v2", baseline), ("selected_hybrid", selected)):
        path, snapshot = tmp_path / f"{label}.json", tmp_path / f"snapshot/{label}.json"
        protocol.write_json(path, config)
        snapshot.parent.mkdir(exist_ok=True)
        snapshot.write_bytes(path.read_bytes())
        tracked[path.name] = protocol.digest(path)
        snapshots[f"snapshot/{label}.json"] = protocol.digest(snapshot)
        candidates[label] = {"config": path.name, "snapshot_config": f"snapshot/{label}.json"}
    assets = ("source.py", "weights.bin", "data.json", "configs/models.json", "requirements.txt", "pyproject.toml", "data/validation_v2/manifest.json", "data/validation_v2/selection.json", "data/validation_v2/coco_instances.json", "data/validation_v2/images/example.jpg")
    for name in assets:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"registered bytes")
        tracked[name] = protocol.digest(path)
    monkeypatch.setattr(protocol, "source_dependencies", lambda root=tmp_path: [root / "source.py"])
    monkeypatch.setattr(protocol, "runtime", lambda: {"python": "fixed"})
    monkeypatch.setattr(protocol, "load_dataset", lambda directory: ({"images": [{"image_file": "images/example.jpg"}]}, {}, {}))
    monkeypatch.setattr(protocol, "registered_weights", lambda *args: [tmp_path / "weights.bin"])
    plan = {"test_image_ids": protocol.TEST_IDS, "acceptance": copy.deepcopy(protocol.ACCEPTANCE), "candidate_order": ["baseline_v2", "selected_hybrid"], "candidates": candidates, "tracked_files": tracked, "snapshot_files": snapshots, "runtime": {"python": "fixed"}, "data_dir": protocol.DATA_RELATIVE, "model_dir": protocol.MODEL_RELATIVE}
    return tmp_path, plan


def test_valid_freeze_checks_without_loading_models(frozen):
    root, plan = frozen
    protocol.validate_integrity(plan, root)


@pytest.mark.parametrize("name", ["source.py", "weights.bin", "data.json", "baseline_v2.json", "snapshot/selected_hybrid.json"])
def test_changed_source_weight_data_config_or_snapshot_is_refused(frozen, name):
    root, plan = frozen
    path = root / name
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="changed"):
        protocol.validate_integrity(plan, root)


def test_runtime_changes_are_refused(frozen):
    root, plan = frozen
    plan["runtime"] = {"python": "different"}
    with pytest.raises(ValueError, match="runtime differs"):
        protocol.validate_integrity(plan, root)


@pytest.mark.parametrize("key", ["data_dir", "model_dir"])
def test_frozen_assets_cannot_be_redirected(frozen, key):
    root, plan = frozen
    plan[key] = "another_collection"
    with pytest.raises(ValueError, match="redirected"):
        protocol.validate_integrity(plan, root)


@pytest.mark.parametrize("name", ["weights.bin", "data/validation_v2/manifest.json", "data/validation_v2/images/example.jpg", "configs/models.json"])
def test_required_weight_and_data_hashes_cannot_be_omitted(frozen, name):
    root, plan = frozen
    del plan["tracked_files"][name]
    with pytest.raises(ValueError, match="omits required data"):
        protocol.validate_integrity(plan, root)


@pytest.mark.parametrize("change", ["test_ids", "acceptance", "single_candidate", "untracked_source"])
def test_test_design_cannot_silently_change(frozen, change):
    root, plan = frozen
    if change == "test_ids":
        plan["test_image_ids"] = protocol.DEVELOPMENT_IDS[:5]
    elif change == "acceptance":
        plan["acceptance"]["floating_point_tolerance"] = 1.0
    elif change == "single_candidate":
        plan["candidate_order"] = ["selected_hybrid"]
    else:
        plan["tracked_files"].pop("source.py")
    with pytest.raises(ValueError):
        protocol.validate_integrity(plan, root)


def test_execution_claim_is_exclusive_and_preserves_first_record(tmp_path, monkeypatch):
    freeze = tmp_path / "freeze.json"
    freeze.write_text("{}", encoding="utf-8")
    receipt = tmp_path / "freeze.execution.json"
    monkeypatch.setattr(protocol, "relative", lambda path: path.name)
    first = protocol.claim_execution(receipt, freeze, tmp_path / "run")
    with pytest.raises(FileExistsError):
        protocol.claim_execution(receipt, freeze, tmp_path / "retry")
    assert json.loads(receipt.read_text(encoding="utf-8")) == first


@pytest.mark.parametrize("status", ["running", "failed", "completed"])
def test_fixed_cohort_receipt_blocks_a_different_freeze_filename(tmp_path, status):
    protocol.ensure_test_unused(tmp_path)
    receipt = protocol.execution_receipt(tmp_path)
    protocol.write_json(receipt, {"freeze_file": "old-freeze.json", "status": status})
    with pytest.raises(ValueError, match="already has an execution record"):
        protocol.ensure_test_unused(tmp_path)


def test_explicit_acknowledgement_is_required_before_reading_a_freeze(tmp_path):
    args = SimpleNamespace(acknowledge_fixed_test=False, freeze=tmp_path / "absent.json")
    with pytest.raises(ValueError, match="acknowledge-fixed-test"):
        protocol.run_test(args)


def test_development_cannot_substitute_test_images(tmp_path):
    with pytest.raises(ValueError, match="cannot be substituted"):
        protocol.run_candidate(tmp_path / "absent.json", tmp_path, tmp_path, tmp_path / "out", protocol.TEST_IDS, "development", "cpu", 1)


def test_acceptance_checks_every_metric_with_only_roundoff_tolerance():
    baseline = {"micro_precision": 0.8, "micro_recall": 0.9, "all_reference_mean_iou": 0.7}
    assert protocol.compare_acceptance(baseline, baseline)["body_non_regression_passed"]
    improved = {**baseline, "micro_precision": 0.9, "all_reference_mean_iou": 0.8}
    assert protocol.compare_acceptance(baseline, improved)["body_non_regression_passed"]
    for key in baseline:
        almost = {**baseline, key: baseline[key] - 0.5e-9}
        assert protocol.compare_acceptance(baseline, almost)["body_non_regression_passed"]
        degraded = {**improved, key: baseline[key] - 1e-5}
        assert not protocol.compare_acceptance(baseline, degraded)["body_non_regression_passed"]
    for invalid in (None, float("nan"), True):
        assert not protocol.compare_acceptance(baseline, {**baseline, "micro_recall": invalid})["body_non_regression_passed"]


def test_source_graph_includes_model_dependencies_but_excludes_service_ui():
    names = {path.name for path in protocol.source_dependencies()}
    assert {"pipeline.py", "pose.py", "grounding.py", "head_guidance.py", "geometry.py", "reference.py", "evaluation.py", "pose_isolation.py", "download_models.py"} <= names
    assert "api.py" not in names and "service.py" not in names


def test_weight_selection_excludes_unused_historical_v1(tmp_path):
    baseline = {"body_model": "maskrcnn_resnet50_fpn_v2"}
    selected = {**baseline, "head_guidance": True}
    models = []
    names = ("maskrcnn_resnet50_fpn_v2_coco", "sam2.1_hiera_tiny", "rtmpose_m_ap10k", "grounding_dino_tiny", "sam2.1_hiera_large")
    for name in names:
        path = tmp_path / (name + ".bin")
        path.write_bytes(name.encode())
        models.append({"name": name, "path": path.name, "sha256": protocol.digest(path)})
    models.append({"name": "maskrcnn_resnet50_fpn_coco", "path": "unused-absent-v1.bin", "sha256": "0" * 64})
    manifest = tmp_path / "models.json"
    protocol.write_json(manifest, {"models": models})
    actual = protocol.registered_weights(tmp_path, manifest, [baseline, selected])
    assert len(actual) == 5
    assert all(path.is_file() for path in actual)


@pytest.fixture
def known_provenance(tmp_path, monkeypatch):
    source = tmp_path / "src/animal_metrology/pipeline.py"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"inference source")
    manifest = tmp_path / "configs/models.json"
    protocol.write_json(manifest, {"models": []})
    weight = tmp_path / "models/required.bin"
    weight.parent.mkdir()
    weight.write_bytes(b"inference weights")
    saved = tmp_path / "known"
    protocol.write_json(saved / "config.json", {"body_model": "v2"})
    snapshot = saved / "source/src/animal_metrology/pipeline.py"
    snapshot.parent.mkdir(parents=True)
    snapshot.write_bytes(source.read_bytes())
    packages = {name: "1.0" for name in ("torch", "torchvision", "numpy", "Pillow", "onnxruntime", "sam-2", "transformers")}
    recorded = {"config": {"body_model": "v2"}, "config_sha256": protocol.digest(saved / "config.json"), "model_manifest_sha256": protocol.digest(manifest), "source_sha256": {"src/animal_metrology/pipeline.py": protocol.digest(source)}, "model_files_sha256": {"models/required.bin": protocol.digest(weight)}, "runtime": packages}
    protocol.write_json(saved / "protocol.json", recorded)
    monkeypatch.setattr(protocol, "ROOT", tmp_path)
    monkeypatch.setattr(protocol, "source_dependencies", lambda: [source])
    monkeypatch.setattr(protocol, "relative", lambda path: path.relative_to(tmp_path).as_posix())
    monkeypatch.setattr(protocol, "registered_weights", lambda *args: [weight])
    current_packages = copy.deepcopy(packages)
    monkeypatch.setattr(protocol, "runtime", lambda: {"packages": current_packages})
    return saved, recorded, source, weight


def test_known_case_at_run_provenance_matches_current_inference(known_provenance):
    saved, recorded, _, _ = known_provenance
    paths = protocol.validate_known_provenance(saved, recorded["config_sha256"])
    assert saved / "protocol.json" in paths
    assert saved / "source/src/animal_metrology/pipeline.py" in paths


@pytest.mark.parametrize("changed", ["source", "weight", "snapshot", "runtime"])
def test_old_known_case_evidence_cannot_certify_a_changed_pipeline(known_provenance, changed):
    saved, recorded, source, weight = known_provenance
    if changed in ("source", "weight", "snapshot"):
        path = {"source": source, "weight": weight, "snapshot": saved / "source/src/animal_metrology/pipeline.py"}[changed]
        path.write_bytes(b"changed since inference")
    else:
        recorded["runtime"]["torch"] = "old-version"
        protocol.write_json(saved / "protocol.json", recorded)
    with pytest.raises(ValueError):
        protocol.validate_known_provenance(saved, recorded["config_sha256"])


@pytest.fixture
def saved_body_cases(tmp_path, monkeypatch):
    import numpy as np
    from evaluate_body_candidates import aggregate, body_metrics

    from animal_metrology.reference import rasterize_polygons

    image_id = 42
    image = {"coco_image_id": image_id, "image_sha256": "registered-image", "width": 12, "height": 5}
    annotations = [{"id": index + 1, "image_id": image_id, "segmentation": [polygon]} for index, polygon in enumerate(([0, 0, 3, 0, 3, 3, 0, 3], [7, 0, 10, 0, 10, 3, 7, 3]))]
    dataset = ({"images": [image]}, {}, {"annotations": annotations})
    monkeypatch.setattr(protocol, "load_dataset", lambda directory: dataset)
    references = [{"id": row["id"], "mask": rasterize_polygons(row["segmentation"], 12, 5)} for row in annotations]
    predictions = [{"id": "animal_1", "mask": references[0]["mask"]}, {"id": "animal_2", "mask": references[0]["mask"]}]
    case = tmp_path / str(image_id)
    case.mkdir()
    np.savez_compressed(case / "masks.npz", **{row["id"]: row["mask"] for row in predictions})
    metadata = {"image_id": image_id, "image_sha256": image["image_sha256"], "predictions": [{"id": row["id"], "mask_key": row["id"]} for row in predictions]}
    protocol.write_json(case / "predictions.json", metadata)
    report = {"image_id": image_id, "prediction_masks_sha256": protocol.digest(case / "masks.npz"), "prediction_json_sha256": protocol.digest(case / "predictions.json"), "metrics": {str(t): body_metrics(predictions, references, t) for t in protocol.MATCH_THRESHOLDS}}
    protocol.write_json(case / "evaluation.json", report)
    summary = {"provenance": {"image_ids": [image_id]}, "per_image": [report], "aggregate": {str(t): aggregate([report], t) for t in protocol.MATCH_THRESHOLDS}}
    protocol.write_json(tmp_path / "summary.json", summary)
    return tmp_path, image_id, summary


def test_offline_recheck_reproduces_duplicate_false_positive_and_miss(saved_body_cases):
    output, image_id, summary = saved_body_cases
    metrics = protocol.recheck_saved_candidate(output, output / "unused-data-dir", [image_id])
    assert metrics == summary["aggregate"]
    assert metrics["0.5"]["true_positives"] == 1
    assert metrics["0.5"]["false_positives"] == 1
    assert metrics["0.5"]["misses"] == 1
    assert metrics["0.5"]["all_reference_mean_iou"] == 0.5


@pytest.mark.parametrize("changed", ["mask", "metrics", "summary", "image_ids"])
def test_offline_recheck_rejects_changed_saved_evidence(saved_body_cases, changed):
    output, image_id, summary = saved_body_cases
    case = output / str(image_id)
    if changed == "mask":
        path = case / "masks.npz"
        path.write_bytes(path.read_bytes() + b"changed")
    elif changed == "metrics":
        saved = protocol.read_json(case / "evaluation.json")
        saved["metrics"]["0.5"]["true_positives"] = 2
        protocol.write_json(case / "evaluation.json", saved)
    else:
        if changed == "summary":
            summary["aggregate"]["0.5"]["micro_precision"] = 1.0
        else:
            summary["provenance"]["image_ids"] = [999]
        protocol.write_json(output / "summary.json", summary)
    with pytest.raises(ValueError):
        protocol.recheck_saved_candidate(output, output / "unused-data-dir", [image_id])
