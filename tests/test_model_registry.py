"""Detector selection must bind the right architecture, checkpoint and metadata."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from animal_metrology import pipeline as module


@pytest.fixture
def model_setup(tmp_path):
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "configs/pipeline.json").read_text(encoding="utf-8"))
    # The production default may change; explicitly exercise legacy omission.
    config.pop("body_model", None)
    config.pop("pose_background", None)
    config.pop("pose_mask_dilation_radius", None)
    config.pop("pose_flip_test", None)
    config.pop("head_guidance", None)
    config.pop("body_sam_checkpoint", None)
    config.pop("body_sam_config", None)
    config_file = tmp_path / "pipeline.json"
    model_dir = tmp_path / "models"
    for filename in (
        "maskrcnn_resnet50_fpn_coco.pth",
        "maskrcnn_resnet50_fpn_v2_coco.pth",
        "rtmpose_ap10k/model.onnx",
        "sam2.1_hiera_tiny.pt",
    ):
        path = model_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test fixture, never an actual model")
    return config, config_file, model_dir


@pytest.mark.parametrize(
    "selection,expected,pose_options",
    [
        (None, "maskrcnn_resnet50_fpn", {}),
        ("maskrcnn_resnet50_fpn", "maskrcnn_resnet50_fpn",
         {"pose_background": "black", "pose_mask_dilation_radius": 32}),
        ("maskrcnn_resnet50_fpn_v2", "maskrcnn_resnet50_fpn_v2",
         {"pose_background": "mean", "pose_mask_dilation_radius": 0, "pose_flip_test": True}),
        ("maskrcnn_resnet50_fpn_v2", "maskrcnn_resnet50_fpn_v2", {"head_guidance": True}),
    ],
)
def test_model_choice_keeps_builder_checkpoint_and_metadata_consistent(
    model_setup, monkeypatch, selection, expected, pose_options
):
    config, config_file, model_dir = model_setup
    if selection is not None:
        config["body_model"] = selection
    config.update(pose_options)
    config_file.write_text(json.dumps(config), encoding="utf-8")
    events = []

    class Detector:
        def load_state_dict(self, state):
            events.append(("state", state))

        def to(self, device):
            events.append(("device", device))
            return self

        def eval(self):
            events.append(("eval", True))
            return self

    def builder(name):
        def create(**kwargs):
            events.append(("builder", name, kwargs))
            return Detector()
        return create

    registry = {
        name: {**spec, "builder": builder(name)}
        for name, spec in module.BODY_MODEL_REGISTRY.items()
    }
    monkeypatch.setattr(module, "BODY_MODEL_REGISTRY", registry)

    def load(path, *, map_location, weights_only):
        events.append(("load", path.name, map_location, weights_only))
        return "synthetic-state"

    monkeypatch.setattr(module.torch, "load", load)
    def pose_constructor(*args, **kwargs):
        events.append(("pose", kwargs))
        return object()

    monkeypatch.setattr(module, "AnimalPosePredictor", pose_constructor)
    sam_builds = []

    def build_sam(config, *args, **kwargs):
        sam_builds.append(config)
        return object()

    monkeypatch.setitem(sys.modules, "sam2.build_sam", SimpleNamespace(build_sam2=build_sam))
    monkeypatch.setitem(
        sys.modules, "sam2.sam2_image_predictor",
        SimpleNamespace(SAM2ImagePredictor=lambda *a, **k: object()),
    )
    monkeypatch.setattr(
        "animal_metrology.grounding.GroundingHeadDetector",
        lambda *args, **kwargs: SimpleNamespace(model_info={"prompt": "cat head."}),
    )
    pipeline = module.AutomaticPipeline(model_dir=model_dir, device="cpu", config_path=config_file)
    selected = registry[expected]
    assert events[0] == (
        "builder", expected,
        {"weights": None, "weights_backbone": None,
         "box_detections_per_img": max(20, config["max_animals"])},
    )
    assert ("load", selected["filename"], "cpu", True) in events
    assert ("state", "synthetic-state") in events
    assert ("device", "cpu") in events and ("eval", True) in events
    assert pipeline.model_info["body_model"] == expected
    assert pipeline.model_info["body_weights_file"] == selected["filename"]
    assert pipeline.model_info["body"] == selected["description"]
    assert pipeline.model_info["pose_background"] == config.get("pose_background", "original")
    assert pipeline.model_info["pose_mask_dilation_radius"] == config.get(
        "pose_mask_dilation_radius", 5
    )
    assert pipeline.model_info["pose_flip_test"] is config.get("pose_flip_test", False)
    assert ("pose", {"device": "cpu", "flip_test": config.get("pose_flip_test", False)}) in events
    assert sam_builds == ["configs/sam2.1/sam2.1_hiera_t.yaml"]
    assert pipeline.body_sam_predictor is None
    assert pipeline.model_info["head_guidance"] is config.get("head_guidance", False)
    if config.get("head_guidance"):
        assert pipeline.model_info["instance_guidance"]["body_sam_checkpoint"] == "sam2.1_hiera_large.pt"
        assert pipeline.model_info["instance_guidance"]["head_detector"]["prompt"] == "cat head."


@pytest.mark.parametrize("selection", ["unregistered-model", None, []])
def test_unknown_model_is_rejected_before_loading_weights(model_setup, selection):
    config, config_file, _ = model_setup
    config["body_model"] = selection
    config_file.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported body_model"):
        module.AutomaticPipeline("nonexistent-model-directory", "cpu", config_file)


def test_v2_missing_weights_never_silently_load_v1(model_setup):
    config, config_file, model_dir = model_setup
    config["body_model"] = "maskrcnn_resnet50_fpn_v2"
    config_file.write_text(json.dumps(config), encoding="utf-8")
    (model_dir / "maskrcnn_resnet50_fpn_v2_coco.pth").unlink()
    with pytest.raises(FileNotFoundError, match="maskrcnn_resnet50_fpn_v2_coco.pth"):
        module.AutomaticPipeline(model_dir, "cpu", config_file)


def test_each_detector_checkpoint_is_present_in_download_manifest():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "configs/models.json").read_text(encoding="utf-8"))
    models = {row["path"]: row for row in manifest["models"]}
    for spec in module.BODY_MODEL_REGISTRY.values():
        record = models[spec["filename"]]
        assert record["url"].startswith("https://download.pytorch.org/models/")
        assert len(record["sha256"]) == 64


@pytest.mark.parametrize(
    "field,value",
    [("pose_background", value) for value in ("white", None, [])]
    + [("pose_mask_dilation_radius", value) for value in (-1, 33, 2.5, True, "5", None)]
    + [("pose_flip_test", value) for value in (0, 1, "false", None)],
)
def test_invalid_pose_isolation_config_fails_before_loading_models(model_setup, field, value):
    config, config_file, _ = model_setup
    config[field] = value
    config_file.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match=field):
        module.AutomaticPipeline("nonexistent-model-directory", "cpu", config_file)
