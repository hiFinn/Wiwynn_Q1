"""Selective downloads must follow the manifest and verify cached/new weights."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
from pathlib import Path

import pytest


@pytest.fixture
def downloader(tmp_path, monkeypatch):
    source = Path(__file__).resolve().parents[1] / "scripts/download_models.py"
    spec = importlib.util.spec_from_file_location("download_models_test", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = tmp_path
    (tmp_path / "configs").mkdir()
    records = []
    payloads = {}
    for name in ("existing_model", "maskrcnn_resnet50_fpn_v2_coco"):
        data = name.encode()
        url = "https://download.example.test/" + name
        payloads[url] = data
        records.append({"name": name, "path": name + ".pth", "url": url,
                        "sha256": hashlib.sha256(data).hexdigest()})
    (tmp_path / "configs/models.json").write_text(
        json.dumps({"models": records}), encoding="utf-8"
    )
    requests = []

    def fetch(request, *, timeout):
        requests.append(request.full_url)
        assert timeout == 120
        return io.BytesIO(payloads[request.full_url])

    monkeypatch.setattr(module.urllib.request, "urlopen", fetch)
    return module, records, requests


def test_only_accepts_a_new_manifest_model_without_downloading_others(downloader, capsys):
    module, records, requests = downloader
    item = records[1]
    module.main(["--only", item["name"]])
    assert requests == [item["url"]]
    assert (module.ROOT / "models" / item["path"]).read_bytes() == item["name"].encode()
    assert not (module.ROOT / "models" / records[0]["path"]).exists()
    assert item["sha256"] in capsys.readouterr().out


def test_all_verifies_all_models_and_reuses_valid_cached_weights(downloader):
    module, records, requests = downloader
    module.main(["--all"])
    assert requests == [item["url"] for item in records]
    requests.clear()
    module.main(["--all"])
    assert requests == []


def test_bad_cached_checkpoint_is_rejected_without_silent_overwrite(downloader):
    module, records, requests = downloader
    item = records[1]
    path = module.ROOT / "models" / item["path"]
    path.parent.mkdir()
    path.write_bytes(b"wrong checkpoint")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        module.main(["--only", item["name"]])
    assert requests == [] and path.read_bytes() == b"wrong checkpoint"


def test_unknown_only_option_fails_instead_of_silently_doing_nothing(downloader):
    module, _, requests = downloader
    with pytest.raises(SystemExit) as stopped:
        module.main(["--only", "not-in-manifest"])
    assert stopped.value.code == 2 and requests == []


def test_default_follows_config_and_does_not_download_historical_weights(downloader, monkeypatch):
    module, records, requests = downloader
    config = {"body_model": "maskrcnn_resnet50_fpn_v2", "head_guidance": True}
    (module.ROOT / "configs/pipeline.json").write_text(json.dumps(config), encoding="utf-8")

    def selected(value):
        assert value == config
        return {records[1]["name"]}

    monkeypatch.setattr(module, "required_model_names", selected)
    module.main([])
    assert requests == [records[1]["url"]]


def test_required_model_sets_preserve_v1_and_enable_hybrid(downloader):
    module, _, _ = downloader
    assert module.required_model_names({}) == {
        "maskrcnn_resnet50_fpn_coco", "sam2.1_hiera_tiny", "rtmpose_m_ap10k"}
    assert module.required_model_names({"body_model": "maskrcnn_resnet50_fpn_v2",
                                        "head_guidance": True}) == {
        "maskrcnn_resnet50_fpn_v2_coco", "sam2.1_hiera_tiny", "rtmpose_m_ap10k",
        "grounding_dino_tiny", "sam2.1_hiera_large"}
    with pytest.raises(ValueError, match="Unsupported body"):
        module.required_model_names({"body_model": "unknown"})


def test_multifile_checkpoint_verifies_each_declared_member(downloader):
    module, records, requests = downloader
    group = {"name": "grounded", "path": "grounded", "files": [
        {"path": "model.safetensors", "url": records[0]["url"],
         "sha256": records[0]["sha256"]},
        {"path": "config.json", "url": records[1]["url"],
         "sha256": records[1]["sha256"]},
    ]}
    (module.ROOT / "configs/models.json").write_text(
        json.dumps({"models": [group]}), encoding="utf-8"
    )
    module.main(["--only", "grounded"])
    assert requests == [record["url"] for record in records]
    for part, original in zip(group["files"], records):
        assert (module.ROOT / "models/grounded" / part["path"]).read_bytes() == original["name"].encode()
    requests.clear()
    module.main(["--only", "grounded"])
    assert requests == []
    (module.ROOT / "models/grounded/config.json").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        module.main(["--only", "grounded"])
    assert requests == []


@pytest.mark.parametrize("path", ["../outside", "nested/../../outside"])
def test_multifile_members_cannot_escape_model_directory(downloader, path):
    module, records, _ = downloader
    with pytest.raises(ValueError, match="relative and contained"):
        module.file_records({"name": "group", "path": "group", "files": [
            {**records[0], "path": path}
        ]})
