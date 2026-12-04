from __future__ import annotations

import io
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import animal_metrology.api as api_module
from animal_metrology.api import Settings, create_app

AUTH = ("test-user", "test-password")


def png_bytes(size=(12, 10)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, "#819d73").save(buffer, format="PNG")
    return buffer.getvalue()


def fake_analyzer(image: Image.Image, output_dir: Path) -> dict:
    image.save(output_dir / "overlay.png")
    (output_dir / "measurements.csv").write_text(
        "measurement_type,animal_a_id,distance_px,unit,status\ninter_eye,animal_1,5.0,px,ok\n",
        encoding="utf-8",
    )
    return {
        "schema_version": "1.1",
        "status": "insufficient_animals",
        "completion": {
            "requirements_met": False,
            "minimum_animals": 2,
            "detected_animals": 1,
            "measurable_animals": 1,
            "available_right_eye_pairs": 0,
            "missing_requirements": ["insufficient_animals", "no_valid_right_eye_pair"],
            "scope": "detected_instances_only",
            "accuracy_verified": False,
        },
        "warnings": ["僅偵測到一隻動物，無法計算跨動物右眼距離。"],
        "image": {"width": image.width, "height": image.height},
        "animals": [{"id": "animal_1", "category": "cat", "eyes": {}}],
        "measurements": {
            "animals": [
                {
                    "animal_id": "animal_1",
                    "left_eye_center": [0.0, 0.0],
                    "right_eye_center": [3.0, 4.0],
                    "inter_eye_distance_px": 5.0,
                    "status": "ok",
                    "reason": None,
                }
            ],
            "right_eye_pairs": [],
        },
        "artifacts": {
            "overlay": "overlay.png",
            "measurements_csv": "measurements.csv",
            "result_json": "result.json",
        },
    }


@pytest.fixture
def settings(tmp_path):
    sample_dir = tmp_path / "samples"
    sample_dir.mkdir()
    Image.new("RGB", (12, 10), "gray").save(sample_dir / "000000555705.jpg")
    Image.new("RGB", (14, 11), "white").save(sample_dir / "000000333772.jpg")
    return Settings(
        username=AUTH[0], password=AUTH[1], output_dir=tmp_path / "outputs", sample_dir=sample_dir
    )


@pytest.fixture
def client(settings):
    with TestClient(create_app(analyzer=fake_analyzer, settings=settings)) as c:
        yield c


def test_health_is_public_and_does_not_initialize_inference(settings):
    def forbidden(*args):
        raise AssertionError("Health must not call the analyzer")

    with TestClient(create_app(analyzer=forbidden, settings=settings)) as client:
        assert client.get("/health").json() == {
            "status": "ok",
            "busy": False,
            "inference_initialized": False,
        }


@pytest.mark.parametrize("path", ["/", "/docs", "/openapi.json", "/api/samples", "/static/app.js"])
def test_interface_and_docs_require_credentials(client, path):
    response = client.get(path)
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Basic"
    assert client.get(path, auth=("wrong", "wrong")).status_code == 401
    assert client.get(path, auth=AUTH).status_code == 200


def test_upload_produces_downloadable_result_artifacts(client):
    response = client.post(
        "/api/analyze", auth=AUTH, files={"file": ("photo.png", png_bytes(), "image/png")}
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["result"]["image"] == {"width": 12, "height": 10}
    assert payload["result"]["status"] == "insufficient_animals"
    assert payload["result"]["completion"]["requirements_met"] is False
    assert payload["result"]["completion"]["accuracy_verified"] is False
    assert payload["result"]["measurements"]["right_eye_pairs"] == []
    assert payload["result"]["warnings"] == ["僅偵測到一隻動物，無法計算跨動物右眼距離。"]
    assert client.get("/api/results/" + payload["job_id"], auth=AUTH).json() == payload["result"]
    assert client.get(payload["artifacts"]["result_url"], auth=AUTH).json() == payload["result"]
    image = client.get(payload["artifacts"]["overlay_url"], auth=AUTH)
    assert image.status_code == 200 and image.headers["content-type"] == "image/png"
    csv = client.get(payload["artifacts"]["csv_url"], auth=AUTH)
    assert csv.status_code == 200 and "distance_px" in csv.text
    assert "attachment" in csv.headers["content-disposition"]
    assert client.get(payload["artifacts"]["csv_url"]).status_code == 401
    assert client.get("/health").json()["inference_initialized"] is True


def test_legacy_result_metadata_is_not_rewritten_by_api(settings):
    def legacy_analyzer(image, output_dir):
        result = fake_analyzer(image, output_dir)
        result.update(schema_version="1.0", status="ok")
        result.pop("completion")
        result.pop("warnings")
        return result

    with TestClient(create_app(analyzer=legacy_analyzer, settings=settings)) as client:
        response = client.post("/api/analyze/sample/555705", auth=AUTH)
        assert response.status_code == 200
        payload = response.json()
        saved = client.get(payload["artifacts"]["result_url"], auth=AUTH).json()
        assert saved == payload["result"]
        assert saved["schema_version"] == "1.0"
        assert saved["status"] == "ok"
        assert "completion" not in saved


def test_only_two_known_development_regressions_are_exposed(client):
    samples = client.get("/api/samples", auth=AUTH).json()["samples"]
    assert [sample["id"] for sample in samples] == ["555705", "333772"]
    for sample, expected_size in zip(samples, [(12, 10), (14, 11)]):
        assert sample["role"] == "known_development_regression"
        assert "非盲測" in sample["description"]
        response = client.get(sample["image_url"], auth=AUTH)
        assert response.status_code == 200
        with Image.open(io.BytesIO(response.content)) as image:
            assert image.size == expected_size
        result = client.post("/api/analyze/sample/" + sample["id"], auth=AUTH)
        assert result.status_code == 200
        assert result.json()["result"]["image"] == {
            "width": expected_size[0], "height": expected_size[1],
        }
    assert client.get("/api/samples/123456/image", auth=AUTH).status_code == 404
    assert client.post("/api/analyze/sample/123456", auth=AUTH).status_code == 404


@pytest.mark.parametrize(
    "filename,payload,mime,status",
    [
        ("not-image.txt", b"hello", "text/plain", 415),
        ("fake.png", b"not a real png", "image/png", 422),
        ("empty.png", b"", "image/png", 422),
    ],
)
def test_rejects_invalid_images(client, filename, payload, mime, status):
    response = client.post("/api/analyze", auth=AUTH, files={"file": (filename, payload, mime)})
    assert response.status_code == status
    assert client.get("/health").json()["inference_initialized"] is False


def test_limits_decoded_pixels_before_inference(settings):
    app = create_app(analyzer=fake_analyzer, settings=replace(settings, max_image_pixels=100))
    with TestClient(app) as client:
        response = client.post(
            "/api/analyze", auth=AUTH, files={"file": ("big.png", png_bytes((20, 20)), "image/png")}
        )
        assert response.status_code == 413
        assert app.state.inference_initialized is False


def test_limits_file_size_before_inference(settings):
    app = create_app(analyzer=fake_analyzer, settings=replace(settings, max_upload_bytes=20))
    with TestClient(app) as client:
        response = client.post(
            "/api/analyze", auth=AUTH, files={"file": ("big.png", png_bytes(), "image/png")}
        )
        assert response.status_code == 413
        assert app.state.inference_initialized is False


def test_limits_chunked_request_body_before_multipart_parsing(settings):
    app = create_app(analyzer=fake_analyzer, settings=replace(settings, max_upload_bytes=20))
    with TestClient(app) as client:
        response = client.post(
            "/api/analyze",
            auth=AUTH,
            content=iter([b"x" * 40000, b"x" * 40000]),
            headers={"Content-Type": "multipart/form-data; boundary=test"},
        )
        assert response.status_code == 413


def test_rejects_unknown_results_and_path_traversal(client):
    assert client.get("/api/results/" + str(uuid4()), auth=AUTH).status_code == 404
    assert client.get("/api/results/not-a-uuid/overlay.png", auth=AUTH).status_code == 422
    assert client.get("/static/api.py", auth=AUTH).status_code == 404
    assert client.get("/api/results/%2e%2e%2f%2e%2e/result.json", auth=AUTH).status_code in {
        404,
        422,
    }


def test_busy_request_is_rejected_while_health_remains_responsive(settings):
    entered = threading.Event()
    release = threading.Event()

    def blocking_analyzer(image, output_dir):
        entered.set()
        assert release.wait(5)
        return fake_analyzer(image, output_dir)

    app = create_app(analyzer=blocking_analyzer, settings=settings)
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(
            client.post,
            "/api/analyze",
            auth=AUTH,
            files={"file": ("one.png", png_bytes(), "image/png")},
        )
        assert entered.wait(3)
        try:
            second = client.post(
                "/api/analyze", auth=AUTH, files={"file": ("two.png", png_bytes(), "image/png")}
            )
            assert second.status_code == 429
            assert second.headers["retry-after"] == "5"
            assert client.get("/health").json()["busy"] is True
        finally:
            release.set()
        assert first.result(timeout=3).status_code == 200
        assert client.get("/health").json()["busy"] is False


@pytest.mark.parametrize(
    "error,expected_status",
    [(FileNotFoundError("private/path/model.pth"), 503),
     (ImportError("private dependency"), 503), (RuntimeError("private detail"), 500)],
)
def test_inference_failure_releases_lock_and_hides_internal_paths(settings, error, expected_status):
    def failing_analyzer(*args):
        raise error

    app = create_app(analyzer=failing_analyzer, settings=settings)
    with TestClient(app) as client:
        response = client.post(
            "/api/analyze", auth=AUTH, files={"file": ("image.png", png_bytes(), "image/png")}
        )
        assert response.status_code == expected_status
        assert "private" not in response.text
        assert client.get("/health").json()["busy"] is False


def test_openapi_describes_multipart_and_basic_auth(client):
    schema = client.get("/openapi.json", auth=AUTH).json()
    operation = schema["paths"]["/api/analyze"]["post"]
    assert "multipart/form-data" in operation["requestBody"]["content"]
    assert operation["security"] == [{"HTTPBasic": []}]


def test_project_root_environment_overrides_package_install_location(tmp_path, monkeypatch):
    root = tmp_path / "runtime-project"
    root.mkdir()
    monkeypatch.setenv("PROJECT_ROOT", str(root))
    monkeypatch.setenv("OUTPUT_DIR", "generated")
    monkeypatch.setenv("SAMPLE_DIR", "samples")
    config = Settings.from_env()
    assert config.output_dir == root / "generated"
    assert config.sample_dir == root / "samples"


def test_installed_package_uses_checkout_working_directory(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    (root / "data").mkdir(parents=True)
    (root / "configs").mkdir()
    monkeypatch.chdir(root)
    for name in ("PROJECT_ROOT", "OUTPUT_DIR", "SAMPLE_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        api_module,
        "__file__",
        str(tmp_path / "venv" / "Lib" / "site-packages" / "animal_metrology" / "api.py"),
    )
    config = Settings.from_env()
    assert config.sample_dir == root / "data" / "images"
    assert config.output_dir == root / "outputs"


def test_installed_package_without_checkout_falls_back_to_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("PROJECT_ROOT", "OUTPUT_DIR", "SAMPLE_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        api_module,
        "__file__",
        str(tmp_path / "venv" / "Lib" / "site-packages" / "animal_metrology" / "api.py"),
    )
    assert Settings.from_env().output_dir == tmp_path / "outputs"
