"""Local HTTP interface for image-only inference.

The model service is imported only when an analysis is requested.  This keeps
health checks, API documentation, and unit tests independent of model weights.
"""

from __future__ import annotations

import io
import json
import logging
import os
import secrets
import threading
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from uuid import UUID, uuid4

import anyio
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from PIL import Image, UnidentifiedImageError

LOGGER = logging.getLogger(__name__)
STATIC_ROOT = Path(__file__).parent / "static"
SAMPLE_IDS = ("555705", "333772")
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
ALLOWED_MIME_TYPES = {"image/jpeg", "image/png", "image/webp"}
Analyzer = Callable[[Image.Image, Path], dict]


def _project_root() -> Path:
    """Find runtime data without assuming this module lives in a checkout."""
    configured = os.getenv("PROJECT_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    cwd = Path.cwd().resolve()
    if (cwd / "configs").is_dir() and (cwd / "data").is_dir():
        return cwd
    source_root = Path(__file__).resolve().parents[2]
    if (source_root / "pyproject.toml").is_file() and (
        source_root / "src" / "animal_metrology"
    ).is_dir():
        return source_root
    return cwd


def _configured_path(name: str, default: Path, project_root: Path) -> Path:
    path = Path(os.getenv(name, str(default))).expanduser()
    return (path if path.is_absolute() else project_root / path).resolve()


@dataclass(frozen=True)
class Settings:
    username: str = "demo"
    password: str = "change-me-local"
    output_dir: Path = field(default_factory=lambda: _project_root() / "outputs")
    sample_dir: Path = field(default_factory=lambda: _project_root() / "data" / "images")
    max_upload_bytes: int = 10 * 1024 * 1024
    max_image_pixels: int = 20_000_000

    @classmethod
    def from_env(cls) -> Settings:
        project_root = _project_root()
        return cls(
            username=os.getenv("APP_USERNAME", "demo"),
            password=os.getenv("APP_PASSWORD", "change-me-local"),
            output_dir=_configured_path("OUTPUT_DIR", project_root / "outputs", project_root),
            sample_dir=_configured_path(
                "SAMPLE_DIR", project_root / "data" / "images", project_root
            ),
            max_upload_bytes=int(float(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024),
            max_image_pixels=int(os.getenv("MAX_IMAGE_PIXELS", "20000000")),
        )

    def __post_init__(self) -> None:
        if not self.username or not self.password:
            raise ValueError("APP_USERNAME and APP_PASSWORD must not be empty")
        if self.max_upload_bytes < 1 or self.max_image_pixels < 1:
            raise ValueError("Upload and image limits must be positive")


class BodyLimitMiddleware:
    """Bound multipart request bodies before Starlette parses/spools them."""

    def __init__(self, app, max_bytes: int):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") not in {"POST", "PUT", "PATCH"}:
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers", []))
        if b"content-length" in headers:
            try:
                declared_length = int(headers[b"content-length"])
            except (ValueError, TypeError):
                await JSONResponse({"detail": "Invalid Content-Length"}, status_code=400)(
                    scope, receive, send
                )
                return
            if declared_length < 0:
                await JSONResponse({"detail": "Invalid Content-Length"}, status_code=400)(
                    scope, receive, send
                )
                return
            if declared_length > self.max_bytes:
                await JSONResponse(
                    {"detail": "Request exceeds the upload size limit"}, status_code=413
                )(scope, receive, send)
                return

        chunks = []
        total = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            total += len(chunk)
            if total > self.max_bytes:
                await JSONResponse(
                    {"detail": "Request exceeds the upload size limit"}, status_code=413
                )(scope, receive, send)
                return
            chunks.append(chunk)
            if not message.get("more_body", False):
                break
        body = b"".join(chunks)
        sent = False

        async def replay_receive():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        await self.app(scope, replay_receive, send)


def _decode_image(payload: bytes, max_pixels: int) -> Image.Image:
    if not payload:
        raise HTTPException(status_code=422, detail="The uploaded image is empty")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(payload)) as original:
                if original.format not in ALLOWED_FORMATS:
                    raise HTTPException(status_code=415, detail="Use a JPEG, PNG, or WebP image")
                if original.width * original.height > max_pixels:
                    raise HTTPException(
                        status_code=413, detail="Image dimensions exceed the pixel limit"
                    )
                if getattr(original, "n_frames", 1) != 1:
                    raise HTTPException(status_code=415, detail="Use a single-frame image")
                original.load()
                # Keep decoded source coordinates; no resize or EXIF rotation.
                return original.convert("RGB")
    except HTTPException:
        raise
    except (Image.DecompressionBombWarning, Image.DecompressionBombError) as exc:
        raise HTTPException(
            status_code=413, detail="Image dimensions exceed the pixel limit"
        ) from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=422, detail="The uploaded file is not a valid, decodable image"
        ) from exc


def create_app(analyzer: Analyzer | None = None, settings: Settings | None = None) -> FastAPI:
    config = settings or Settings.from_env()
    app = FastAPI(
        title="Animal Eye Metrology API",
        description="Automatic animal/eye segmentation and 2D pixel measurements. Input images do not include annotation prompts.",
        version="1.0.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    # Reserve multipart header overhead in addition to the file-size limit.
    app.add_middleware(BodyLimitMiddleware, max_bytes=config.max_upload_bytes + 64 * 1024)
    security = HTTPBasic()
    security_dependency = Depends(security)
    upload_declaration = File(...)
    inference_lock = threading.Lock()
    app.state.inference_lock = inference_lock
    app.state.inference_initialized = False
    app.state.settings = config
    runtime = {"analyzer": analyzer}
    job_root = config.output_dir.resolve() / "api_jobs"

    def authenticate(credentials: HTTPBasicCredentials = security_dependency) -> str:
        username_ok = secrets.compare_digest(
            credentials.username.encode("utf-8"), config.username.encode("utf-8")
        )
        password_ok = secrets.compare_digest(
            credentials.password.encode("utf-8"), config.password.encode("utf-8")
        )
        if not (username_ok and password_ok):
            raise HTTPException(
                status_code=401,
                detail="Incorrect username or password",
                headers={"WWW-Authenticate": "Basic"},
            )
        return credentials.username

    def sample_path(sample_id: str) -> Path:
        if sample_id not in SAMPLE_IDS:
            raise HTTPException(status_code=404, detail="Unknown development sample")
        path = config.sample_dir / f"{int(sample_id):012d}.jpg"
        if not path.is_file():
            raise HTTPException(
                status_code=404, detail="The development sample has not been prepared"
            )
        return path

    def result_path(job_id: UUID, filename: str) -> Path:
        # UUID validation and fixed filenames prevent arbitrary path access.
        path = job_root / str(job_id) / filename
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Result not found")
        return path

    async def analyze_payload(payload: bytes) -> dict:
        if len(payload) > config.max_upload_bytes:
            raise HTTPException(status_code=413, detail="Image file exceeds the upload size limit")
        image = await run_in_threadpool(_decode_image, payload, config.max_image_pixels)
        if not inference_lock.acquire(blocking=False):
            image.close()
            raise HTTPException(
                status_code=429,
                detail="Another image is being processed. Retry after it finishes.",
                headers={"Retry-After": "5"},
            )
        job_id = uuid4()
        directory = job_root / str(job_id)

        def execute() -> dict:
            try:
                if runtime["analyzer"] is None:
                    from .service import analyze_image

                    runtime["analyzer"] = analyze_image
                directory.mkdir(parents=True, exist_ok=False)
                result = runtime["analyzer"](image, directory)
                if not isinstance(result, dict):
                    raise TypeError("The analyzer must return a JSON-ready dictionary")
                encoded = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
                for filename in ("overlay.png", "measurements.csv"):
                    if not (directory / filename).is_file():
                        raise RuntimeError("The analyzer did not create a required artifact")
                (directory / "result.json").write_text(encoded, encoding="utf-8")
                app.state.inference_initialized = True
                return result
            finally:
                image.close()
                inference_lock.release()

        try:
            # Keep the lock until inference really exits, including disconnects.
            with anyio.CancelScope(shield=True):
                result = await run_in_threadpool(execute)
        except FileNotFoundError as exc:
            LOGGER.warning("Missing model asset: %s", exc)
            raise HTTPException(
                status_code=503,
                detail="Required model assets are missing. Run the documented model download step, then retry.",
            ) from exc
        except (ImportError, ModuleNotFoundError) as exc:
            LOGGER.exception("Inference dependency is unavailable")
            raise HTTPException(
                status_code=503,
                detail="An inference dependency is unavailable. Complete the documented installation steps.",
            ) from exc
        except Exception as exc:
            LOGGER.exception("Analysis failed for job %s", job_id)
            raise HTTPException(
                status_code=500,
                detail="Image analysis failed. Check the server log for this request.",
            ) from exc
        return {
            "job_id": str(job_id),
            "result": result,
            "artifacts": {
                "overlay_url": f"/api/results/{job_id}/overlay.png",
                "csv_url": f"/api/results/{job_id}/measurements.csv",
                "result_url": f"/api/results/{job_id}/result.json",
            },
        }

    @app.get("/health", tags=["Service"])
    def health() -> dict:
        return {
            "status": "ok",
            "busy": inference_lock.locked(),
            "inference_initialized": app.state.inference_initialized,
        }

    @app.get("/", include_in_schema=False)
    def index(_user: str = Depends(authenticate)):
        return FileResponse(STATIC_ROOT / "index.html")

    @app.get("/static/{filename}", include_in_schema=False)
    def static_file(filename: str, _user: str = Depends(authenticate)):
        if filename not in {"app.js", "style.css"}:
            raise HTTPException(status_code=404, detail="Not found")
        return FileResponse(STATIC_ROOT / filename)

    @app.get("/docs", include_in_schema=False)
    def docs(_user: str = Depends(authenticate)):
        return get_swagger_ui_html(openapi_url="/openapi.json", title="Animal Eye Metrology API")

    @app.get("/openapi.json", include_in_schema=False)
    def openapi(_user: str = Depends(authenticate)):
        return JSONResponse(app.openapi())

    @app.get("/api/samples", tags=["Samples"])
    def samples(_user: str = Depends(authenticate)) -> dict:
        return {
            "samples": [
                {
                    "id": sample_id,
                    "label": f"COCO {sample_id} · 兩隻貓",
                    "description": "已知開發回歸圖 · 非盲測",
                    "role": "known_development_regression",
                    "image_url": f"/api/samples/{sample_id}/image",
                }
                for sample_id in SAMPLE_IDS
            ],
            "limits": {
                "max_upload_bytes": config.max_upload_bytes,
                "max_image_pixels": config.max_image_pixels,
            },
        }

    @app.get("/api/samples/{sample_id}/image", tags=["Samples"])
    def sample_image(sample_id: str, _user: str = Depends(authenticate)):
        return FileResponse(sample_path(sample_id), media_type="image/jpeg")

    @app.post("/api/analyze", tags=["Analysis"], summary="Analyze an uploaded image")
    async def analyze(
        file: UploadFile = upload_declaration, _user: str = Depends(authenticate)
    ) -> dict:
        try:
            if file.content_type not in ALLOWED_MIME_TYPES:
                raise HTTPException(status_code=415, detail="Use a JPEG, PNG, or WebP image")
            payload = await file.read(config.max_upload_bytes + 1)
        finally:
            await file.close()
        return await analyze_payload(payload)

    @app.post(
        "/api/analyze/sample/{sample_id}",
        tags=["Analysis"],
        summary="Analyze a known development regression sample (not a blind test)",
    )
    async def analyze_sample(sample_id: str, _user: str = Depends(authenticate)) -> dict:
        path = sample_path(sample_id)
        if path.stat().st_size > config.max_upload_bytes:
            raise HTTPException(status_code=413, detail="Sample exceeds the upload size limit")
        return await analyze_payload(path.read_bytes())

    @app.get("/api/results/{job_id}", tags=["Results"])
    def result(job_id: UUID, _user: str = Depends(authenticate)) -> dict:
        return json.loads(result_path(job_id, "result.json").read_text(encoding="utf-8"))

    @app.get("/api/results/{job_id}/result.json", tags=["Results"])
    def download_result(job_id: UUID, _user: str = Depends(authenticate)):
        return FileResponse(
            result_path(job_id, "result.json"),
            media_type="application/json",
            filename="result.json",
        )

    @app.get("/api/results/{job_id}/overlay.png", tags=["Results"])
    def overlay(job_id: UUID, _user: str = Depends(authenticate)):
        return FileResponse(result_path(job_id, "overlay.png"), media_type="image/png")

    @app.get("/api/results/{job_id}/measurements.csv", tags=["Results"])
    def measurements_csv(job_id: UUID, _user: str = Depends(authenticate)):
        return FileResponse(
            result_path(job_id, "measurements.csv"),
            media_type="text/csv; charset=utf-8",
            filename="measurements.csv",
        )

    return app


app = create_app()
