FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    SAM2_BUILD_CUDA=0 \
    PROJECT_ROOT=/app \
    MODEL_DIR=/app/models \
    OUTPUT_DIR=/app/outputs \
    SAMPLE_DIR=/app/data/images \
    DEVICE=cpu

WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends git libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml ./
RUN python -m pip install --no-cache-dir --upgrade pip setuptools wheel \
    && python -m pip install --no-cache-dir torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install --no-cache-dir --no-build-isolation -r requirements.txt

COPY src ./src
COPY data ./data
COPY configs ./configs
COPY scripts ./scripts
RUN python -m pip install --no-cache-dir --no-deps . \
    && python -m pip check \
    && useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/models /app/outputs \
    && chown -R appuser:appuser /app/outputs

USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"
CMD ["python", "-m", "uvicorn", "animal_metrology.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
