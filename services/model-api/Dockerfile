# syntax=docker/dockerfile:1
# Model API image. Build context = repository root:
#   docker build -f services/model-api/Dockerfile -t model-api:dev .
# Installs the workspace member `model-api` and the root package `mlops-framework` (base
# dependencies only, no `pipeline` extra, no dev group) exactly as pinned in uv.lock.

ARG PYTHON_IMAGE=python:3.13.18-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.12.5@sha256:e85be844203885286c60ffad8a858d48afb6c5a5c237ca0e67f12e74b8f174b1

FROM ${UV_IMAGE} AS uv

# --------------------------------------------------------------------------- builder
FROM ${PYTHON_IMAGE} AS builder
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON=/usr/local/bin/python3.13 \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /src

# 1) third-party dependencies only (cached layer while the lock file is unchanged)
COPY pyproject.toml uv.lock .python-version README.md ./
COPY services/model-api/pyproject.toml services/model-api/pyproject.toml
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --package model-api --no-install-workspace --no-editable

# 2) the two workspace packages, installed as regular (non-editable) wheels
COPY src ./src
COPY services/model-api/src services/model-api/src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --package model-api --no-editable

# --------------------------------------------------------------------------- runtime
FROM ${PYTHON_IMAGE} AS runtime
# libgomp1: OpenMP runtime required by the LightGBM wheel (not part of the slim image).
# `apt-get upgrade` takes the Debian security fixes newer than the pinned base image; pip (and
# setuptools/wheel if present) is removed from the runtime image, uv built the environment.
RUN apt-get update \
    && apt-get upgrade -y \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && python -m pip uninstall --yes pip setuptools wheel \
    && groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --home-dir /app --no-create-home app \
    && mkdir -p /app/configs /app/logs \
    && chown app:app /app/logs

COPY --from=builder /app/.venv /app/.venv
COPY configs/serving.yaml /app/configs/serving.yaml

ARG GIT_COMMIT=unknown
ARG BUILD_DATE=unknown
ARG IMAGE_TAG=dev
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MLOPS_CONFIG_DIR=/app/configs \
    MODEL_SOURCE=mlflow \
    PREDICTION_LOG_SINK=stdout \
    PREDICTION_LOG_PATH=/app/logs/predictions.jsonl \
    WEB_CONCURRENCY=1 \
    OMP_NUM_THREADS=1 \
    MLFLOW_HTTP_REQUEST_MAX_RETRIES=2 \
    MLFLOW_HTTP_REQUEST_BACKOFF_FACTOR=1 \
    MLFLOW_HTTP_REQUEST_TIMEOUT=30 \
    PORT=8000 \
    GIT_COMMIT=${GIT_COMMIT} \
    BUILD_DATE=${BUILD_DATE} \
    IMAGE_TAG=${IMAGE_TAG}
LABEL org.opencontainers.image.title="model-api" \
      org.opencontainers.image.revision="${GIT_COMMIT}" \
      org.opencontainers.image.created="${BUILD_DATE}" \
      org.opencontainers.image.version="${IMAGE_TAG}"

WORKDIR /app
USER 10001:10001
EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen(f\"http://127.0.0.1:{os.environ.get('PORT', '8000')}/health\", timeout=2)"]

# uvicorn reads the worker count from $WEB_CONCURRENCY; `exec` keeps it as PID 1 for signals.
CMD ["sh", "-c", "exec uvicorn --factory model_api.app:create_app --host 0.0.0.0 --port \"${PORT}\" --no-access-log --timeout-graceful-shutdown 20"]
