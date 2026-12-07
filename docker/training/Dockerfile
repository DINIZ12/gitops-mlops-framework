# Versioned training/pipeline image: the root package with the `pipeline` extra, installed
# from uv.lock (--frozen). Build context = repository root:
#   docker build -f docker/training/Dockerfile -t mlops-training:0.2.0 \
#     --build-arg GIT_COMMIT=$(git rev-parse HEAD) .
FROM ghcr.io/astral-sh/uv:0.12.5@sha256:e85be844203885286c60ffad8a858d48afb6c5a5c237ca0e67f12e74b8f174b1 AS uv

FROM python:3.13.18-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7

# LightGBM needs the OpenMP runtime. `apt-get upgrade` takes the Debian security fixes that
# are newer than the pinned base image. pip (with setuptools and wheel, if the base ships
# them) is removed: uv installs everything, and pip's vendored libraries (msgpack, urllib3)
# are what the vulnerability scan flagged.
RUN apt-get update \
    && apt-get upgrade --yes \
    && apt-get install --yes --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && python -m pip uninstall --yes pip setuptools wheel

COPY --from=uv /uv /uvx /usr/local/bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON=/usr/local/bin/python3.13 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PYTHONUNBUFFERED=1 \
    MLFLOW_DISABLE_AGENT_HINT=1

WORKDIR /app

# 1) dependencies only (cached until uv.lock / pyproject change). The workspace member's
#    pyproject is needed for uv to read the lock; the member itself is not installed.
COPY pyproject.toml uv.lock README.md ./
COPY services/model-api/pyproject.toml services/model-api/pyproject.toml
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra pipeline --package mlops-framework --no-install-project

# 2) the project itself (editable, so lineage finds /app/uv.lock and /app/configs).
COPY src ./src
COPY configs ./configs
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra pipeline --package mlops-framework

ARG GIT_COMMIT=unknown
ARG VERSION=0.2.0
LABEL org.opencontainers.image.title="mlops-training" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${GIT_COMMIT}"
ENV MLOPS_GIT_COMMIT=${GIT_COMMIT} \
    PATH="/opt/venv/bin:${PATH}"

RUN useradd --create-home --uid 10001 mlops \
    && mkdir -p /app/data /app/reports \
    && chown mlops /app/data /app/reports
USER mlops

ENTRYPOINT ["mlops"]
CMD ["info"]
