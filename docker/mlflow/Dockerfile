# MLflow tracking server: mlflow with the "auth" extra (basic-auth app) + Postgres driver + boto3
# (S3 artefact proxy).
# Build context: this directory. requirements.txt pins every package with hashes (generated from
# requirements.in; mlflow and the shared packages match uv.lock). Base image pinned by tag and digest.
FROM python:3.13.18-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1 \
    MLFLOW_DISABLE_AGENT_HINT=1

COPY requirements.txt /tmp/requirements.txt
# `apt-get upgrade` takes the Debian security fixes newer than the pinned base image. pip is
# used once to install the hashed requirements and then removed (with setuptools and wheel, if
# the base ships them): its vendored libraries are what the vulnerability scan flags.
RUN apt-get update \
    && apt-get upgrade --yes \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --require-hashes --no-deps --requirement /tmp/requirements.txt \
    && python -m pip uninstall --yes pip setuptools wheel \
    && rm /tmp/requirements.txt \
    && useradd --create-home --uid 10001 mlflow

COPY create_buckets.py start_mlflow.py init_mlflow_users.py /opt/mlops/

USER mlflow
WORKDIR /home/mlflow
EXPOSE 5000

# Two start paths. Compose: entrypoint `python /opt/mlops/start_mlflow.py server ...`, which builds
# the backend-store address (and the basic-auth configuration) from separate environment values,
# so no secret is on a command line. The kind manifests (deploy/core) still use this default
# entrypoint with `server --backend-store-uri=...` arguments.
ENTRYPOINT ["mlflow"]
CMD ["server", "--host", "0.0.0.0", "--port", "5000"]
