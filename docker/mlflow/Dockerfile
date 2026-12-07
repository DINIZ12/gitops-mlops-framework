# MLflow tracking server: mlflow + Postgres driver + boto3 (S3 artefact proxy).
# Build context: this directory. requirements.txt pins every package with hashes (generated from
# requirements.in; mlflow and the shared packages match uv.lock). Base image pinned by tag and digest.
FROM python:3.13.18-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1 \
    MLFLOW_DISABLE_AGENT_HINT=1

COPY requirements.txt /tmp/requirements.txt
RUN pip install --require-hashes --no-deps --requirement /tmp/requirements.txt \
    && rm /tmp/requirements.txt \
    && useradd --create-home --uid 10001 mlflow

COPY create_buckets.py /opt/mlops/create_buckets.py

USER mlflow
WORKDIR /home/mlflow
EXPOSE 5000

# The server command line lives in compose/docker-compose.yaml.
ENTRYPOINT ["mlflow"]
CMD ["server", "--host", "0.0.0.0", "--port", "5000"]
