# MLflow tracking server: mlflow + Postgres driver + boto3 (S3 artefact proxy).
# Build context: this directory. Versions are pinned in requirements.txt (same mlflow as uv.lock).
FROM python:3.13.18-slim

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1 \
    MLFLOW_DISABLE_AGENT_HINT=1

COPY requirements.txt /tmp/requirements.txt
RUN pip install --requirement /tmp/requirements.txt \
    && rm /tmp/requirements.txt \
    && useradd --create-home --uid 10001 mlflow

COPY create_buckets.py /opt/mlops/create_buckets.py

USER mlflow
WORKDIR /home/mlflow
EXPOSE 5000

# The server command line lives in compose/docker-compose.yaml.
ENTRYPOINT ["mlflow"]
CMD ["server", "--host", "0.0.0.0", "--port", "5000"]
