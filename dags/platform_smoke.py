"""Platform smoke DAG: proves the Compose wiring from inside Airflow (no pipeline logic).

Tasks: reach the MLflow tracking server over HTTP; list the buckets through the S3
gateway using the ``mlops_s3`` connection; write, read back and delete a small object.
Only uses what the official Airflow image ships (Task SDK, Amazon provider, requests).
"""

from __future__ import annotations

import os

import pendulum
from airflow.sdk import dag, get_current_context, task

S3_CONN_ID = "mlops_s3"
EXPECTED_BUCKETS = (
    "raw",
    "validated",
    "quarantine",
    "features",
    "reference",
    "mlflow-artifacts",
    "dvc-store",
)
SMOKE_BUCKET = "reference"
SMOKE_PREFIX = "_smoke/airflow"


@dag(
    dag_id="platform_smoke",
    schedule=None,
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    tags=["platform", "smoke"],
    doc_md=__doc__,
)
def platform_smoke() -> None:
    """MLflow health, bucket listing and an S3 object round trip."""

    @task
    def mlflow_health() -> dict[str, str]:
        """GET /health and /version of the tracking server."""
        import requests

        base = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000").rstrip("/")
        health = requests.get(f"{base}/health", timeout=10)
        health.raise_for_status()
        version = requests.get(f"{base}/version", timeout=10)
        version.raise_for_status()
        result = {"uri": base, "health": health.text.strip(), "version": version.text.strip()}
        print(f"mlflow: {result}")
        return result

    @task
    def list_buckets() -> list[str]:
        """Bucket names seen through the S3 connection; fails if one is missing."""
        from airflow.providers.amazon.aws.hooks.s3 import S3Hook

        client = S3Hook(aws_conn_id=S3_CONN_ID).get_conn()
        names = sorted(b["Name"] for b in client.list_buckets().get("Buckets", []))
        print(f"buckets: {names}")
        missing = sorted(set(EXPECTED_BUCKETS) - set(names))
        if missing:
            raise RuntimeError(f"missing buckets: {missing}")
        return names

    @task
    def object_roundtrip(buckets: list[str]) -> dict[str, object]:
        """Write a small object, read it back, compare, then delete it."""
        from airflow.providers.amazon.aws.hooks.s3 import S3Hook

        if SMOKE_BUCKET not in buckets:
            raise RuntimeError(f"bucket {SMOKE_BUCKET!r} not available")
        run_id = str(get_current_context()["run_id"]).replace(":", "_").replace("+", "_")
        key = f"{SMOKE_PREFIX}/{run_id}.txt"
        payload = f"platform smoke {run_id}"
        hook = S3Hook(aws_conn_id=S3_CONN_ID)
        hook.load_string(payload, key=key, bucket_name=SMOKE_BUCKET, replace=True)
        read_back = hook.read_key(key=key, bucket_name=SMOKE_BUCKET)
        if read_back != payload:
            raise RuntimeError(f"read-back mismatch for s3://{SMOKE_BUCKET}/{key}")
        hook.delete_objects(bucket=SMOKE_BUCKET, keys=[key])
        result = {"bucket": SMOKE_BUCKET, "key": key, "bytes": len(payload.encode())}
        print(f"round trip ok: {result}")
        return result

    mlflow_health()
    object_roundtrip(list_buckets())


platform_smoke()
