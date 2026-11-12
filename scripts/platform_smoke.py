"""Host-side smoke test of the Compose platform.

Checks, in order: the MLflow server answers ``/health`` and ``/version``; a tiny run with one
text artefact is logged and the artefact is read back through the server's artefact proxy;
the artefact object is visible in the ``mlflow-artifacts`` bucket; the pipeline's
``DataStore`` does an S3 round trip (write, list, read back, delete) on the gateway.

Usage (from the repository root, core services up)::

    uv run python scripts/platform_smoke.py [--env-file compose/.env] [--json]

S3 credentials come from ``MLOPS_S3_ACCESS_KEY_ID`` / ``MLOPS_S3_SECRET_ACCESS_KEY`` if set,
else from ``S3_ACCESS_KEY_ID`` / ``S3_SECRET_ACCESS_KEY`` in the env file.
Exit code 0 only if every check passed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_BUCKET = "mlflow-artifacts"
EXPERIMENT = "platform-smoke"


def read_env_file(path: Path) -> dict[str, str]:
    """``KEY=VALUE`` lines of a dotenv file (comments and blank lines ignored)."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def resolve_settings(args: argparse.Namespace, env: dict[str, str]) -> dict[str, str]:
    """Endpoint, credentials and tracking URI from CLI > process env > env file."""
    s3_port = env.get("S3_HOST_PORT", "8333")
    mlflow_port = env.get("MLFLOW_HOST_PORT", "5000")
    return {
        "mlflow_uri": args.mlflow_uri
        or os.environ.get("MLFLOW_TRACKING_URI")
        or f"http://localhost:{mlflow_port}",
        "s3_endpoint": args.s3_endpoint
        or os.environ.get("MLOPS_S3_ENDPOINT_URL")
        or f"http://localhost:{s3_port}",
        "region": os.environ.get("MLOPS_S3_REGION") or env.get("S3_REGION", "us-east-1"),
        "key": os.environ.get("MLOPS_S3_ACCESS_KEY_ID") or env.get("S3_ACCESS_KEY_ID", ""),
        "secret": os.environ.get("MLOPS_S3_SECRET_ACCESS_KEY")
        or env.get("S3_SECRET_ACCESS_KEY", ""),
    }


# --------------------------------------------------------------------------- checks
def check_mlflow_http(cfg: dict[str, str]) -> dict[str, Any]:
    """``/health`` and ``/version`` of the tracking server."""
    import requests

    base = cfg["mlflow_uri"].rstrip("/")
    health = requests.get(f"{base}/health", timeout=10)
    health.raise_for_status()
    version = requests.get(f"{base}/version", timeout=10)
    version.raise_for_status()
    return {"uri": base, "health": health.text.strip(), "server_version": version.text.strip()}


def check_mlflow_run(cfg: dict[str, str]) -> dict[str, Any]:
    """Log a tiny run with one artefact and read the artefact back through the proxy."""
    import mlflow
    from mlflow.artifacts import download_artifacts

    mlflow.set_tracking_uri(cfg["mlflow_uri"])
    experiment = mlflow.set_experiment(EXPERIMENT)
    # Logged as a binary file: mlflow.log_text writes in text mode, i.e. CRLF on Windows.
    payload = f"platform smoke {uuid.uuid4().hex}\n".encode()
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "hello.txt"
        src.write_bytes(payload)
        with mlflow.start_run(run_name="platform-smoke") as run:
            mlflow.log_param("check", "platform_smoke")
            mlflow.log_metric("ok", 1.0)
            mlflow.log_artifact(str(src), "smoke")
        local = download_artifacts(
            run_id=run.info.run_id, artifact_path="smoke/hello.txt", dst_path=str(Path(tmp) / "dl")
        )
        read_back = Path(local).read_bytes()
    if read_back != payload:
        raise RuntimeError("artefact read back through the proxy differs from what was logged")
    return {
        "experiment_id": experiment.experiment_id,
        "run_id": run.info.run_id,
        "artifact_uri": run.info.artifact_uri,
        "artifact_bytes": len(payload),
    }


def _s3_client(cfg: dict[str, str]) -> Any:
    import boto3
    from botocore.config import Config

    return boto3.client(
        "s3",
        endpoint_url=cfg["s3_endpoint"],
        region_name=cfg["region"],
        aws_access_key_id=cfg["key"] or None,
        aws_secret_access_key=cfg["secret"] or None,
        config=Config(s3={"addressing_style": "path"}),
    )


def check_artifact_in_bucket(cfg: dict[str, str], run: dict[str, Any]) -> dict[str, Any]:
    """The run's artefact object exists in the ``mlflow-artifacts`` bucket."""
    client = _s3_client(cfg)
    prefix = f"{run['experiment_id']}/{run['run_id']}/"
    listing = client.list_objects_v2(Bucket=ARTIFACT_BUCKET, Prefix=prefix)
    keys = [o["Key"] for o in listing.get("Contents", [])]
    wanted = [k for k in keys if k.endswith("smoke/hello.txt")]
    if not wanted:
        raise RuntimeError(f"no smoke artefact under s3://{ARTIFACT_BUCKET}/{prefix}: {keys}")
    size = client.head_object(Bucket=ARTIFACT_BUCKET, Key=wanted[0])["ContentLength"]
    if size != run["artifact_bytes"]:
        raise RuntimeError(f"bucket object has {size} bytes, logged {run['artifact_bytes']}")
    return {"bucket": ARTIFACT_BUCKET, "key": wanted[0], "bytes": size}


def check_datastore(cfg: dict[str, str]) -> dict[str, Any]:
    """S3 round trip through ``mlops_framework``'s ``DataStore``."""
    from mlops_framework.common.config import STAGES, S3Buckets
    from mlops_framework.common.storage import DataStore

    buckets = S3Buckets()
    store = DataStore.s3(
        {s: buckets.for_stage(s) for s in STAGES},
        endpoint_url=cfg["s3_endpoint"],
        region=cfg["region"],
        key=cfg["key"] or None,
        secret=cfg["secret"] or None,
    )
    key = f"_smoke/host/{uuid.uuid4().hex}.json"
    obj = {"check": "platform_smoke", "nonce": uuid.uuid4().hex}
    store.write_json(obj, "reference", key)
    listed = key in store.list_keys("reference", "_smoke/host")
    read_back = store.read_json("reference", key)
    store.delete("reference", key)
    store.fs.invalidate_cache()
    gone = not store.exists("reference", key)
    if read_back != obj or not listed or not gone:
        raise RuntimeError(f"DataStore round trip failed: listed={listed} gone={gone}")
    return {"store": repr(store), "key": key, "listed": listed, "deleted": gone}


def run_checks(cfg: dict[str, str]) -> tuple[bool, dict[str, Any]]:
    """Run all checks in order; later checks needing an earlier result are skipped."""
    results: dict[str, Any] = {}
    ok = True

    def step(name: str, fn: Callable[[], dict[str, Any]]) -> dict[str, Any] | None:
        nonlocal ok
        start = time.perf_counter()
        try:
            out = fn()
        except Exception as exc:
            ok = False
            results[name] = {"status": "fail", "error": f"{type(exc).__name__}: {exc}"}
            return None
        results[name] = {"status": "pass", "seconds": round(time.perf_counter() - start, 2), **out}
        return out

    step("mlflow_http", lambda: check_mlflow_http(cfg))
    run = step("mlflow_run_artifact_proxy", lambda: check_mlflow_run(cfg))
    if run is not None:
        step("artifact_in_bucket", lambda: check_artifact_in_bucket(cfg, run))
    else:
        results["artifact_in_bucket"] = {"status": "skipped"}
        ok = False
    step("datastore_s3_roundtrip", lambda: check_datastore(cfg))
    return ok, results


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--env-file", type=Path, default=REPO_ROOT / "compose" / ".env")
    parser.add_argument("--mlflow-uri", default=None)
    parser.add_argument("--s3-endpoint", default=None)
    parser.add_argument("--json", action="store_true", help="print the JSON result only")
    args = parser.parse_args(argv)
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    # MLflow 3.17 clients download artefacts through presigned S3 URLs when the server
    # advertises multipart downloads; those URLs name http://seaweedfs:8333, which the host
    # cannot resolve. Force the plain proxied download (see docs/platform.md).
    os.environ.setdefault("MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD", "false")

    cfg = resolve_settings(args, read_env_file(args.env_file))
    ok, results = run_checks(cfg)
    if args.json:
        print(json.dumps({"ok": ok, "checks": results}, indent=2))
    else:
        for name, res in results.items():
            detail = {k: v for k, v in res.items() if k != "status"}
            print(f"{res['status'].upper():<7} {name}: {detail}")
        print("platform smoke:", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
