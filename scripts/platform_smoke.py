"""Host-side smoke test of the Compose platform (MLflow with login).

Checks, in order: the MLflow server answers ``/health`` without a login and ``/version`` with
one; requests without a login (API and user interface) and with a wrong password are refused
(401); the service user logs a tiny run with one text artefact and reads the artefact back
through the server's artefact proxy; the artefact object is in the ``mlflow-artifacts`` bucket;
the service user is refused the administration calls ``users/create``, ``users/delete`` and
``users/update-admin`` (403; ``users/list`` is open to every logged-in user in MLflow 3.18.0,
so it is not one of them); the admin may create and delete a user and sees the service user
without admin rights; every platform bucket exists; the pipeline's ``DataStore`` does an S3
round trip (write, list, read back, delete); the model API (profile ``serving``) has loaded
its model (``/ready`` 200; skipped when the API is not running, unless ``--require-model-api``).

Usage (from the repository root, core services up)::

    uv run python scripts/platform_smoke.py [--env-file compose/.env] [--json] [--require-model-api]

S3 credentials come from ``MLOPS_S3_ACCESS_KEY_ID`` / ``MLOPS_S3_SECRET_ACCESS_KEY`` if set,
else from ``S3_ACCESS_KEY_ID`` / ``S3_SECRET_ACCESS_KEY`` in the env file. The MLflow logins
come from the env file (``MLFLOW_SERVICE_USER`` / ``MLFLOW_SERVICE_PASSWORD``,
``MLFLOW_ADMIN_USER`` / ``MLFLOW_ADMIN_PASSWORD``); the service login is handed to the MLflow
client through ``MLFLOW_TRACKING_USERNAME`` / ``MLFLOW_TRACKING_PASSWORD`` of this process
unless they are set already. No secret is printed. Exit code 0 only if every check passed.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import tempfile
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_BUCKET = "mlflow-artifacts"
EXPERIMENT = "platform-smoke"
#: Every bucket the Compose job ``create-buckets`` makes (docker-compose.yaml).
BUCKETS = (
    "raw",
    "validated",
    "quarantine",
    "features",
    "reference",
    "predictions",
    "monitoring",
    "mlflow-artifacts",
    "dvc-store",
)
USERS_LIST = "/api/2.0/mlflow/users/list"
USERS_CREATE = "/api/2.0/mlflow/users/create"
USERS_GET = "/api/2.0/mlflow/users/get"
USERS_UPDATE_ADMIN = "/api/2.0/mlflow/users/update-admin"
USERS_DELETE = "/api/2.0/mlflow/users/delete"
EXPERIMENTS_SEARCH = "/api/2.0/mlflow/experiments/search"


def _load_compose_env() -> ModuleType:
    path = Path(__file__).resolve().parent / "compose_env.py"
    spec = importlib.util.spec_from_file_location("_compose_env", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


compose_env = _load_compose_env()


def read_env_file(path: Path) -> dict[str, str]:
    """Values of a Compose env file (``scripts/compose_env.py`` rules); ``{}`` if missing."""
    return compose_env.read_env_file(path)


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
        "api_url": getattr(args, "api_url", None)
        or f"http://127.0.0.1:{env.get('MODEL_API_HOST_PORT', '8000')}",
        "service_user": env.get("MLFLOW_SERVICE_USER") or "mlops-service",
        "service_password": env.get("MLFLOW_SERVICE_PASSWORD", ""),
        "admin_user": env.get("MLFLOW_ADMIN_USER") or "admin",
        "admin_password": env.get("MLFLOW_ADMIN_PASSWORD", ""),
    }


# --------------------------------------------------------------------------- checks
def _service(cfg: dict[str, str]) -> tuple[str, str]:
    return cfg["service_user"], cfg["service_password"]


def _admin(cfg: dict[str, str]) -> tuple[str, str]:
    return cfg["admin_user"], cfg["admin_password"]


def expect_status(response: Any, wanted: int, what: str) -> int:
    """Raise unless ``response`` has status ``wanted``; return it."""
    if response.status_code != wanted:
        raise RuntimeError(f"{what}: HTTP {response.status_code}, expected {wanted}")
    return response.status_code


def check_mlflow_http(cfg: dict[str, str]) -> dict[str, Any]:
    """``/health`` without a login, ``/version`` with the service login."""
    import requests

    base = cfg["mlflow_uri"].rstrip("/")
    health = requests.get(f"{base}/health", timeout=10)
    expect_status(health, 200, "GET /health without login")
    version = requests.get(f"{base}/version", auth=_service(cfg), timeout=10)
    expect_status(version, 200, "GET /version as service user")
    return {"uri": base, "health": health.text.strip(), "server_version": version.text.strip()}


def check_login_required(cfg: dict[str, str]) -> dict[str, Any]:
    """No anonymous access to the API or the UI; a wrong password is refused."""
    import requests

    base = cfg["mlflow_uri"].rstrip("/")
    params = {"max_results": 1}
    out = {
        "api_without_login": expect_status(
            requests.get(f"{base}{EXPERIMENTS_SEARCH}", params=params, timeout=10),
            401,
            "API without login",
        ),
        "ui_without_login": expect_status(
            requests.get(f"{base}/", timeout=10), 401, "user interface without login"
        ),
        "api_wrong_password": expect_status(
            requests.get(
                f"{base}{EXPERIMENTS_SEARCH}",
                params=params,
                auth=(cfg["service_user"], cfg["service_password"] + "-wrong"),
                timeout=10,
            ),
            401,
            "API with a wrong password",
        ),
        "ui_with_login": expect_status(
            requests.get(f"{base}/", auth=_service(cfg), timeout=10),
            200,
            "user interface with the service login",
        ),
    }
    return out


def check_service_not_admin(cfg: dict[str, str]) -> dict[str, Any]:
    """The service user is refused the administration calls (403)."""
    import uuid as _uuid

    import requests

    base = cfg["mlflow_uri"].rstrip("/")
    auth = _service(cfg)
    probe_user = f"smoke-{_uuid.uuid4().hex[:8]}"
    created = requests.post(
        f"{base}{USERS_CREATE}",
        json={"username": probe_user, "password": _uuid.uuid4().hex},
        auth=auth,
        timeout=10,
    )
    promoted = requests.patch(
        f"{base}{USERS_UPDATE_ADMIN}",
        json={"username": cfg["service_user"], "is_admin": True},
        auth=auth,
        timeout=10,
    )
    deleted = requests.delete(  # a user that does not exist: nothing to lose if it passed
        f"{base}{USERS_DELETE}", json={"username": probe_user}, auth=auth, timeout=10
    )
    if created.status_code == 200:  # never expected; do not leave the user behind
        requests.delete(
            f"{base}{USERS_DELETE}", json={"username": probe_user}, auth=_admin(cfg), timeout=10
        )
    return {
        "users_delete": expect_status(deleted, 403, "users/delete as service user"),
        "users_create": expect_status(created, 403, "users/create as service user"),
        "users_update_admin": expect_status(promoted, 403, "users/update-admin as service user"),
    }


def check_admin(cfg: dict[str, str]) -> dict[str, Any]:
    """The admin may create and delete a user; the service user exists and is not an admin."""
    import uuid as _uuid

    import requests

    base = cfg["mlflow_uri"].rstrip("/")
    listed = requests.get(f"{base}{USERS_LIST}", auth=_admin(cfg), timeout=10)
    expect_status(listed, 200, "users/list as admin")
    got = requests.get(
        f"{base}{USERS_GET}", params={"username": cfg["service_user"]}, auth=_admin(cfg), timeout=10
    )
    expect_status(got, 200, "users/get of the service user as admin")
    user = got.json()["user"]
    if user.get("is_admin"):
        raise RuntimeError("the service user has admin rights")
    names = sorted(u["username"] for u in listed.json().get("users", []))
    probe_user = f"smoke-{_uuid.uuid4().hex[:8]}"
    created = requests.post(
        f"{base}{USERS_CREATE}",
        json={"username": probe_user, "password": _uuid.uuid4().hex},
        auth=_admin(cfg),
        timeout=10,
    )
    expect_status(created, 200, "users/create as admin")
    deleted = requests.delete(
        f"{base}{USERS_DELETE}", json={"username": probe_user}, auth=_admin(cfg), timeout=10
    )
    expect_status(deleted, 200, "users/delete as admin")
    return {
        "users": names,
        "service_user_is_admin": bool(user.get("is_admin")),
        "admin_create_user": created.status_code,
        "admin_delete_user": deleted.status_code,
    }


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


def check_buckets(cfg: dict[str, str]) -> dict[str, Any]:
    """Every platform bucket exists on the gateway."""
    names = sorted(b["Name"] for b in _s3_client(cfg).list_buckets().get("Buckets", []))
    missing = sorted(set(BUCKETS) - set(names))
    if missing:
        raise RuntimeError(f"missing buckets: {missing}")
    return {"buckets": names}


def check_model_api(cfg: dict[str, str], required: bool) -> dict[str, Any]:
    """``/ready`` of the model API is 200 (model loaded); skipped when it is not running."""
    import requests

    base = cfg["api_url"].rstrip("/")
    try:
        ready = requests.get(f"{base}/ready", timeout=10)
    except requests.ConnectionError:
        if required:
            raise
        return {"skipped": f"model API not reachable at {base}"}
    expect_status(ready, 200, "model API /ready")
    return {"url": base, "ready": ready.json()}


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


def run_checks(cfg: dict[str, str], require_api: bool = False) -> tuple[bool, dict[str, Any]]:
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
        status = "skipped" if "skipped" in out else "pass"
        results[name] = {"status": status, "seconds": round(time.perf_counter() - start, 2), **out}
        return out

    step("mlflow_http", lambda: check_mlflow_http(cfg))
    step("login_required", lambda: check_login_required(cfg))
    run = step("mlflow_run_artifact_proxy", lambda: check_mlflow_run(cfg))
    if run is not None:
        step("artifact_in_bucket", lambda: check_artifact_in_bucket(cfg, run))
    else:
        results["artifact_in_bucket"] = {"status": "skipped"}
        ok = False
    step("service_user_not_admin", lambda: check_service_not_admin(cfg))
    step("admin_user", lambda: check_admin(cfg))
    step("buckets", lambda: check_buckets(cfg))
    step("datastore_s3_roundtrip", lambda: check_datastore(cfg))
    step("model_api_ready", lambda: check_model_api(cfg, require_api))
    return ok, results


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--env-file", type=Path, default=REPO_ROOT / "compose" / ".env")
    parser.add_argument("--mlflow-uri", default=None)
    parser.add_argument("--s3-endpoint", default=None)
    parser.add_argument("--api-url", default=None, help="model API (default from the env file)")
    parser.add_argument(
        "--require-model-api", action="store_true", help="fail when the model API is not running"
    )
    parser.add_argument("--json", action="store_true", help="print the JSON result only")
    args = parser.parse_args(argv)
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    # MLflow 3.17 clients download artefacts through presigned S3 URLs when the server
    # advertises multipart downloads; those URLs name http://seaweedfs:8333, which the host
    # cannot resolve. Force the plain proxied download (see docs/platform.md).
    os.environ.setdefault("MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD", "false")
    # MLflow prints "View run ..." (with an emoji) on stdout when a run ends on an HTTP server;
    # with stdout piped on Windows that raised UnicodeEncodeError (docs/issues/platform.md).
    os.environ.setdefault("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", "true")

    cfg = resolve_settings(args, read_env_file(args.env_file))
    missing = [k for k in ("service_password", "admin_password") if not cfg[k]]
    if missing:
        print(
            "platform smoke: MLFLOW_SERVICE_PASSWORD and MLFLOW_ADMIN_PASSWORD must be set in "
            f"{args.env_file}",
            file=sys.stderr,
        )
        return 2
    # The MLflow client reads the login from its own variables; an existing value wins.
    os.environ.setdefault("MLFLOW_TRACKING_USERNAME", cfg["service_user"])
    os.environ.setdefault("MLFLOW_TRACKING_PASSWORD", cfg["service_password"])
    ok, results = run_checks(cfg, args.require_model_api)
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
