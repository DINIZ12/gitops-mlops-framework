"""One-shot job: the MLflow service user and its rights (idempotent).

Runs as the MLflow admin against a tracking server started with ``--app-name=basic-auth``:

1. waits for ``/health`` (at most ``MLFLOW_WAIT_SECONDS``, default 180);
2. creates the service user when it is missing, or sets its password to the configured one when
   a login with the configured password is refused;
3. gives it ``MANAGE`` on every experiment (active and deleted) and every registered model that
   exists, where its effective permission is not ``MANAGE`` already.

Environment: ``MLFLOW_TRACKING_URI``; ``MLFLOW_TRACKING_USERNAME`` / ``MLFLOW_TRACKING_PASSWORD``
(the admin; read by the MLflow client); ``MLFLOW_SERVICE_USER``, ``MLFLOW_SERVICE_PASSWORD``.
Passwords travel only in the environment and in JSON request bodies or basic-auth headers built
by the HTTP library, never in a URL or on a command line. Prints one JSON summary on stdout
(names and counts, no secret); exit code 0 on success.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Callable, Iterable
from typing import Any

MANAGE = "MANAGE"
MIN_PASSWORD_LENGTH = 12


def wait_for_health(base: str, deadline_s: float, get: Callable[..., Any]) -> None:
    deadline = time.monotonic() + deadline_s
    while True:
        try:
            if get(f"{base}/health", timeout=5).status_code == 200:
                return
        except Exception as exc:  # connection refused while the server starts
            last = exc
        else:
            last = None
        if time.monotonic() > deadline:
            raise RuntimeError(f"MLflow server {base} not healthy in time: {last}")
        time.sleep(2)


def service_login_ok(base: str, user: str, password: str, get: Callable[..., Any]) -> bool:
    """True when the server accepts ``user`` with ``password`` (GET users/current)."""
    res = get(f"{base}/api/2.0/mlflow/users/current", auth=(user, password), timeout=10)
    if res.status_code == 200:
        return True
    if res.status_code == 401:
        return False
    raise RuntimeError(f"users/current answered HTTP {res.status_code}")


def ensure_rights(
    auth_client: Any, user: str, resources: Iterable[tuple[str, str]]
) -> dict[str, int]:
    """Grant MANAGE where the effective permission differs; count per resource type."""
    counts: dict[str, int] = {}
    for resource_type, resource_id in resources:
        seen = counts.setdefault(f"{resource_type}_seen", 0)
        counts[f"{resource_type}_seen"] = seen + 1
        counts.setdefault(f"{resource_type}_granted", 0)
        current = auth_client.get_user_permission(user, resource_type, resource_id).permission
        if current != MANAGE:
            auth_client.grant_user_permission(user, resource_type, resource_id, MANAGE)
            counts[f"{resource_type}_granted"] += 1
    return counts


def existing_resources(client: Any) -> list[tuple[str, str]]:
    """Every experiment (also deleted ones) and every registered model of the server."""
    from mlflow.entities import ViewType

    out: list[tuple[str, str]] = []
    token = None
    while True:
        page = client.search_experiments(view_type=ViewType.ALL, max_results=1000, page_token=token)
        out += [("experiment", str(e.experiment_id)) for e in page]
        token = page.token
        if not token:
            break
    token = None
    while True:
        models = client.search_registered_models(max_results=1000, page_token=token)
        out += [("registered_model", m.name) for m in models]
        token = models.token
        if not token:
            break
    return out


def main() -> int:
    import requests
    from mlflow import MlflowClient
    from mlflow.exceptions import RestException
    from mlflow.server import get_app_client

    base = os.environ["MLFLOW_TRACKING_URI"].rstrip("/")
    user = os.environ.get("MLFLOW_SERVICE_USER") or "mlops-service"
    password = os.environ.get("MLFLOW_SERVICE_PASSWORD", "")
    if len(password) < MIN_PASSWORD_LENGTH:
        print(
            f"init-mlflow-users: MLFLOW_SERVICE_PASSWORD needs at least {MIN_PASSWORD_LENGTH} "
            "characters",
            file=sys.stderr,
        )
        return 2
    wait_for_health(base, float(os.environ.get("MLFLOW_WAIT_SECONDS", "180")), requests.get)
    auth = get_app_client("basic-auth", tracking_uri=base)
    summary: dict[str, Any] = {"service_user": user}
    try:
        existing = auth.get_user(user)
    except RestException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        existing = None
    if existing is None:
        auth.create_user(user, password)
        summary["user"] = "created"
    elif service_login_ok(base, user, password, requests.get):
        summary["user"] = "unchanged"
    else:
        auth.update_user_password(user, password)
        summary["user"] = "password_updated"
    if not service_login_ok(base, user, password, requests.get):
        print("init-mlflow-users: the service user cannot log in", file=sys.stderr)
        return 1
    if auth.get_user(user).is_admin:
        print("init-mlflow-users: the service user is an admin; refusing", file=sys.stderr)
        return 1
    counts = ensure_rights(auth, user, existing_resources(MlflowClient(base)))
    summary["rights"] = counts
    summary["changed"] = summary["user"] != "unchanged" or any(
        v for k, v in counts.items() if k.endswith("_granted")
    )
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
