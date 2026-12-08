"""Service health of the model API for the monitoring DAG (M3 brief 3.8, D30 point 3).

Reads ``/ready`` and ``/version`` of the model API (standard-library HTTP, short time-outs) and
the ``@champion`` version of the registry. Result::

    {status: ok | not_ready | unreachable | version_mismatch | no_champion,
     ready, served_version, champion_version, ...}

Every such status is an expected result (the command ends with exit code 0); only a failing
registry lookup is an error. Status order: ``unreachable`` (``/ready`` gives no HTTP answer),
``not_ready`` (``/ready`` answers, but not 200), ``no_champion``, ``version_mismatch``
(served version differs from the champion), ``ok``. Gauges go to the Pushgateway job
``mlops_monitoring_health``; a failed push is a line in ``warnings``, never an error.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from mlops_framework.common.logging import get_logger

log = get_logger(__name__)

HEALTH_JOB = "mlops_monitoring_health"
STATUSES = ("ok", "not_ready", "unreachable", "version_mismatch", "no_champion")

#: ``fetch(url, timeout) -> (http status, parsed JSON body or None)``; raises ``OSError`` (or
#: a subclass such as ``urllib.error.URLError``) when there is no HTTP answer.
Fetch = Callable[[str, float], tuple[int, Any]]


def http_get_json(url: str, timeout: float) -> tuple[int, Any]:
    """GET ``url``; the HTTP status and the JSON body (``None`` if it is not JSON).

    An HTTP error status is an answer (returned); a connection error or time-out raises.
    """
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status, raw = response.status, response.read()
    except urllib.error.HTTPError as exc:
        status, raw = exc.code, exc.read()
    try:
        body = json.loads(raw.decode("utf-8")) if raw else None
    except (UnicodeDecodeError, json.JSONDecodeError):
        body = None
    return status, body


def _served_version(body: Any) -> str | None:
    model = body.get("model") if isinstance(body, dict) else None
    version = model.get("version") if isinstance(model, dict) else None
    return None if version in (None, "") else str(version)


def check_health(
    base_url: str,
    champion_version: str | None,
    *,
    timeout: float,
    fetch: Fetch = http_get_json,
    now: datetime | None = None,
) -> dict[str, Any]:
    """The health document (pure apart from the two requests made through ``fetch``)."""
    base = base_url.rstrip("/")
    ready_status: int | None = None
    error: str | None = None
    served: str | None = None
    try:
        ready_status, ready_body = fetch(f"{base}/ready", timeout)
        served = _served_version(ready_body)
    except OSError as exc:
        error = f"/ready: {type(exc).__name__}: {exc}"
    version_status: int | None = None
    if ready_status is not None:
        try:
            version_status, version_body = fetch(f"{base}/version", timeout)
            served = _served_version(version_body) or served
        except OSError as exc:
            error = f"/version: {type(exc).__name__}: {exc}"
    ready = ready_status == 200
    if ready_status is None:
        status = "unreachable"
    elif not ready:
        status = "not_ready"
    elif champion_version is None:
        status = "no_champion"
    elif served != str(champion_version):
        status = "version_mismatch"
    else:
        status = "ok"
    return {
        "status": status,
        "ready": ready,
        "served_version": served,
        "champion_version": None if champion_version is None else str(champion_version),
        "model_api_url": base,
        "ready_http_status": ready_status,
        "version_http_status": version_status,
        "error": error,
        "checked_at": (now or datetime.now(UTC)).isoformat(),
    }


def health_registry(report: dict[str, Any]) -> Any:
    """Collector registry with the health gauges of ``report``."""
    from prometheus_client import CollectorRegistry, Gauge

    registry = CollectorRegistry()
    Gauge(
        "mlops_service_ready", "1 when /ready of the model API answers 200", registry=registry
    ).set(1.0 if report["ready"] else 0.0)
    Gauge(
        "mlops_service_health_ok",
        "1 when the API is ready and serves the champion version",
        registry=registry,
    ).set(1.0 if report["status"] == "ok" else 0.0)
    state = Gauge(
        "mlops_service_health_status",
        "1 for the status of the last health check, 0 for the others",
        ["status"],
        registry=registry,
    )
    for name in STATUSES:
        state.labels(status=name).set(1.0 if report["status"] == name else 0.0)
    for name, key, doc in (
        ("mlops_service_served_version", "served_version", "Model version the API serves"),
        ("mlops_service_champion_version", "champion_version", "Version holding @champion"),
    ):
        gauge = Gauge(name, doc, registry=registry)
        try:
            gauge.set(float(report[key]))
        except (TypeError, ValueError):
            registry.unregister(gauge)
    Gauge(
        "mlops_service_health_last_run_timestamp_seconds",
        "Time of the last health check (Unix seconds)",
        registry=registry,
    ).set(datetime.fromisoformat(report["checked_at"]).timestamp())
    return registry


def run_health(
    *, settings: Any = None, fetch: Fetch = http_get_json, push_fn: Any = None
) -> dict[str, Any]:
    """Champion from the registry, the two requests, the gauges; the result document."""
    from mlops_framework.common.config import Settings
    from mlops_framework.common.mlflow_env import prepare_mlflow_client_env
    from mlops_framework.monitoring.metrics import push
    from mlops_framework.monitoring.runs import champion_version

    settings = settings or Settings()
    prepare_mlflow_client_env()
    import mlflow

    mlflow.set_tracking_uri(settings.base.mlflow.tracking_uri)
    champion = champion_version(settings)
    cfg = settings.monitoring.health
    report = check_health(
        cfg.model_api_url,
        None if champion is None else str(champion.version),
        timeout=cfg.timeout_seconds,
        fetch=fetch,
    )
    pushed = push(
        settings.monitoring.pushgateway.url, HEALTH_JOB, health_registry(report), push_fn=push_fn
    )
    report["pushgateway"] = pushed
    report["warnings"] = (
        [f"Pushgateway push failed: {pushed['reason']}"]
        if not pushed["pushed"] and settings.monitoring.pushgateway.url
        else []
    )
    log.info("model API health: %s", report["status"])
    return report
