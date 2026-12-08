"""Prometheus Pushgateway metrics of the monitoring runs (M3 brief 3.4).

Jobs ``mlops_monitoring_drift`` and ``mlops_monitoring_performance``; every metric is a gauge
whose name starts with ``mlops_``. A gauge without a value in the report (e.g. no score
because the window was empty) is not pushed. A push replaces every metric of its job on the
gateway. A failed push is reported (``pushed: false`` with the reason) and never raises.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Any

from mlops_framework.common.logging import get_logger

log = get_logger(__name__)

DRIFT_JOB = "mlops_monitoring_drift"
PERFORMANCE_JOB = "mlops_monitoring_performance"

#: ``push(gateway_url, job=..., registry=...)``; prometheus_client.push_to_gateway by default.
PushFunction = Callable[..., Any]


def _timestamp(report: dict[str, Any]) -> float:
    return datetime.fromisoformat(report["generated_at"]).timestamp()


def drift_registry(report: dict[str, Any]) -> Any:
    """Collector registry with the drift gauges of ``report``."""
    from prometheus_client import CollectorRegistry, Gauge

    registry = CollectorRegistry()
    score = Gauge(
        "mlops_drift_score", "Drift score of a monitored feature", ["feature"], registry=registry
    )
    drifted = Gauge(
        "mlops_drift_feature_drifted",
        "1 when the feature's score is at least the threshold",
        ["feature"],
        registry=registry,
    )
    for row in report.get("features") or []:
        if row.get("score") is not None:
            score.labels(feature=row["name"]).set(float(row["score"]))
        drifted.labels(feature=row["name"]).set(1.0 if row.get("drifted") else 0.0)
    Gauge(
        "mlops_drift_significant",
        "1 when a feature is drifted in consecutive daily runs",
        registry=registry,
    ).set(1.0 if report.get("significant_drift") else 0.0)
    Gauge("mlops_drift_window_rows", "Live requests in the drift window", registry=registry).set(
        float(report["window"]["rows"])
    )
    Gauge(
        "mlops_drift_last_run_timestamp_seconds",
        "Time of the last drift run (Unix seconds)",
        registry=registry,
    ).set(_timestamp(report))
    return registry


def performance_registry(report: dict[str, Any]) -> Any:
    """Collector registry with the performance gauges of ``report``."""
    from prometheus_client import CollectorRegistry, Gauge

    registry = CollectorRegistry()
    online = report.get("online") or {}
    values = {
        "mlops_performance_champion_mae": ("Champion MAE on the month", report["champion_mae"]),
        "mlops_performance_reference_mae": ("Champion reference MAE", report["reference_mae"]),
        "mlops_performance_ratio": ("Champion MAE / reference MAE", report["ratio"]),
        "mlops_performance_condition": (
            "1 when the performance condition of Eq. (12) holds",
            1.0 if report.get("performance_condition") else 0.0,
        ),
        "mlops_online_mae": ("MAE of the served predictions", online.get("mae")),
        "mlops_online_matched_rows": ("Logged predictions joined to labels", online.get("matched")),
        "mlops_performance_last_run_timestamp_seconds": (
            "Time of the last performance run (Unix seconds)",
            _timestamp(report),
        ),
    }
    for name, (doc, value) in values.items():
        gauge = Gauge(name, doc, registry=registry)
        if value is not None:
            gauge.set(float(value))
        else:
            registry.unregister(gauge)
    return registry


def push(
    url: str | None, job: str, registry: Any, *, push_fn: PushFunction | None = None
) -> dict[str, Any]:
    """Push ``registry`` as ``job``; returns ``{pushed, job, reason}`` and never raises."""
    if not url:
        return {"pushed": False, "job": job, "reason": "no Pushgateway URL configured"}
    if push_fn is None:
        from prometheus_client import push_to_gateway

        push_fn = push_to_gateway
    try:
        push_fn(url, job=job, registry=registry)
    except Exception as exc:  # network, HTTP or DNS errors: report, do not fail the run
        reason = f"{type(exc).__name__}: {exc}"
        log.warning("Pushgateway push of %s failed: %s", job, reason)
        return {"pushed": False, "job": job, "reason": reason}
    return {"pushed": True, "job": job, "reason": None}
