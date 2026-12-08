"""Promotion metrics for the Prometheus Pushgateway, job ``mlops_promotion`` (M3 brief 3.4).

Pushed with the helper of the monitoring component, but by metric name (``pushadd``, HTTP
POST): a push replaces only the metrics it carries, so the time of the last failure survives
a later success and the rollout metrics of ``wait-rollout`` survive the result metrics of
``finalize``. No push without a configured Pushgateway; a failed push is a warning in the
result document, never an error.

| Metric | Labels | Pushed by |
|---|---|---|
| ``mlops_promotion_last_run_timestamp_seconds`` | - | finalize, revert, wait-merge (not merged) |
| ``mlops_promotion_last_result`` | ``result`` | same; 1 for the result, 0 for the others |
| ``mlops_promotion_last_version`` | - | same, when the version is known |
| ``mlops_promotion_last_failure_timestamp_seconds`` | - | revert, wait-merge (not merged) |
| ``mlops_promotion_rollout_seconds`` | - | wait-rollout ``--merged-at``: merge to end |
| ``mlops_promotion_canary_share`` | ``step``, ``set_weight`` | wait-rollout: realised share |
| ``mlops_promotion_rollout_timestamp_seconds`` | ``result`` | wait-rollout: end of the watch |
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any

JOB = "mlops_promotion"
RESULTS = ("promoted", "reverted", "not_merged")
FAILURES = frozenset({"reverted", "not_merged"})


def push_function() -> Any:
    """``pushadd_to_gateway`` (replace by metric name); tests replace this."""
    from prometheus_client import pushadd_to_gateway

    return pushadd_to_gateway


def result_registry(result: str, version: int | None, now: float | None = None) -> Any:
    """Gauges of a finished promotion step (``promoted``, ``reverted`` or ``not_merged``)."""
    from prometheus_client import CollectorRegistry, Gauge

    if result not in RESULTS:
        raise ValueError(f"unknown promotion result {result!r}")
    stamp = time.time() if now is None else now
    registry = CollectorRegistry()
    Gauge(
        "mlops_promotion_last_run_timestamp_seconds",
        "Time of the last promotion step (Unix seconds)",
        registry=registry,
    ).set(stamp)
    last = Gauge(
        "mlops_promotion_last_result",
        "1 for the result of the last promotion step, 0 for the other results",
        ["result"],
        registry=registry,
    )
    for name in RESULTS:
        last.labels(result=name).set(1.0 if name == result else 0.0)
    if version is not None:
        Gauge(
            "mlops_promotion_last_version",
            "Model version of the last promotion step",
            registry=registry,
        ).set(float(version))
    if result in FAILURES:
        Gauge(
            "mlops_promotion_last_failure_timestamp_seconds",
            "Time of the last revert or unmerged promotion (Unix seconds)",
            registry=registry,
        ).set(stamp)
    return registry


def rollout_registry(
    result: str,
    steps: Sequence[Mapping[str, Any]],
    rollout_seconds: float | None,
    now: float | None = None,
) -> Any:
    """Gauges of a finished rollout watch: realised shares and merge-to-end seconds."""
    from prometheus_client import CollectorRegistry, Gauge

    registry = CollectorRegistry()
    share = Gauge(
        "mlops_promotion_canary_share",
        "Realised share of new-version pods at a canary step",
        ["step", "set_weight"],
        registry=registry,
    )
    for step in steps:
        if step.get("reached") and step.get("share") is not None:
            share.labels(step=str(step["step_index"]), set_weight=str(step["set_weight"])).set(
                float(step["share"])
            )
    if rollout_seconds is not None:
        Gauge(
            "mlops_promotion_rollout_seconds",
            "Seconds from the merge of the promotion pull request to the end of the rollout",
            registry=registry,
        ).set(float(rollout_seconds))
    Gauge(
        "mlops_promotion_rollout_timestamp_seconds",
        "End of the last rollout watch (Unix seconds), by its result",
        ["result"],
        registry=registry,
    ).labels(result=result).set(time.time() if now is None else now)
    return registry


def push_metrics(url: str | None, registry: Any) -> dict[str, Any]:
    """Push by metric name; returns ``{pushed, job, reason}`` and never raises."""
    from mlops_framework.monitoring.metrics import push

    return push(url, JOB, registry, push_fn=push_function() if url else None)


def attach(document: dict[str, Any], outcome: dict[str, Any]) -> dict[str, Any]:
    """Add the push outcome to a result document; a failed push becomes a warning."""
    document["pushgateway"] = outcome
    if not outcome.get("pushed") and outcome.get("reason") != "no Pushgateway URL configured":
        document.setdefault("warnings", []).append(
            f"Pushgateway push of {outcome.get('job')} failed: {outcome.get('reason')}"
        )
    return document
