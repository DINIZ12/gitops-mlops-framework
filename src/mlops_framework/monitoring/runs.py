"""Monitoring runs: champion lookup, computation, cost, MLflow run, Pushgateway, stored report.

Each drift or performance run is logged as an MLflow run in the experiment
``tracking.experiment_name`` of ``configs/monitoring.yaml``, with its scores or errors as
metrics, the report as artefact and the cost of the computation (CPU time, peak memory,
estimated energy) measured with the training component's
:class:`~mlops_framework.training.cost.CostTracker` (requirement PR12). The stored report and
the command's stdout carry the same document, including ``tracking`` (run id), ``cost`` and
``pushgateway`` (pushed or not, and why).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from mlops_framework.common.config import Settings
from mlops_framework.common.logging import get_logger
from mlops_framework.common.months import Month
from mlops_framework.common.storage import DataStore

log = get_logger(__name__)


def _setup(settings: Settings | None, store: DataStore | None) -> tuple[Settings, DataStore]:
    settings = settings or Settings()
    store = store or DataStore.from_settings(settings.base.storage)
    return settings, store


def configure_tracking(settings: Settings, experiment: str | None = None) -> str:
    """Point MLflow at the tracking server and select ``experiment`` (default: monitoring)."""
    from mlops_framework.training import tracking

    return tracking.configure(
        settings.base.mlflow.tracking_uri,
        experiment or settings.monitoring.tracking.experiment_name,
    )


def champion_version(settings: Settings) -> Any | None:
    """The registered model version holding ``@champion``, or ``None``."""
    from mlops_framework.training.tracking import version_by_alias

    names = settings.base.mlflow
    return version_by_alias(names.registered_model_name, names.champion_alias)


def _log_run(
    *,
    run_name: str,
    tags: dict[str, str],
    metrics: dict[str, float],
    report: dict[str, Any],
    cost: Any,
    artifact: str,
) -> str:
    import mlflow

    from mlops_framework.training import tracking

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(tags)
        mlflow.log_metrics({**metrics, **cost.metrics()})
        tracking.log_json(report, artifact)
        tracking.log_json(cost.to_dict(), "cost/cost_report.json")
    return str(run.info.run_id)


def _numbers(values: dict[str, Any]) -> dict[str, float]:
    return {k: float(v) for k, v in values.items() if v is not None}


# --------------------------------------------------------------------------- drift
def drift_metrics(report: dict[str, Any]) -> dict[str, float]:
    """MLflow metrics of a drift report."""
    values: dict[str, Any] = {
        "window_rows": report["window"]["rows"],
        "warmup_rows_excluded": report["window"]["warmup_rows_excluded"],
        "significant_drift": float(report["significant_drift"]),
        "drifted_features": len(report["drifted_features"]),
    }
    for row in report["features"]:
        values[f"drift_score_{row['name']}"] = row["score"]
        values[f"drifted_{row['name']}"] = float(row["drifted"])
    return _numbers(values)


def run_drift(
    day: str,
    *,
    settings: Settings | None = None,
    store: DataStore | None = None,
    energy: bool = True,
    push_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Daily drift run: compute, log to MLflow, push, store; return the report."""
    from mlops_framework.monitoring import metrics
    from mlops_framework.monitoring.drift import compute_drift, store_drift_report
    from mlops_framework.training.cost import CostTracker

    settings, store = _setup(settings, store)
    config = settings.monitoring
    configure_tracking(settings)
    champion = champion_version(settings)
    version = None if champion is None else str(champion.version)
    country = settings.training.cost.country_iso_code
    with CostTracker(energy=energy, country_iso_code=country) as tracker:
        report = compute_drift(
            day,
            store=store,
            config=config,
            model=settings.base.mlflow.registered_model_name,
            champion_version=version,
        )
    cost = tracker.report
    run_id = _log_run(
        run_name=f"drift-{report['date']}",
        tags={
            "monitoring": "drift",
            "date": report["date"],
            "status": report["status"],
            "champion_version": version or "none",
            "significant_drift": str(report["significant_drift"]).lower(),
        },
        metrics=drift_metrics(report),
        report=report,
        cost=cost,
        artifact="drift/report.json",
    )
    report["tracking"] = {
        "experiment": config.tracking.experiment_name,
        "run_id": run_id,
    }
    report["cost"] = cost.to_dict()
    report["pushgateway"] = metrics.push(
        config.pushgateway.url, metrics.DRIFT_JOB, metrics.drift_registry(report), push_fn=push_fn
    )
    store_drift_report(store, report)
    log.info("drift %s: status %s, drifted %s", day, report["status"], report["drifted_features"])
    return report


# --------------------------------------------------------------------------- performance
def champion_info(settings: Settings) -> Any | None:
    """``ChampionInfo`` of the current champion, or ``None``."""
    from mlops_framework.monitoring.performance import ChampionInfo
    from mlops_framework.registry.service import REFERENCE_MAE_TAG, REFERENCE_MONTH_TAG

    mv = champion_version(settings)
    if mv is None:
        return None
    tags = mv.tags or {}
    raw = tags.get(REFERENCE_MAE_TAG)
    return ChampionInfo(
        version=str(mv.version),
        reference_mae=None if raw in (None, "") else float(raw),
        reference_validation_month=tags.get(REFERENCE_MONTH_TAG),
    )


def offline_evaluator(settings: Settings, store: DataStore) -> Callable[[str, Month], Any]:
    """The ``training evaluate`` code path as an :data:`~.performance.Evaluator`."""
    from mlops_framework.training.offline import evaluate_version

    def evaluate(version: str, month: Month) -> dict[str, Any]:
        result = evaluate_version(
            settings.base.mlflow.registered_model_name,
            version,
            month,
            store=store,
            config=settings.training,
        )
        return {"mae": result["metrics"]["mae"], "rows": result["rows"]}

    return evaluate


def performance_metrics(report: dict[str, Any]) -> dict[str, float]:
    """MLflow metrics of a performance report."""
    online = report["online"]
    values: dict[str, Any] = {
        "champion_mae": report["champion_mae"],
        "reference_mae": report["reference_mae"],
        "ratio": report["ratio"],
        "performance_condition": float(report["performance_condition"]),
        "rows": report["rows"],
        "online_mae": online["mae"],
        "online_matched": online["matched"],
        "online_unmatched_log": online["unmatched_log"],
        "online_unmatched_labels": online["unmatched_labels"],
        "online_excluded_keys": online["excluded_keys"],
        "online_excluded_records": online["excluded_records"],
    }
    for version, entry in online["per_version"].items():
        values[f"online_mae_v{version}"] = entry["mae"]
    return _numbers(values)


def run_performance(
    month: str,
    *,
    settings: Settings | None = None,
    store: DataStore | None = None,
    energy: bool = True,
    push_fn: Callable[..., Any] | None = None,
    evaluate: Callable[[str, Month], Any] | None = None,
) -> dict[str, Any]:
    """Monthly performance run: compute, log to MLflow, push, store; return the report."""
    from mlops_framework.monitoring import metrics
    from mlops_framework.monitoring.performance import (
        compute_performance,
        store_performance_report,
    )
    from mlops_framework.training.cost import CostTracker

    settings, store = _setup(settings, store)
    config = settings.monitoring
    m = Month.parse(month)
    configure_tracking(settings)
    champion = champion_info(settings)
    evaluate = evaluate or offline_evaluator(settings, store)
    country = settings.training.cost.country_iso_code
    with CostTracker(energy=energy, country_iso_code=country) as tracker:
        report = compute_performance(
            m, store=store, config=config, champion=champion, evaluate=evaluate
        )
    # The offline evaluation may have selected another experiment: log in the monitoring one.
    configure_tracking(settings)
    cost = tracker.report
    run_id = _log_run(
        run_name=f"performance-{m}",
        tags={
            "monitoring": "performance",
            "month": str(m),
            "status": report["status"],
            "champion_version": report["champion_version"] or "none",
            "performance_condition": str(report["performance_condition"]).lower(),
        },
        metrics=performance_metrics(report),
        report=report,
        cost=cost,
        artifact="performance/report.json",
    )
    report["tracking"] = {"experiment": config.tracking.experiment_name, "run_id": run_id}
    report["cost"] = cost.to_dict()
    report["pushgateway"] = metrics.push(
        config.pushgateway.url,
        metrics.PERFORMANCE_JOB,
        metrics.performance_registry(report),
        push_fn=push_fn,
    )
    store_performance_report(store, report)
    log.info(
        "performance %s: status %s, condition %s",
        m,
        report["status"],
        report["performance_condition"],
    )
    return report


def performance_for_month(
    month: str,
    *,
    settings: Settings | None = None,
    store: DataStore | None = None,
    energy: bool = True,
    push_fn: Callable[..., Any] | None = None,
    evaluate: Callable[[str, Month], Any] | None = None,
) -> dict[str, Any]:
    """The stored report of ``month`` for the current champion, else a new run's report.

    A stored report is reused when it was computed for the version that ``@champion`` points
    at now and its status is neither ``no_champion`` nor ``no_labels``
    (:func:`~mlops_framework.monitoring.performance.reusable`); otherwise
    :func:`run_performance` computes, logs and stores a new one. The result has
    ``reused: true|false``.
    """
    from mlops_framework.monitoring.performance import reusable, stored_report

    settings, store = _setup(settings, store)
    configure_tracking(settings)
    champion = champion_version(settings)
    current = None if champion is None else str(champion.version)
    stored = stored_report(store, month)
    if reusable(stored, current):
        assert stored is not None
        return {**stored, "reused": True}
    report = run_performance(
        month, settings=settings, store=store, energy=energy, push_fn=push_fn, evaluate=evaluate
    )
    return {**report, "reused": False}
