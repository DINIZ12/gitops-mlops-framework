"""Work plan of a monitoring DAG run (M3 brief D30 points 3 and 4). Reads only.

For day ``d``: the champion version, the newest month that has a feature table
(``newest_batch``), the month whose performance check is still to do (``performance_month``:
``newest_batch`` unless a reusable report exists for it and the current champion, the reuse
rule of :func:`~mlops_framework.monitoring.performance.reusable`), and whether the drift report
of ``d`` already exists. No MLflow run, no metrics, nothing written.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from mlops_framework.common.config import Settings
from mlops_framework.common.months import Month
from mlops_framework.common.storage import DataStore
from mlops_framework.features.pipeline import FEATURES_FILENAME
from mlops_framework.monitoring.drift import drift_report_key, parse_day
from mlops_framework.monitoring.performance import reusable, stored_report


def newest_feature_month(store: DataStore) -> Month | None:
    """The newest month with a feature table in the stage ``features``, or ``None``."""
    months = []
    for key in store.list_keys("features"):
        parts = key.split("/")
        if len(parts) == 3 and parts[2] == FEATURES_FILENAME:
            try:
                months.append(Month.parse(parts[1]))
            except ValueError:
                continue
    return max(months) if months else None


def plan_day(day: str | date, *, store: DataStore, champion_version: str | None) -> dict[str, Any]:
    """The plan of day ``day`` (pure: champion given, store read only)."""
    d = parse_day(day)
    newest = newest_feature_month(store)
    performance_month = None
    if newest is not None and not reusable(stored_report(store, newest), champion_version):
        performance_month = str(newest)
    return {
        "date": d.isoformat(),
        "champion_version": champion_version,
        "newest_batch": None if newest is None else str(newest),
        "performance_month": performance_month,
        "drift_report_exists": store.exists("monitoring", drift_report_key(d)),
    }


def run_plan(
    day: str | date, *, settings: Settings | None = None, store: DataStore | None = None
) -> dict[str, Any]:
    """Champion lookup (no experiment is created) and :func:`plan_day`."""
    from mlops_framework.common.mlflow_env import prepare_mlflow_client_env
    from mlops_framework.monitoring.runs import champion_version

    settings = settings or Settings()
    store = store or DataStore.from_settings(settings.base.storage)
    prepare_mlflow_client_env()
    import mlflow

    mlflow.set_tracking_uri(settings.base.mlflow.tracking_uri)
    champion = champion_version(settings)
    return plan_day(
        day, store=store, champion_version=None if champion is None else str(champion.version)
    )
