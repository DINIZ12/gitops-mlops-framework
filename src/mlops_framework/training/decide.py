"""Retraining decision for batch t (report Section 3.1.3, Eq. 12; M3 brief D19, D30 point 5).

The decision trains nothing and runs no monitoring check: it only reads the stored monitoring
reports, the registry and the training runs. Order of the rule:

1. cool-down: the training experiment holds a FINISHED run with ``role=challenger`` and
   ``batch=<t>`` -> ``skip`` (reason ``cooldown``);
2. no ``@champion`` -> ``retrain`` (reason ``no_champion``);
3. otherwise ``retrain`` when the drift condition or the performance condition holds
   (reasons ``drift`` and/or ``performance``), else ``skip`` (reason ``no_condition``).

Drift condition: the newest stored drift report dated on or before ``as_of`` has status
``ok``, was made for the current champion version and has ``significant_drift`` true.
Performance condition: the stored performance report of month t was made for the current
champion version, has a usable status (not ``no_champion`` or ``no_labels``) and its
``performance_condition`` (champion MAE > (1 + margin) x reference MAE, computed by the
monitoring component) is true. A missing report means "condition not met".

Every decision is recorded three times: the document in the stage ``monitoring`` under
``decisions/<t>/<UTC yyyymmddThhmmssZ>.json``, one MLflow run (``role=retraining_decision``)
in the monitoring experiment, and the gauges of job ``mlops_training_decision`` on the
Pushgateway (a failed push is a warning in the document).
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, date, datetime
from typing import Any

from mlops_framework.common.config import Settings
from mlops_framework.common.logging import get_logger
from mlops_framework.common.months import Month
from mlops_framework.common.storage import DataStore

log = get_logger(__name__)

DECISION_JOB = "mlops_training_decision"
DECISION_ROLE = "retraining_decision"
CONDITIONS = ("drift", "performance", "cooldown", "no_champion")
#: Performance-report statuses that hold no usable measurement (as for reuse in monitoring).
UNUSABLE_PERFORMANCE = ("no_champion", "no_labels")
_DRIFT_PREFIX = "drift/dt="


def decision_key(batch: Month, at: datetime) -> str:
    """Key of a decision record inside the stage ``monitoring``."""
    return f"decisions/{batch}/{at.strftime('%Y%m%dT%H%M%SZ')}.json"


# --------------------------------------------------------------------------- conditions
def newest_drift_report(store: DataStore, as_of: date) -> tuple[date, str, dict[str, Any]] | None:
    """The stored drift report with the newest date not after ``as_of``."""
    best: tuple[date, str] | None = None
    for key in store.list_keys("monitoring", "drift"):
        if not (key.startswith(_DRIFT_PREFIX) and key.endswith("/report.json")):
            continue
        try:
            day = date.fromisoformat(key[len(_DRIFT_PREFIX) : len(_DRIFT_PREFIX) + 10])
        except ValueError:
            continue
        if day <= as_of and (best is None or day > best[0]):
            best = (day, key)
    if best is None:
        return None
    return best[0], best[1], store.read_json("monitoring", best[1])


def drift_condition(store: DataStore, as_of: date, champion_version: str | None) -> dict[str, Any]:
    """The drift block of the decision."""
    found = newest_drift_report(store, as_of)
    block: dict[str, Any] = {
        "met": False,
        "reason": "missing",
        "report_date": None,
        "report_key": None,
        "report_status": None,
        "report_champion_version": None,
        "persistent_features": [],
    }
    if found is None:
        return block
    day, key, report = found
    status = report.get("status")
    version = report.get("champion_version")
    block.update(
        {
            "report_date": day.isoformat(),
            "report_key": key,
            "report_status": status,
            "report_champion_version": None if version is None else str(version),
            "persistent_features": list(report.get("persistent_features") or []),
        }
    )
    if status != "ok":
        block["reason"] = str(status)
    elif version is None or str(version) != str(champion_version):
        block["reason"] = "other_champion"
    elif not report.get("significant_drift"):
        block["reason"] = "not_significant"
    else:
        block.update(met=True, reason="significant_drift")
    return block


def performance_condition(
    store: DataStore, batch: Month, champion_version: str | None
) -> dict[str, Any]:
    """The performance block of the decision (the stored report of month ``batch``)."""
    from mlops_framework.monitoring.performance import performance_report_key, stored_report

    key = performance_report_key(batch)
    report = stored_report(store, batch)
    block: dict[str, Any] = {
        "met": False,
        "reason": "missing",
        "report_key": key,
        "report_status": None,
        "report_champion_version": None,
        "champion_mae": None,
        "reference_mae": None,
        "ratio": None,
    }
    if report is None:
        block["report_key"] = None
        return block
    status = report.get("status")
    version = report.get("champion_version")
    block.update(
        {
            "report_status": status,
            "report_champion_version": None if version is None else str(version),
            "champion_mae": report.get("champion_mae"),
            "reference_mae": report.get("reference_mae"),
            "ratio": report.get("ratio"),
        }
    )
    if status in UNUSABLE_PERFORMANCE:
        block["reason"] = str(status)
    elif version is None or str(version) != str(champion_version):
        block["reason"] = "other_champion"
    elif not report.get("performance_condition"):
        block["reason"] = "not_degraded"
    else:
        block.update(met=True, reason="degraded")
    return block


def cooldown_run(settings: Settings, batch: Month) -> str | None:
    """Newest FINISHED ``role=challenger`` run of ``batch`` in the training experiment."""
    from mlflow import MlflowClient

    client = MlflowClient()
    experiment = client.get_experiment_by_name(settings.base.mlflow.experiment_name)
    if experiment is None:
        return None
    runs = client.search_runs(
        [experiment.experiment_id],
        filter_string=(
            f"tags.role = 'challenger' and tags.batch = '{batch}' "
            "and attributes.status = 'FINISHED'"
        ),
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    return runs[0].info.run_id if runs else None


def decide(
    *,
    batch: Month,
    as_of: date,
    trigger: str,
    champion_version: str | None,
    cooldown_run_id: str | None,
    drift: dict[str, Any],
    performance: dict[str, Any],
) -> dict[str, Any]:
    """The decision document from the facts (pure function, no I/O)."""
    if cooldown_run_id is not None:
        decision, reasons = "skip", ["cooldown"]
    elif champion_version is None:
        decision, reasons = "retrain", ["no_champion"]
    else:
        reasons = [name for name, block in (("drift", drift), ("performance", performance))
                   if block["met"]]  # fmt: skip
        decision = "retrain" if reasons else "skip"
        reasons = reasons or ["no_condition"]
    return {
        "batch": str(batch),
        "decision": decision,
        "reasons": reasons,
        "champion_version": champion_version,
        "as_of": as_of.isoformat(),
        "trigger": trigger,
        "drift": drift,
        "performance": performance,
        "cooldown": {"met": cooldown_run_id is not None, "run_id": cooldown_run_id},
        "warnings": [],
    }


# --------------------------------------------------------------------------- records
def decision_registry(document: dict[str, Any], at: datetime) -> Any:
    """Gauges of job ``mlops_training_decision`` (label ``batch``)."""
    from prometheus_client import CollectorRegistry, Gauge

    registry = CollectorRegistry()
    batch = document["batch"]

    def gauge(name: str, doc: str, value: float) -> None:
        Gauge(name, doc, ["batch"], registry=registry).labels(batch=batch).set(value)

    gauge(
        "mlops_training_decision_last_timestamp_seconds",
        "Time of the last retraining decision (Unix seconds)",
        at.timestamp(),
    )
    gauge(
        "mlops_training_decision_retrain",
        "1 when the last decision was retrain, 0 for skip",
        1.0 if document["decision"] == "retrain" else 0.0,
    )
    met = {
        "drift": document["drift"]["met"],
        "performance": document["performance"]["met"],
        "cooldown": document["cooldown"]["met"],
        "no_champion": document["champion_version"] is None,
    }
    for name in CONDITIONS:
        gauge(
            f"mlops_training_decision_{name}",
            f"1 when the condition '{name}' held at the last decision",
            1.0 if met[name] else 0.0,
        )
    return registry


def _log_decision_run(settings: Settings, document: dict[str, Any]) -> dict[str, Any]:
    import mlflow

    from mlops_framework.monitoring.runs import configure_tracking
    from mlops_framework.training import tracking

    configure_tracking(settings)  # the monitoring experiment, never the training one
    with mlflow.start_run(run_name=f"decision-{document['batch']}") as run:
        mlflow.set_tags(
            {
                "role": DECISION_ROLE,
                "batch": document["batch"],
                "decision": document["decision"],
                "trigger": document["trigger"],
                "reasons": ",".join(document["reasons"]),
            }
        )
        document["tracking"] = {
            "experiment": settings.monitoring.tracking.experiment_name,
            "run_id": run.info.run_id,
        }
        mlflow.log_metrics(
            {
                "retrain": 1.0 if document["decision"] == "retrain" else 0.0,
                "drift_met": float(document["drift"]["met"]),
                "performance_met": float(document["performance"]["met"]),
                "cooldown_met": float(document["cooldown"]["met"]),
                "no_champion": float(document["champion_version"] is None),
            }
        )
        tracking.log_json(document, "decision/decision.json")
    return document


def run_decision(
    batch: str | Month,
    *,
    as_of: str | date | None = None,
    trigger: str = "manual",
    settings: Settings | None = None,
    store: DataStore | None = None,
    push_fn: Callable[..., Any] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Decide for batch t, record the decision three times and return the document."""
    from mlops_framework.common.mlflow_env import prepare_mlflow_client_env
    from mlops_framework.monitoring import metrics
    from mlops_framework.monitoring.drift import parse_day
    from mlops_framework.monitoring.runs import champion_version

    settings = settings or Settings()
    store = store or DataStore.from_settings(settings.base.storage)
    t = Month.parse(batch)
    at = (now or datetime.now(UTC)).replace(microsecond=0)
    day = parse_day(as_of) if as_of is not None else at.date()

    prepare_mlflow_client_env()
    import mlflow

    mlflow.set_tracking_uri(settings.base.mlflow.tracking_uri)
    champion = champion_version(settings)
    version = None if champion is None else str(champion.version)
    document = decide(
        batch=t,
        as_of=day,
        trigger=trigger,
        champion_version=version,
        cooldown_run_id=cooldown_run(settings, t),
        drift=drift_condition(store, day, version),
        performance=performance_condition(store, t, version),
    )
    document["decided_at"] = at.isoformat()
    key = decision_key(t, at)
    document["record_key"] = key
    push = metrics.push(
        settings.monitoring.pushgateway.url,
        DECISION_JOB,
        decision_registry(document, at),
        push_fn=push_fn,
    )
    document["pushgateway"] = push
    if not push["pushed"] and push["reason"] != "no Pushgateway URL configured":
        document["warnings"].append(f"Pushgateway push failed: {push['reason']}")
    _log_decision_run(settings, document)
    store.write_json(document, "monitoring", key)
    log.info("batch %s: %s (%s)", t, document["decision"], ", ".join(document["reasons"]))
    return document
