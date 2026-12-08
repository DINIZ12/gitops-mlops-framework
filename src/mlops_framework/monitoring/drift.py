"""Daily input-drift check (report Section 5, Eqs. 9-10; M3 brief sections 2 and 3.4).

Day ``d``: the window holds the live requests whose pick-up date lies in
``[d - window_days, d)`` (the partitions of the prediction log, i.e. the pick-up date as
sent). Each monitored feature of the window, in model-input representation, is compared with
the reference sample of the version that ``@champion`` points at: a feature is *drifted* when
its score is at least ``threshold``; it is *persistent* when it is drifted in this run and in
the stored reports of the ``persistence_days - 1`` previous days. A previous report counts
only when its status is ``ok`` and it was computed for the same champion version as today
(compared as ``str``); otherwise today is a first reading for every feature. The input data
are significantly drifted when at least one feature is persistent.

:func:`compute_drift` is the pure computation (champion version given, no MLflow);
:mod:`mlops_framework.monitoring.runs` adds the champion lookup, cost, MLflow and Pushgateway.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from mlops_framework.common.config import MonitoredFeature, MonitoringConfig
from mlops_framework.common.storage import DataStore
from mlops_framework.monitoring import stats
from mlops_framework.monitoring.predictions import log_model_inputs, read_prediction_log
from mlops_framework.monitoring.reference import read_reference, reference_key

STATUSES = ("ok", "insufficient_data", "no_champion", "no_reference")


def drift_report_key(day: date) -> str:
    """Key of a day's drift report inside the stage ``monitoring``."""
    return f"drift/dt={day.isoformat()}/report.json"


def parse_day(value: str | date) -> date:
    """``YYYY-MM-DD`` as a date (only this form is accepted)."""
    if isinstance(value, date):
        return value
    text = str(value)
    if len(text) != 10 or text[4] != "-" or text[7] != "-":
        raise ValueError(f"date must be YYYY-MM-DD, got {value!r}")
    return date.fromisoformat(text)


def previous_reports(
    store: DataStore, day: date, persistence_days: int
) -> list[tuple[date, dict[str, Any] | None]]:
    """Stored reports of the ``persistence_days - 1`` days before ``day``, newest first."""
    out = []
    for back in range(1, persistence_days):
        previous = day - timedelta(days=back)
        key = drift_report_key(previous)
        report = store.read_json("monitoring", key) if store.exists("monitoring", key) else None
        out.append((previous, report))
    return out


def previous_day_reason(report: dict[str, Any] | None, champion_version: Any) -> str | None:
    """Why a previous day's report does not count for persistence (``None``: it counts).

    ``missing`` (no report), its status when that is not ``ok`` (``unknown`` when it has
    none), ``other_champion`` (computed against another champion version).
    """
    if report is None:
        return "missing"
    status = report.get("status")
    if status != "ok":
        return str(status) if status else "unknown"
    if str(report.get("champion_version")) != str(champion_version):
        return "other_champion"
    return None


def _drifted_in(report: dict[str, Any] | None, feature: str) -> bool:
    """Stored flag of ``feature`` in a previous report (missing report or entry = False)."""
    if not report:
        return False
    for entry in report.get("features") or []:
        if entry.get("name") == feature:
            return bool(entry.get("drifted"))
    return False


def _values(frame: pd.DataFrame, feature: MonitoredFeature) -> Any:
    column = frame[feature.name]
    if feature.kind == "numerical":
        return column.to_numpy(dtype="float64", na_value=np.nan)
    return column.to_numpy(dtype=object, na_value=None)


def feature_rows(
    features: Sequence[MonitoredFeature],
    reference: pd.DataFrame,
    current: pd.DataFrame | None,
    *,
    threshold: float,
    can_drift: bool,
    history: Sequence[tuple[date, dict[str, Any] | None]],
) -> list[dict[str, Any]]:
    """One report row per feature (score, flags, sample sizes)."""
    rows = []
    for feature in features:
        ref = _values(reference, feature)
        cur = _values(current, feature) if current is not None else np.array([], dtype=object)
        clean = stats.clean_numerical if feature.kind == "numerical" else stats.clean_categorical
        n_ref, n_cur = len(clean(ref)), len(clean(cur))
        score: float | None = None
        error: str | None = None
        try:
            score = stats.drift_score(feature.kind, ref, cur)
        except stats.EmptySampleError as exc:
            error = str(exc)
        drifted = bool(can_drift and score is not None and score >= threshold)
        drifted_before = [
            d.isoformat() for d, report in history if _drifted_in(report, feature.name)
        ]
        persistent = drifted and len(drifted_before) == len(history)
        rows.append(
            {
                "name": feature.name,
                "kind": feature.kind,
                "statistic": stats.STATISTICS[feature.kind],
                "score": score,
                "threshold": threshold,
                "drifted": drifted,
                "drifted_previous_days": drifted_before,
                "persistent": persistent,
                "n_reference": n_ref,
                "n_current": n_cur,
                "error": error,
            }
        )
    return rows


def compute_drift(
    day: str | date,
    *,
    store: DataStore,
    config: MonitoringConfig,
    model: str,
    champion_version: str | None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """The drift report of ``day`` (not stored; see :func:`store_drift_report`)."""
    d = parse_day(day)
    settings = config.drift
    start, end = d - timedelta(days=settings.window_days), d
    log = read_prediction_log(store, config.prediction_log.prefix, start, end)
    history = previous_reports(store, d, settings.persistence_days)
    reasons = [previous_day_reason(report, champion_version) for _, report in history]
    counted = [
        (p, report if reason is None else None)
        for (p, report), reason in zip(history, reasons, strict=True)
    ]
    report: dict[str, Any] = {
        "date": d.isoformat(),
        "generated_at": (now or datetime.now(UTC)).isoformat(timespec="seconds"),
        "window": {
            "start": start.isoformat(),
            "end": end.isoformat(),
            "rows": log.live,
            "warmup_rows_excluded": log.warmup_excluded,
            "objects": log.objects,
            "unparsed_records": log.unparsed,
            "unreadable_objects": log.unreadable_objects,
            "duplicates_dropped": log.duplicates_dropped,
        },
        "champion_version": champion_version,
        "reference": None,
        "parameters": {
            "window_days": settings.window_days,
            "threshold": settings.threshold,
            "persistence_days": settings.persistence_days,
            "min_window_rows": settings.min_window_rows,
        },
        "features": [],
        "drifted_features": [],
        "persistent_features": [],
        "significant_drift": False,
        "status": "ok",
        "previous_reports": [
            {
                "date": p.isoformat(),
                "found": prior is not None,
                "counts": reason is None,
                "reason": reason,
            }
            for (p, prior), reason in zip(history, reasons, strict=True)
        ],
    }
    if champion_version is None:
        report["status"] = "no_champion"
        return report
    loaded = read_reference(store, model, champion_version)
    report["reference"] = {
        "key": reference_key(model, champion_version),
        "rows": None,
        "months": None,
    }
    if loaded is None:
        report["status"] = "no_reference"
        return report
    reference, meta = loaded
    report["reference"].update({"rows": len(reference), "months": meta.get("months")})

    enough = log.live >= settings.min_window_rows
    current = log_model_inputs(log.frame) if log.live else None
    rows = feature_rows(
        settings.features,
        reference,
        current,
        threshold=settings.threshold,
        can_drift=enough,
        history=counted,
    )
    report["features"] = rows
    report["drifted_features"] = [r["name"] for r in rows if r["drifted"]]
    report["persistent_features"] = [r["name"] for r in rows if r["persistent"]]
    report["significant_drift"] = bool(report["persistent_features"])
    report["status"] = "ok" if enough else "insufficient_data"
    return report


def store_drift_report(store: DataStore, report: dict[str, Any]) -> str:
    """Write (or overwrite) the report of its date; return the key."""
    key = drift_report_key(parse_day(report["date"]))
    store.write_json(report, "monitoring", key)
    return key
