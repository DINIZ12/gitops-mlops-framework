"""Monthly performance check (report Eq. 12) and online error of the served predictions.

Offline part: the champion's MAE on the evaluation population of month ``t`` (its feature
table), through the offline evaluation of the training component, compared with its
reference MAE (version tag ``reference_mae``, its MAE on its own validation month):
``performance_condition = champion_mae > (1 + margin) * reference_mae``.

Online part (M3 brief 3.5): the live predictions logged with pick-up dates in month ``t`` are
joined to the rows of the month's feature table by trip content. Both sides are in
model-input representation (:func:`~mlops_framework.features.build_serving_frame` for the
logged inputs, the feature table for the labels); the key is :data:`JOIN_KEY`, and missing
values compare equal. Within a key, log records (ordered by ``ts``, ``request_id``,
``trip_index``) and label rows (table order) are paired in order. A key with more than one
pair whose paired log records come from more than one model version is left out: its log
records count as ``excluded_records`` and its label rows are not counted as unmatched.
So ``matched + unmatched_log + excluded_records`` is the number of live log records.
The served value is ``prediction`` (the clipped one).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

import numpy as np
import pandas as pd

from mlops_framework.common.config import MonitoringConfig
from mlops_framework.common.months import Month
from mlops_framework.common.schema import DATETIME_DTYPE
from mlops_framework.common.storage import DataStore
from mlops_framework.features.columns import TARGET
from mlops_framework.features.pipeline import features_key
from mlops_framework.monitoring.predictions import (
    PredictionLogBatch,
    log_model_inputs,
    read_prediction_log,
)

STATUSES = ("ok", "no_champion", "no_labels", "no_predictions")
#: Join key of predictions and labels (M3 brief 3.5).
JOIN_KEY: tuple[str, ...] = (
    "pickup_datetime",
    "PULocationID",
    "DOLocationID",
    "trip_distance",
    "VendorID",
    "passenger_count",
    "RatecodeID",
    "trip_type",
)
_MISSING = "<NA>"
LOG_ORDER: tuple[str, ...] = ("ts", "request_id", "trip_index")


@dataclass(frozen=True)
class ChampionInfo:
    """The registry facts the performance check needs about ``@champion``."""

    version: str
    reference_mae: float | None
    reference_validation_month: str | None


#: ``evaluate(version, month) -> {"mae": float, "rows": int}`` (offline evaluation).
Evaluator = Callable[[str, Month], dict[str, Any]]


def performance_report_key(month: str | Month) -> str:
    """Key of a month's performance report inside the stage ``monitoring``."""
    return f"performance/{Month.parse(month)}/report.json"


def month_days(month: Month) -> tuple[date, date]:
    """``[first day, first day of the next month)`` of ``month``."""
    nxt = month.shift(1)
    return date(month.year, month.month, 1), date(nxt.year, nxt.month, 1)


# --------------------------------------------------------------------------- join
def _key_text(frame: pd.DataFrame) -> pd.Series:
    """One string per row from the :data:`JOIN_KEY` columns; missing values compare equal."""
    parts = []
    for column in JOIN_KEY:
        values = frame[column]
        if column == "pickup_datetime":
            stamps = values.astype(DATETIME_DTYPE)
            text = stamps.dt.strftime("%Y-%m-%dT%H:%M:%S.%f").where(stamps.notna(), _MISSING)
        elif pd.api.types.is_float_dtype(values.dtype):
            text = pd.Series(
                [_MISSING if np.isnan(v) else repr(float(v)) for v in values.to_numpy()],
                index=frame.index,
                dtype=object,
            )
        else:
            text = values.astype(object).where(values.notna(), _MISSING).astype(str)
        parts.append(text.astype(object))
    key = parts[0]
    for part in parts[1:]:
        key = key + "|" + part
    return key.astype(str)


def log_join_frame(log_frame: pd.DataFrame) -> pd.DataFrame:
    """Logged live records with the join key, in pairing order."""
    from mlops_framework.features.transform import _naive_local

    inputs = log_model_inputs(log_frame)
    frame = inputs.loc[:, [c for c in JOIN_KEY if c != "pickup_datetime"]].copy()
    # The same parsing as serving (build_serving_frame): naive New York local time.
    frame["pickup_datetime"] = _naive_local(log_frame["pickup_datetime"])
    frame["key"] = _key_text(frame)
    frame["model_version"] = log_frame["model_version"].astype(str)
    frame["prediction"] = log_frame["prediction"].astype("float64")
    order = pd.DataFrame(
        {
            "ts": log_frame["ts"].astype(str),
            "request_id": log_frame["request_id"].astype(str),
            "trip_index": pd.to_numeric(log_frame["trip_index"], errors="coerce"),
        },
        index=log_frame.index,
    )
    frame = frame.loc[order.sort_values(list(LOG_ORDER), kind="stable").index]
    frame["pair"] = frame.groupby("key", sort=False).cumcount()
    return frame.reset_index(drop=True)


def label_join_frame(labels: pd.DataFrame) -> pd.DataFrame:
    """Rows of a feature table with the join key, in table order."""
    frame = labels.loc[:, [*JOIN_KEY, TARGET]].reset_index(drop=True)
    frame["key"] = _key_text(frame)
    frame["pair"] = frame.groupby("key", sort=False).cumcount()
    return frame


def online_error(log_frame: pd.DataFrame, labels: pd.DataFrame) -> dict[str, Any]:
    """MAE of the served predictions against the labels, with the join counts."""
    log = log_join_frame(log_frame)
    lab = label_join_frame(labels)
    pairs = log.merge(lab.loc[:, ["key", "pair", TARGET]], on=["key", "pair"], how="inner")
    versions_per_key = pairs.groupby("key")["model_version"].nunique()
    pairs_per_key = pairs.groupby("key").size()
    excluded = versions_per_key.index[(versions_per_key > 1) & (pairs_per_key > 1)]
    log_in_excluded = log["key"].isin(excluded)
    lab_in_excluded = lab["key"].isin(excluded)
    kept = pairs.loc[~pairs["key"].isin(excluded)]
    matched = len(kept)
    errors = (kept["prediction"] - kept[TARGET]).abs()
    per_version = {
        str(v): {"mae": float(group.mean()), "matched": len(group)}
        for v, group in errors.groupby(kept["model_version"], sort=True)
    }
    return {
        "mae": float(errors.mean()) if matched else None,
        "per_version": per_version,
        "matched": matched,
        "unmatched_log": int((~log_in_excluded).sum()) - matched,
        "unmatched_labels": int((~lab_in_excluded).sum()) - matched,
        "excluded_keys": len(excluded),
        "excluded_records": int(log_in_excluded.sum()),
    }


def _empty_online() -> dict[str, Any]:
    return {
        "mae": None,
        "per_version": {},
        "matched": 0,
        "unmatched_log": 0,
        "unmatched_labels": 0,
        "excluded_keys": 0,
        "excluded_records": 0,
    }


# --------------------------------------------------------------------------- report
def compute_performance(
    month: str | Month,
    *,
    store: DataStore,
    config: MonitoringConfig,
    champion: ChampionInfo | None,
    evaluate: Evaluator,
    now: datetime | None = None,
) -> dict[str, Any]:
    """The performance report of ``month`` (not stored; see :func:`store_performance_report`).

    Raises:
        ValueError: the champion has no ``reference_mae`` tag.
    """
    m = Month.parse(month)
    margin = config.performance.margin
    report: dict[str, Any] = {
        "month": str(m),
        "generated_at": (now or datetime.now(UTC)).isoformat(timespec="seconds"),
        "champion_version": None if champion is None else champion.version,
        "reference_mae": None,
        "reference_validation_month": None,
        "champion_mae": None,
        "ratio": None,
        "margin": margin,
        "performance_condition": False,
        "rows": None,
        "online": _empty_online(),
        "prediction_log": None,
        "status": "ok",
    }
    if champion is None:
        report["status"] = "no_champion"
        return report
    if champion.reference_mae is None:
        raise ValueError(
            f"champion version {champion.version} has no reference_mae tag; it is set when "
            "the version becomes champion (mlops registry bootstrap-champion)"
        )
    report["reference_mae"] = champion.reference_mae
    report["reference_validation_month"] = champion.reference_validation_month
    if not store.exists("features", features_key(m)):
        report["status"] = "no_labels"
        return report

    offline = evaluate(champion.version, m)
    mae = float(offline["mae"])
    report["champion_mae"] = mae
    report["rows"] = int(offline["rows"])
    report["ratio"] = mae / champion.reference_mae
    report["performance_condition"] = bool(mae > (1 + margin) * champion.reference_mae)

    start, end = month_days(m)
    log: PredictionLogBatch = read_prediction_log(store, config.prediction_log.prefix, start, end)
    report["prediction_log"] = log.counts()
    if log.live == 0:
        report["status"] = "no_predictions"
        return report
    labels = store.read_parquet("features", features_key(m), columns=[*JOIN_KEY, TARGET])
    report["online"] = online_error(log.frame, labels)
    return report


def store_performance_report(store: DataStore, report: dict[str, Any]) -> str:
    """Write (or overwrite) the report of its month; return the key."""
    key = performance_report_key(report["month"])
    store.write_json(report, "monitoring", key)
    return key


def stored_report(store: DataStore, month: str | Month) -> dict[str, Any] | None:
    """The stored performance report of ``month``, or ``None``."""
    key = performance_report_key(month)
    return store.read_json("monitoring", key) if store.exists("monitoring", key) else None


#: Stored reports with these statuses are not reused: they hold no measurement that a later
#: run could not improve on (labels or a champion may exist by then).
NOT_REUSED = ("no_champion", "no_labels")


def reusable(report: dict[str, Any] | None, champion_version: str | None) -> bool:
    """Whether a stored report answers for the current champion version."""
    return (
        report is not None
        and champion_version is not None
        and str(report.get("champion_version")) == str(champion_version)
        and report.get("status") not in NOT_REUSED
    )
