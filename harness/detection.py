"""Building blocks of the offline detection tests PR7A and PR7B (M4 brief section 5).

The tests replay the requests that the model API would have received, day by day, into a
temporary :class:`~mlops_framework.common.storage.DataStore` (prediction log, reference
data, monitoring reports) and call the framework's own monitoring functions on it:
:func:`~mlops_framework.monitoring.reference.publish_reference`,
:func:`~mlops_framework.monitoring.drift.compute_drift` (with
:func:`~mlops_framework.monitoring.drift.store_drift_report`, so that the persistence rule
reads the previous day's report) and
:func:`~mlops_framework.monitoring.performance.compute_performance`. Nothing of the drift
statistics, the persistence rule, the join or the performance condition is computed here.

This module holds the parts that do not need the stored data: the calendar of the daily
runs, the delay and attribution logic, the held-out split, the request conversion through
the service's request model and the writer of prediction-log objects.
"""

from __future__ import annotations

import calendar
import gzip
import json
import uuid
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

from mlops_framework.common.months import Month
from mlops_framework.common.storage import DataStore

#: Seed of the held-out split (the seed of R5 and of the reference fit).
SPLIT_SEED = 42
#: Writer id of the prediction-log objects written by the harness.
WRITER_ID = "harness-detection"
#: Trips per request when the log records are grouped (the API's batch limit is 100).
TRIPS_PER_REQUEST = 100


# --------------------------------------------------------------------------- calendar
def month_dates(month: str | Month) -> list[date]:
    """Every calendar day of ``month``."""
    m = Month.parse(month)
    n = calendar.monthrange(m.year, m.month)[1]
    return [date(m.year, m.month, d) for d in range(1, n + 1)]


@dataclass(frozen=True)
class DailyRun:
    """Daily run ``k`` of a test month: run date and the window it reads."""

    k: int
    run_date: date
    window_start: date
    window_end: date
    """Exclusive: the window is ``[window_start, window_end)``; ``window_end == run_date``."""


def daily_runs(month: str | Month, window_days: int) -> list[DailyRun]:
    """Run ``k = 0`` (run date = day 1, window = the last days of the month before) and
    runs ``k = 1..K`` (run date = the day after day ``k``)."""
    days = month_dates(month)
    out = []
    for k, run_date in enumerate([days[0], *[d + timedelta(days=1) for d in days]]):
        out.append(DailyRun(k, run_date, run_date - timedelta(days=window_days), run_date))
    return out


def inside_run_dates(months: Sequence[str | Month], window_days: int) -> list[date]:
    """Run dates whose ``window_days`` window lies inside the consecutive ``months``."""
    first = month_dates(months[0])[0]
    after = month_dates(months[-1])[-1] + timedelta(days=1)
    start = first + timedelta(days=window_days)
    return [start + timedelta(days=i) for i in range((after - start).days + 1)]


# --------------------------------------------------------------------------- delay logic
def detection_delay(significant: dict[int, bool]) -> int | None:
    """Smallest ``k >= 1`` whose daily run reports significant drift (``None``: never)."""
    hits = [k for k, flag in significant.items() if k >= 1 and flag]
    return min(hits) if hits else None


def is_attributable(k_star: int | None, control: dict[int, bool]) -> bool | None:
    """A detection is attributable when the paired control has no significant drift at any
    ``1 <= k <= k_star`` (``None`` when the run was not detected)."""
    if k_star is None:
        return None
    return not any(flag for k, flag in control.items() if 1 <= k <= k_star)


def within(k_star: int | None, days: int) -> bool:
    """Detected with a delay of at most ``days`` daily runs."""
    return k_star is not None and k_star <= days


# --------------------------------------------------------------------------- held-out split
def held_out_mask(n: int, seed: int, month: str | Month) -> np.ndarray:
    """``True`` for the first half of ``n`` trips (seeded per month), ``False`` for the second.

    A permutation from ``default_rng([seed, month.index])`` puts its first ``n // 2``
    positions into the first half; every trip is in exactly one half.
    """
    rng = np.random.default_rng([seed, Month.parse(month).index])
    mask = np.zeros(n, dtype=bool)
    mask[rng.permutation(n)[: n // 2]] = True
    return mask


# --------------------------------------------------------------------------- requests
def _plain(value: Any) -> Any:
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, float | np.floating) and np.isnan(value):
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def request_payloads(requests: pd.DataFrame) -> list[dict[str, Any]]:
    """The JSON body of each request row (the eight request fields, as a client sends them).

    The pick-up time is sent as naive ISO 8601 (New York local time, as stored); integer
    columns as JSON integers, ``trip_distance`` as a JSON number, missing values as ``null``.
    """
    columns = list(requests.columns)
    out = []
    for values in requests.itertuples(index=False, name=None):
        row = {}
        for name, value in zip(columns, values, strict=True):
            value = _plain(value)
            if value is None:
                row[name] = None
            elif name == "pickup_datetime":
                row[name] = pd.Timestamp(value).isoformat()
            elif name == "trip_distance":
                row[name] = float(value)
            elif isinstance(value, float) and not value.is_integer():
                row[name] = value  # sent as it is; the strict integer field refuses it
            else:
                row[name] = int(value)
        out.append(row)
    return out


@dataclass
class Accepted:
    """Requests the service's request model accepts, with the counts of the refused ones."""

    records: list[dict[str, Any]]
    """``trip_record`` of each accepted trip (what the API writes as ``inputs``)."""
    sent: int
    refused: int
    refused_reasons: dict[str, int] = field(default_factory=dict)

    def counts(self) -> dict[str, Any]:
        return {
            "sent": self.sent,
            "accepted": len(self.records),
            "refused": self.refused,
            "refused_reasons": dict(self.refused_reasons),
        }


def accept(requests: pd.DataFrame, trip_model: Any) -> Accepted:
    """Validate every request row with the service's ``Trip`` model (``build_request_models``).

    Refused rows are counted by reason (``field:error type`` of the validation errors).
    """
    from pydantic import ValidationError

    from model_api.schemas import trip_record

    records, reasons = [], Counter()
    payloads = request_payloads(requests)
    for payload in payloads:
        try:
            trip = trip_model.model_validate(payload)
        except ValidationError as exc:
            key = "|".join(sorted({f"{e['loc'][0]}:{e['type']}" for e in exc.errors()}))
            reasons[key] += 1
            continue
        records.append(trip_record(trip))
    return Accepted(
        records=records,
        sent=len(payloads),
        refused=len(payloads) - len(records),
        refused_reasons=dict(sorted(reasons.items())),
    )


def pickup_day(record: dict[str, Any]) -> date:
    """The pick-up date of an accepted trip (date part of ``pickup_datetime`` as sent)."""
    return date.fromisoformat(str(record["pickup_datetime"])[:10])


def by_day(records: Sequence[dict[str, Any]]) -> dict[date, list[int]]:
    """Positions of the records per pick-up date (in pick-up order within a day)."""
    days: dict[date, list[int]] = {}
    for i, record in enumerate(records):
        days.setdefault(pickup_day(record), []).append(i)
    for positions in days.values():
        positions.sort(key=lambda i: str(records[i]["pickup_datetime"]))
    return dict(sorted(days.items()))


# --------------------------------------------------------------------------- prediction log
def log_object_key(prefix: str, day: date, version: str, seq: int = 0) -> str:
    """Key of a log object in the layout the API writes (M3 brief 3.2)."""
    stamp = f"{day:%Y%m%d}T000000000000Z"
    name = f"{WRITER_ID}-{stamp}-{seq:06d}.jsonl.gz"
    return f"{prefix}/dt={day.isoformat()}/model_version={version}/{name}"


def write_log_day(
    store: DataStore,
    prefix: str,
    day: date,
    records: Sequence[dict[str, Any]],
    predictions: Sequence[tuple[float, float, bool]],
    *,
    model_name: str,
    version: str,
) -> str | None:
    """Write the live records of one pick-up date as one log object; return its key.

    ``predictions`` holds ``(raw, clipped, was_clipped)`` per record. Records are grouped
    into requests of :data:`TRIPS_PER_REQUEST` trips (``request_id`` = date and request
    number, ``trip_index`` = position in the request); ``ts`` is the same for all records of
    the day, so the join pairs records in request order.
    """
    if not records:
        return None
    lines = []
    for i, (record, (raw, clipped, was_clipped)) in enumerate(
        zip(records, predictions, strict=True)
    ):
        entry = {
            "ts": f"{day.isoformat()}T00:00:00+00:00",
            "request_id": f"{day.isoformat()}-{i // TRIPS_PER_REQUEST:05d}",
            "trip_index": i % TRIPS_PER_REQUEST,
            "inputs": record,
            "prediction_raw": float(raw),
            "prediction": float(clipped),
            "clipped": bool(was_clipped),
            "model_name": model_name,
            "model_version": version,
            "traffic_class": "live",
            "writer_id": WRITER_ID,
        }
        lines.append(json.dumps(entry, default=str) + "\n")
    key = log_object_key(prefix, day, version)
    store.write_bytes("predictions", key, gzip.compress("".join(lines).encode("utf-8"), mtime=0))
    return key


@contextmanager
def temporary_store(label: str) -> Iterator[DataStore]:
    """An in-memory :class:`DataStore` that is removed afterwards."""
    store = DataStore.memory(f"/harness-{label}-{uuid.uuid4().hex[:12]}")
    root = store.stage_roots["raw"].rsplit("/", 1)[0]
    try:
        yield store
    finally:
        if store.fs.exists(root):
            store.fs.rm(root, recursive=True)
