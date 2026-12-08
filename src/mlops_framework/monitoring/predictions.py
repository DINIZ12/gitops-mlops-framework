"""Reading the prediction log written by the model API (M3 brief 3.2, decision D12).

Layout in the stage ``predictions``::

    <prefix>/dt=<pick-up date YYYY-MM-DD>/model_version=<v>/<writer>-<UTC stamp>-<seq>.jsonl.gz

Each object is gzip-compressed JSON lines, one record per trip, with ``ts``, ``request_id``,
``trip_index``, ``inputs`` (the eight request fields), ``prediction_raw``, ``prediction``,
``clipped``, ``model_name``, ``model_version``, ``traffic_class`` and ``writer_id``. The
partition date is the date part of ``inputs.pickup_datetime`` as sent, so the records of a
range of pick-up dates are the objects of the partitions of those dates.

Warm-up records (``traffic_class == "warmup"``, case-insensitive) are left out of every
metric; a record without the field counts as live. A line that is not a JSON object with an
``inputs`` object, a numeric ``prediction`` and a ``model_version`` counts as unparsed; an
object that is not valid gzip counts as unreadable (its lines are not counted).

The log is written at least once: after an upload with an unclear outcome a batch can be
stored twice under two keys. A record is identified by (``writer_id``, ``request_id``,
``trip_index``), or by (``request_id``, ``trip_index``) when it has no ``writer_id`` (older
format); records with the same identity are kept once, the first in key order, and the
others are counted as ``duplicates_dropped``. A record without ``request_id`` is never
treated as a duplicate.
"""

from __future__ import annotations

import gzip
import json
import zlib
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import pandas as pd

from mlops_framework.common.storage import DataStore
from mlops_framework.features.columns import REQUEST_FIELDS

#: Columns of :attr:`PredictionLogBatch.frame` besides the request fields.
RECORD_COLUMNS: tuple[str, ...] = (
    "pickup_date",
    "ts",
    "request_id",
    "trip_index",
    "model_version",
    "prediction",
    "prediction_raw",
    "traffic_class",
    "writer_id",
)
WARMUP = "warmup"


@dataclass
class PredictionLogBatch:
    """Live records of a range of pick-up dates plus the counts of what was read."""

    frame: pd.DataFrame
    start: date
    end: date
    objects: int = 0
    records: int = 0
    warmup_excluded: int = 0
    unparsed: int = 0
    unreadable_objects: int = 0
    duplicates_dropped: int = 0
    keys: list[str] = field(default_factory=list)

    @property
    def live(self) -> int:
        """Number of live records (rows of :attr:`frame`)."""
        return len(self.frame)

    def counts(self) -> dict[str, Any]:
        """JSON-serialisable counts."""
        return {
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "objects": self.objects,
            "records": self.records,
            "live_records": self.live,
            "warmup_records_excluded": self.warmup_excluded,
            "unparsed_records": self.unparsed,
            "unreadable_objects": self.unreadable_objects,
            "duplicates_dropped": self.duplicates_dropped,
        }


def partition_prefix(prefix: str, day: date) -> str:
    """Key prefix of one pick-up date's partition."""
    return f"{prefix}/dt={day.isoformat()}/"


def days(start: date, end: date) -> list[date]:
    """Dates of the half-open range ``[start, end)``."""
    return [start + timedelta(days=i) for i in range((end - start).days)]


def list_log_objects(store: DataStore, prefix: str, start: date, end: date) -> list[str]:
    """Keys of the log objects with pick-up dates in ``[start, end)``, sorted."""
    keys: list[str] = []
    for day in days(start, end):
        keys.extend(
            k
            for k in store.list_keys("predictions", partition_prefix(prefix, day))
            if k.endswith(".jsonl.gz")
        )
    return sorted(keys)


def parse_record(line: str, pickup_date: str) -> dict[str, Any] | None:
    """One log line as a flat row, or ``None`` when it is not a usable record."""
    try:
        record = json.loads(line)
    except json.JSONDecodeError:
        return None
    if not isinstance(record, dict):
        return None
    inputs = record.get("inputs")
    prediction = record.get("prediction")
    version = record.get("model_version")
    if (
        not isinstance(inputs, dict)
        or isinstance(prediction, bool)
        or not isinstance(prediction, int | float)
        or version is None
        or "pickup_datetime" not in inputs
    ):
        return None
    row = {name: inputs.get(name) for name in REQUEST_FIELDS}
    row.update(
        {
            "pickup_date": pickup_date,
            "ts": record.get("ts"),
            "request_id": record.get("request_id"),
            "trip_index": record.get("trip_index"),
            "model_version": str(version),
            "prediction": float(prediction),
            "prediction_raw": record.get("prediction_raw"),
            "traffic_class": record.get("traffic_class"),
            "writer_id": record.get("writer_id"),
        }
    )
    return row


def record_identity(row: dict[str, Any]) -> tuple[Any, ...] | None:
    """Identity of a logged prediction for de-duplication (``None``: not de-duplicated)."""
    if row.get("request_id") is None:
        return None
    writer = row.get("writer_id")
    request_trip = (str(row["request_id"]), str(row.get("trip_index")))
    return ("writer", str(writer), *request_trip) if writer is not None else request_trip


def _pickup_date_of(key: str, prefix: str) -> str:
    part = key[len(prefix) + 1 :].split("/", 1)[0]
    return part.removeprefix("dt=")


def read_prediction_log(
    store: DataStore, prefix: str, start: date, end: date
) -> PredictionLogBatch:
    """Live records with pick-up dates in ``[start, end)`` (warm-up records left out)."""
    batch = PredictionLogBatch(frame=empty_log_frame(), start=start, end=end)
    rows: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for key in list_log_objects(store, prefix, start, end):
        batch.objects += 1
        batch.keys.append(key)
        try:
            text = gzip.decompress(store.read_bytes("predictions", key)).decode("utf-8")
        except (OSError, EOFError, zlib.error, UnicodeDecodeError):
            batch.unreadable_objects += 1
            continue
        pickup_date = _pickup_date_of(key, prefix)
        for line in text.splitlines():
            if not line.strip():
                continue
            row = parse_record(line, pickup_date)
            if row is None:
                batch.unparsed += 1
                continue
            identity = record_identity(row)
            if identity is not None:
                if identity in seen:
                    batch.duplicates_dropped += 1
                    continue
                seen.add(identity)
            batch.records += 1
            if str(row["traffic_class"] or "").lower() == WARMUP:
                batch.warmup_excluded += 1
                continue
            rows.append(row)
    if rows:
        frame = pd.DataFrame(rows, columns=[*REQUEST_FIELDS, *RECORD_COLUMNS])
        batch.frame = frame.astype(
            {
                "pickup_date": "str",
                "model_version": "str",
                "prediction": "float64",
            }
        )
    return batch


def empty_log_frame() -> pd.DataFrame:
    """A log frame without rows (same columns as a read one)."""
    frame = pd.DataFrame({c: pd.Series([], dtype=object) for c in REQUEST_FIELDS})
    for c in RECORD_COLUMNS:
        frame[c] = pd.Series([], dtype="float64" if c == "prediction" else object)
    return frame


def log_model_inputs(frame: pd.DataFrame) -> pd.DataFrame:
    """Model-input representation (variant a) of the logged request fields.

    Same code path as serving: :func:`~mlops_framework.features.build_serving_frame`. The
    zone reference it needs ships with the package (``features/data``), as in the API image.
    """
    from mlops_framework.features.transform import build_serving_frame

    return build_serving_frame(frame.loc[:, list(REQUEST_FIELDS)], variant="a")
