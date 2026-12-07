"""Shared feature derivation (report Sections 4.5, 4.6, 5.5).

Two entry points share one code path (:func:`derive_features`) for steps 5-6 of the
preprocessing sequence, so training and serving cannot drift apart:

* :func:`build_training_table` -- raw (or validated) monthly batch -> feature table with
  model inputs, target and analysis columns, after schema enforcement, de-duplication and
  the record rules of :mod:`mlops_framework.common.rules`;
* :func:`build_serving_frame` -- request fields -> the model inputs only (no target, no row
  filtering), for one trip or a batch.

Missing-block indicator. In training, ``missing_block`` is 1 when every column of the
contract's joint missing block (passenger_count, RatecodeID, payment_type,
store_and_fwd_flag, congestion_surcharge) is null in the raw record. A request carries only
two of these fields, so in serving it is 1 when both ``passenger_count`` and ``RatecodeID``
are null. Both sides call :func:`joint_missing_indicator` with the block columns they have;
they agree on every record where the five columns are null together, which is the observed
reporting pattern (see ``docs/issues/features.md`` for the measured disagreement).
The indicator uses the raw nulls, before passenger counts 0 and 7-9 are recoded to missing.

Calendar. ``is_holiday`` uses the ``holidays`` package calendar for the United States with
the New York subdivision (federal and NY state public holidays, including observed days,
e.g. Lincoln's Birthday, Election Day). Timestamps are naive New York local time.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from typing import Literal

import holidays
import numpy as np
import pandas as pd

from mlops_framework.common.config import DataContract, RecordRules
from mlops_framework.common.months import Month
from mlops_framework.common.rules import (
    DISTANCE,
    DUPLICATE_KEY,
    PICKUP,
    duplicate_mask,
    duration_minutes,
    in_release_month,
    timestamps_present,
    valid_distance,
    valid_duration,
)
from mlops_framework.common.schema import (
    DATETIME_DTYPE,
    SOURCE_TIMEZONE,
    STRING_DTYPE,
    SchemaNote,
    enforce_schema,
)
from mlops_framework.features.columns import (
    FEATURE_TABLE_COLUMNS,
    HOUR_BANDS,
    MODEL_INPUTS_A,
    MODEL_INPUTS_B,
    OPTIONAL_REQUEST_FIELDS,
    REQUEST_FIELDS,
    REQUIRED_REQUEST_FIELDS,
    TARGET,
    UNKNOWN,
)
from mlops_framework.features.zones import borough_of, centroid_distance_miles

#: Joint missing block of the data contract (``columns.joint_missing_block``).
JOINT_MISSING_BLOCK: tuple[str, ...] = (
    "passenger_count",
    "RatecodeID",
    "payment_type",
    "store_and_fwd_flag",
    "congestion_surcharge",
)
#: The part of the joint block that a serving request can carry.
SERVING_MISSING_BLOCK: tuple[str, ...] = tuple(
    c for c in JOINT_MISSING_BLOCK if c in OPTIONAL_REQUEST_FIELDS
)
#: Sequential record filters of :func:`build_training_table`; each dropped row is counted
#: once, under the first filter it fails.
DROP_REASONS: tuple[str, ...] = (
    "duplicates",
    "missing_timestamp",
    "outside_month",
    "duration_out_of_range",
    "distance_out_of_range",
)

_HOUR_BAND_BY_HOUR = np.array(
    [name for name, low, high in HOUR_BANDS for _ in range(low, high + 1)], dtype=object
)
_REQUEST_INT_DTYPES = {
    "PULocationID": "Int32",
    "DOLocationID": "Int32",
    "VendorID": "Int32",
    "passenger_count": "Int64",
    "RatecodeID": "Int64",
    "trip_type": "Int64",
}

Variant = Literal["a", "b"]


# --------------------------------------------------------------------------- transformations
def hour_band(hour: pd.Series) -> pd.Series:
    """Hour band of a pick-up hour 0-23 (night, morning_peak, midday, evening_peak, evening)."""
    values = hour.to_numpy(dtype="int64")
    if values.size and (values.min() < 0 or values.max() > 23):
        raise ValueError("pick-up hour outside 0..23")
    return pd.Series(_HOUR_BAND_BY_HOUR[values], index=hour.index, dtype=STRING_DTYPE)


@cache
def _holiday_dates(years: tuple[int, ...]) -> pd.DatetimeIndex:
    calendar = holidays.country_holidays("US", subdiv="NY", years=list(years))
    return pd.DatetimeIndex(sorted(pd.Timestamp(day) for day in calendar))


def holiday_flag(timestamps: pd.Series) -> pd.Series:
    """1 when the (local) calendar day is a US/NY public holiday, else 0 (int64)."""
    days = timestamps.dt.normalize()
    years = tuple(sorted({int(y) for y in timestamps.dt.year.dropna().unique()}))
    flag = days.isin(_holiday_dates(years)) if years else pd.Series(False, index=days.index)
    return flag.astype("int64")


def to_category(codes: pd.Series) -> pd.Series:
    """Integer codes as strings (``1`` -> ``"1"``); missing -> ``"unknown"``."""
    return codes.astype("Int64").astype(STRING_DTYPE).fillna(UNKNOWN)


def recode_passenger_count(counts: pd.Series, rules: RecordRules | None = None) -> pd.Series:
    """Passenger count as float64; 0 and ``high_min..high_max`` (7-9) become NaN."""
    r = rules or RecordRules()
    values = pd.Series(
        counts.to_numpy(dtype="float64", na_value=np.nan), index=counts.index, dtype="float64"
    )
    invalid = (values == 0) | values.between(r.passenger_count_high_min, r.passenger_count_high_max)
    return values.mask(invalid)


def joint_missing_indicator(frame: pd.DataFrame, columns: Sequence[str]) -> pd.Series:
    """1 where every column of ``columns`` is null, else 0 (int64)."""
    if not columns:
        raise ValueError("the missing-block indicator needs at least one column")
    return frame[list(columns)].isna().all(axis=1).astype("int64").rename("missing_block")


def derive_features(
    view: pd.DataFrame, missing_block: pd.Series, rules: RecordRules | None = None
) -> pd.DataFrame:
    """Steps 5-6 of the preprocessing sequence on a request-shaped frame.

    ``view`` has the :data:`REQUEST_FIELDS` with canonical dtypes (pick-up as naive
    ``datetime64``, ids ``Int32``, codes ``Int64``, distance ``float64``). Returns the
    variant (a) inputs plus ``centroid_distance`` (the variant (b) distance), with the
    dtype contract of :mod:`mlops_framework.features.columns`.
    """
    pickup = view["pickup_datetime"]
    if pickup.isna().any():
        raise ValueError("pickup_datetime must not be missing")
    hour = pickup.dt.hour.astype("int64")
    day_of_week = pickup.dt.day_of_week.astype("int64")
    pu = to_category(view["PULocationID"])
    do = to_category(view["DOLocationID"])
    features = pd.DataFrame(
        {
            "PULocationID": pu,
            "DOLocationID": do,
            "zone_pair": (pu + "_" + do).astype(STRING_DTYPE),
            "trip_distance": view["trip_distance"].astype("float64"),
            "pickup_hour": hour,
            "hour_band": hour_band(hour),
            "day_of_week": day_of_week,
            "is_weekend": (day_of_week >= 5).astype("int64"),
            "is_holiday": holiday_flag(pickup),
            "passenger_count": recode_passenger_count(view["passenger_count"], rules),
            "RatecodeID": to_category(view["RatecodeID"]),
            "trip_type": to_category(view["trip_type"]),
            "VendorID": to_category(view["VendorID"]),
            "missing_block": missing_block.astype("int64"),
            "centroid_distance": centroid_distance_miles(
                view["PULocationID"], view["DOLocationID"]
            ),
        },
        index=view.index,
    )
    return features


# --------------------------------------------------------------------------- training side
@dataclass(frozen=True)
class TrainingTable:
    """Feature table of one release month and the record counts behind it."""

    frame: pd.DataFrame
    month: Month
    rows_in: int
    drops: dict[str, int]
    schema_notes: list[SchemaNote] = field(default_factory=list)

    @property
    def rows_out(self) -> int:
        return len(self.frame)

    @property
    def retained_share(self) -> float:
        return self.rows_out / self.rows_in if self.rows_in else 0.0

    def summary(self) -> dict[str, object]:
        """JSON-serialisable counts."""
        return {
            "month": str(self.month),
            "rows_in": self.rows_in,
            "rows_out": self.rows_out,
            "retained_share": self.retained_share,
            "drops": dict(self.drops),
        }


def build_training_table(
    batch: pd.DataFrame,
    month: str | Month,
    *,
    contract: DataContract | None = None,
) -> TrainingTable:
    """Raw or validated monthly batch -> feature table (model inputs, target, analysis).

    Sequence: enforce the canonical schema (idempotent on a validated batch); drop exact
    duplicates (keep first); drop rows with a missing timestamp; drop pick-ups outside the
    release month; compute ``duration_min``; drop durations outside [1, 60] minutes; drop
    distances outside (0, 100] miles; derive the features. The retained rows are exactly
    those of :func:`mlops_framework.common.rules.apply_record_rules`.

    Raises:
        SchemaError: the batch violates the canonical schema.
    """
    release = Month.parse(month)
    rules = contract.record_rules if contract else RecordRules()
    key = tuple(contract.columns.duplicate_key) if contract else DUPLICATE_KEY
    block = tuple(contract.columns.joint_missing_block) if contract else JOINT_MISSING_BLOCK

    rows_in = len(batch)
    schema = enforce_schema(batch)
    df = schema.frame
    drops: dict[str, int] = {}

    def keep(mask: pd.Series, reason: str) -> None:
        nonlocal df
        drops[reason] = int((~mask).sum())
        df = df.loc[mask]

    keep(~duplicate_mask(df, key), "duplicates")
    keep(timestamps_present(df), "missing_timestamp")
    keep(in_release_month(df, release), "outside_month")
    keep(valid_duration(duration_minutes(df), rules), "duration_out_of_range")
    keep(valid_distance(df[DISTANCE], rules), "distance_out_of_range")

    view = _training_view(df)
    features = derive_features(view, joint_missing_indicator(df, block), rules)
    pickup = view["pickup_datetime"]
    analysis = pd.DataFrame(
        {
            TARGET: duration_minutes(df),
            "pickup_datetime": pickup,
            "release_month": pd.Series(str(release), index=df.index, dtype=STRING_DTYPE),
            "month": pickup.dt.month.astype("int64"),
            "pickup_borough": borough_of(df["PULocationID"]),
            "log_trip_distance": np.log(df[DISTANCE].astype("float64")),
        },
        index=df.index,
    )
    table = pd.concat([features, analysis], axis=1)[list(FEATURE_TABLE_COLUMNS)]
    return TrainingTable(
        frame=table.reset_index(drop=True),
        month=release,
        rows_in=rows_in,
        drops=drops,
        schema_notes=schema.notes,
    )


def _training_view(canonical: pd.DataFrame) -> pd.DataFrame:
    """Request-shaped view of canonical trip records (pick-up renamed, other fields as-is)."""
    view = canonical[[PICKUP, *REQUEST_FIELDS[1:]]].rename(columns={PICKUP: "pickup_datetime"})
    return view.astype({"pickup_datetime": DATETIME_DTYPE})


# --------------------------------------------------------------------------- serving side
RequestInput = pd.DataFrame | Mapping[str, object] | Sequence[Mapping[str, object]]


def build_serving_frame(requests: RequestInput, *, variant: Variant = "a") -> pd.DataFrame:
    """Request fields -> model-input frame (:data:`MODEL_INPUTS_A` or ``_B``), no target.

    ``requests`` is a DataFrame, one mapping (a single trip) or a sequence of mappings with
    the :data:`REQUEST_FIELDS`; the optional fields (passenger_count, RatecodeID,
    trip_type) may be absent or null. Other fields are ignored. Rows are never filtered;
    a DataFrame keeps its index. Tz-aware pick-up times are converted to New York time.

    Raises:
        ValueError: a required field is absent, a pick-up time is missing, or a value
            cannot be cast (e.g. a non-integral code).
    """
    if isinstance(requests, pd.DataFrame):
        frame = requests
    elif isinstance(requests, Mapping):
        frame = pd.DataFrame([dict(requests)])
    else:
        frame = pd.DataFrame([dict(r) for r in requests])
    missing = [c for c in REQUIRED_REQUEST_FIELDS if c not in frame.columns]
    if missing:
        raise ValueError(f"request lacks required fields {missing}")

    view = _serving_view(frame)
    block = joint_missing_indicator(view, SERVING_MISSING_BLOCK)
    features = derive_features(view, block)
    columns = MODEL_INPUTS_A if variant == "a" else MODEL_INPUTS_B
    return features[list(columns)]


def _serving_view(frame: pd.DataFrame) -> pd.DataFrame:
    columns: dict[str, pd.Series] = {}
    for name in REQUEST_FIELDS:
        raw = (
            frame[name]
            if name in frame.columns
            else pd.Series([None] * len(frame), index=frame.index, dtype=object)
        )
        if name == "pickup_datetime":
            columns[name] = _naive_local(raw)
        elif name == "trip_distance":
            columns[name] = _numeric(raw, name).astype("float64")
        else:
            columns[name] = _integer(raw, name, _REQUEST_INT_DTYPES[name])
    return pd.DataFrame(columns, index=frame.index)


def _numeric(raw: pd.Series, name: str) -> pd.Series:
    if raw.isna().all():
        return pd.Series(np.nan, index=raw.index, dtype="float64")
    try:
        return pd.to_numeric(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name}: non-numeric value ({exc})") from exc


def _integer(raw: pd.Series, name: str, dtype: str) -> pd.Series:
    numeric = _numeric(raw, name)
    try:
        return numeric.astype(dtype)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name}: values must be integral codes ({exc})") from exc


def _naive_local(raw: pd.Series) -> pd.Series:
    """Pick-up times as naive New York local ``datetime64[us]``.

    A datetime column is used as is (a tz-aware one is converted to New York time). Any
    other column is parsed element by element: strings as ISO 8601, so one batch may mix
    precisions (whole and fractional seconds), naive values and values with different UTC
    offsets; every value that carries an offset is converted to New York local time.
    """
    if pd.api.types.is_datetime64_any_dtype(raw.dtype):
        parsed = raw
    else:
        parsed = pd.Series(
            [_naive_local_scalar(v) for v in raw], index=raw.index, dtype=DATETIME_DTYPE
        )
    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        parsed = parsed.dt.tz_convert(SOURCE_TIMEZONE).dt.tz_localize(None)
    return parsed.astype(DATETIME_DTYPE)


def _naive_local_scalar(value: object) -> object:
    """One pick-up value (ISO 8601 string, datetime or missing) as naive New York time."""
    if value is None or value is pd.NaT or (isinstance(value, float) and np.isnan(value)):
        return pd.NaT
    try:
        ts = (
            pd.to_datetime(value, format="ISO8601")
            if isinstance(value, str)
            else pd.Timestamp(value)
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"pickup_datetime: unparseable timestamp {value!r} ({exc})") from exc
    if ts is pd.NaT:
        return pd.NaT
    if ts.tzinfo is not None:
        ts = ts.tz_convert(SOURCE_TIMEZONE).tz_localize(None)
    return ts
