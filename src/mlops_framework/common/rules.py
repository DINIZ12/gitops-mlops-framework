"""Record rules that define the evaluation population (report Section 4.4, Table 16).

A trip is valid iff its pick-up lies inside the release month, both timestamps are present,
1 <= duration <= 60 minutes and 0 < trip_distance <= 100 miles. Exact duplicates on the
composite key are removed (keep first) before anything else. All functions are vectorised,
take a frame in the canonical schema and return boolean Series aligned with its index.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from mlops_framework.common.config import RecordRules
from mlops_framework.common.months import Month

PICKUP = "lpep_pickup_datetime"
DROPOFF = "lpep_dropoff_datetime"
DISTANCE = "trip_distance"

#: Composite key of an exact duplicate trip (same as ``configs/data_contract.yaml``).
DUPLICATE_KEY: tuple[str, ...] = (
    "VendorID",
    PICKUP,
    DROPOFF,
    "PULocationID",
    "DOLocationID",
    DISTANCE,
    "total_amount",
)


def duration_minutes(df: pd.DataFrame) -> pd.Series:
    """Drop-off minus pick-up in minutes (float64, NaN where a timestamp is missing)."""
    delta = df[DROPOFF] - df[PICKUP]
    return (delta.dt.total_seconds() / 60.0).astype("float64").rename("duration_min")


def timestamps_present(df: pd.DataFrame) -> pd.Series:
    """Both pick-up and drop-off timestamps are present."""
    return df[PICKUP].notna() & df[DROPOFF].notna()


def in_release_month(df: pd.DataFrame, month: str | Month) -> pd.Series:
    """Pick-up timestamp inside ``[month start, next month start)``; False if missing."""
    start, end = Month.parse(month).bounds()
    pickup = df[PICKUP]
    return ((pickup >= start) & (pickup < end)).fillna(False).astype(bool)


def valid_duration(duration: pd.Series, rules: RecordRules | None = None) -> pd.Series:
    """``min_duration_min <= duration <= max_duration_min`` (NaN is invalid)."""
    r = rules or RecordRules()
    return duration.between(r.min_duration_min, r.max_duration_min, inclusive="both").fillna(False)


def valid_distance(distance: pd.Series, rules: RecordRules | None = None) -> pd.Series:
    """``min_distance_miles < distance <= max_distance_miles`` (NaN is invalid)."""
    r = rules or RecordRules()
    return ((distance > r.min_distance_miles) & (distance <= r.max_distance_miles)).fillna(False)


def duration_distance_mask(df: pd.DataFrame, rules: RecordRules | None = None) -> pd.Series:
    """Duration and distance rules only (timestamps present implied; no month rule)."""
    return (
        timestamps_present(df)
        & valid_duration(duration_minutes(df), rules)
        & valid_distance(df[DISTANCE], rules)
    ).astype(bool)


def valid_trip_mask(
    df: pd.DataFrame, month: str | Month, rules: RecordRules | None = None
) -> pd.Series:
    """All record rules: release month, timestamps present, duration and distance."""
    return (in_release_month(df, month) & duration_distance_mask(df, rules)).astype(bool)


def duplicate_mask(df: pd.DataFrame, key: Sequence[str] = DUPLICATE_KEY) -> pd.Series:
    """True for every repeated row on ``key`` except its first occurrence."""
    return df.duplicated(subset=list(key), keep="first")


def apply_record_rules(
    df: pd.DataFrame,
    month: str | Month,
    rules: RecordRules | None = None,
    key: Sequence[str] = DUPLICATE_KEY,
) -> pd.DataFrame:
    """Drop exact duplicates (keep first), then keep only valid trips. Index is preserved."""
    deduplicated = df.loc[~duplicate_mask(df, key)]
    return deduplicated.loc[valid_trip_mask(deduplicated, month, rules)]
