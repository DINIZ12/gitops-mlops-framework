"""Batch statistics: the single source of the numbers behind validation and profiling.

:func:`compute_batch_stats` takes one monthly batch in the canonical schema (the output of
:func:`~mlops_framework.common.schema.enforce_schema`) and returns the count and the share
(fraction of all batch rows) for every check of the data contract, plus per-column null
counts and the retained shares. Counts are taken on the raw batch (before de-duplication
and before any record rule), as in report Table 16.
"""

from __future__ import annotations

import pandas as pd
from pydantic import BaseModel, ConfigDict

from mlops_framework.common.config import CHECK_NAMES, DataContract
from mlops_framework.common.months import Month
from mlops_framework.common.rules import (
    DISTANCE,
    DROPOFF,
    PICKUP,
    duplicate_mask,
    duration_distance_mask,
    duration_minutes,
    in_release_month,
)


class CountShare(BaseModel):
    """A record count and its share of the batch rows."""

    model_config = ConfigDict(frozen=True)

    count: int
    share: float


class BatchStats(BaseModel):
    """Counts and shares of one batch. Every name in ``CHECK_NAMES`` is a field."""

    model_config = ConfigDict(frozen=True)

    month: str
    contract_version: str
    row_count: int
    columns: list[str]
    null_counts: dict[str, CountShare]

    joint_missing: CountShare
    trip_type_missing: CountShare
    outside_month: CountShare
    non_positive_duration: CountShare
    duration_under_1min: CountShare
    duration_over_60min: CountShare
    zero_distance: CountShare
    distance_over_100: CountShare
    negative_distance_or_null_timestamp: CountShare
    negative_fare: CountShare
    passenger_count_zero: CountShare
    passenger_count_7_9: CountShare
    unknown_zone: CountShare
    duplicates: CountShare

    retained_after_duration_distance: CountShare
    """Trips kept by the duration and distance rules (no month rule, no de-duplication)."""
    retained_after_all_rules: CountShare
    """Trips kept after de-duplication and all record rules (the evaluation population)."""

    def check(self, name: str) -> CountShare:
        """Count/share of a contract check by name."""
        if name not in CHECK_NAMES:
            raise KeyError(f"unknown check {name!r}")
        return getattr(self, name)

    def checks(self) -> dict[str, CountShare]:
        """All contract checks in contract order."""
        return {name: getattr(self, name) for name in CHECK_NAMES}


def compute_batch_stats(df: pd.DataFrame, month: str | Month, contract: DataContract) -> BatchStats:
    """Compute every contract statistic of a canonical-schema batch for release ``month``."""
    cols = contract.columns
    needed = {
        *cols.joint_missing_block,
        *cols.duplicate_key,
        PICKUP,
        DROPOFF,
        DISTANCE,
        "trip_type",
        "fare_amount",
        "passenger_count",
        "PULocationID",
        "DOLocationID",
    }
    absent = sorted(needed - set(df.columns))
    if absent:
        raise ValueError(f"batch lacks columns needed for statistics: {absent}")

    rules = contract.record_rules
    n = len(df)

    def cs(mask: pd.Series) -> CountShare:
        count = int(mask.fillna(False).astype(bool).sum())
        return CountShare(count=count, share=count / n if n else 0.0)

    duration = duration_minutes(df)
    distance = df[DISTANCE]
    pickup_present = df[PICKUP].notna()
    passengers = df["passenger_count"]
    unknown_ids = list(rules.unknown_zone_ids)

    null_counts = {str(c): cs(df[c].isna()) for c in df.columns}
    duplicates = duplicate_mask(df, cols.duplicate_key)
    retained_dd = duration_distance_mask(df, rules)

    return BatchStats(
        month=str(Month.parse(month)),
        contract_version=contract.contract_version,
        row_count=n,
        columns=[str(c) for c in df.columns],
        null_counts=null_counts,
        joint_missing=cs(df[list(cols.joint_missing_block)].isna().all(axis=1)),
        trip_type_missing=cs(df["trip_type"].isna()),
        outside_month=cs(pickup_present & ~in_release_month(df, month)),
        non_positive_duration=cs(duration <= 0),
        duration_under_1min=cs(duration < rules.min_duration_min),
        duration_over_60min=cs(duration > rules.max_duration_min),
        zero_distance=cs(distance == 0),
        distance_over_100=cs(distance > rules.max_distance_miles),
        # The check name is kept for continuity (stored profiles, report Table 16); since
        # contract 1.1.0 it also counts a missing trip_distance, PULocationID or DOLocationID.
        negative_distance_or_null_timestamp=cs(
            (distance < 0)
            | distance.isna()
            | df[PICKUP].isna()
            | df[DROPOFF].isna()
            | df["PULocationID"].isna()
            | df["DOLocationID"].isna()
        ),
        negative_fare=cs(df["fare_amount"] < 0),
        passenger_count_zero=cs(passengers == 0),
        passenger_count_7_9=cs(
            passengers.between(rules.passenger_count_high_min, rules.passenger_count_high_max)
        ),
        unknown_zone=cs(
            df["PULocationID"].isin(unknown_ids) | df["DOLocationID"].isin(unknown_ids)
        ),
        duplicates=cs(duplicates),
        retained_after_duration_distance=cs(retained_dd),
        retained_after_all_rules=cs(retained_dd & in_release_month(df, month) & ~duplicates),
    )
