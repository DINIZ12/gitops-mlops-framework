from __future__ import annotations

import json

import pandas as pd
import pytest

from mlops_framework.common.config import CHECK_NAMES
from mlops_framework.common.months import Month
from mlops_framework.common.rules import PICKUP
from mlops_framework.common.schema import enforce_schema
from mlops_framework.common.stats import BatchStats, CountShare, compute_batch_stats
from synth import expected_count, make_raw_batch

SHARES = {
    "null_share": 0.08,
    "trip_type_extra_null_share": 0.001,
    "outside_month_share": 0.002,
    "non_positive_share": 0.003,
    "short_share": 0.02,
    "long_share": 0.01,
    "zero_distance_share": 0.04,
    "far_distance_share": 0.001,
    "negative_distance_share": 0.0005,
    "null_timestamp_share": 0.0005,
    "negative_fare_share": 0.004,
    "passenger_zero_share": 0.006,
    "passenger_high_share": 0.0015,
    "unknown_zone_share": 0.012,
    "duplicate_share": 0.003,
}
N = 10_000


@pytest.fixture(scope="module", params=["2023", "2025", "2026"])
def stats(request: pytest.FixtureRequest, contract) -> BatchStats:
    raw = make_raw_batch("2024-06", n=N, seed=7, era=request.param, **SHARES)
    frame, _ = enforce_schema(raw)
    return compute_batch_stats(frame, "2024-06", contract)


def c(share_name: str) -> int:
    return expected_count(SHARES[share_name], N)


def test_exact_counts(stats: BatchStats) -> None:
    expected = {
        "joint_missing": c("null_share"),
        "trip_type_missing": c("null_share") + c("trip_type_extra_null_share"),
        "outside_month": c("outside_month_share"),
        "non_positive_duration": c("non_positive_share"),
        "duration_under_1min": c("non_positive_share") + c("short_share"),
        "duration_over_60min": c("long_share"),
        "zero_distance": c("zero_distance_share"),
        "distance_over_100": c("far_distance_share"),
        "negative_distance_or_null_timestamp": c("negative_distance_share")
        + c("null_timestamp_share"),
        "negative_fare": c("negative_fare_share"),
        "passenger_count_zero": c("passenger_zero_share"),
        "passenger_count_7_9": c("passenger_high_share"),
        "unknown_zone": c("unknown_zone_share"),
        "duplicates": c("duplicate_share"),
    }
    assert {k: v.count for k, v in stats.checks().items()} == expected
    for name, value in stats.checks().items():
        assert value.share == pytest.approx(expected[name] / N), name


def test_retained_shares(stats: BatchStats) -> None:
    dropped_dd = (
        c("non_positive_share")
        + c("short_share")
        + c("long_share")
        + c("zero_distance_share")
        + c("far_distance_share")
        + c("negative_distance_share")
        + c("null_timestamp_share")
    )
    assert stats.retained_after_duration_distance.count == N - dropped_dd
    assert stats.retained_after_all_rules.count == (
        N - dropped_dd - c("outside_month_share") - c("duplicate_share")
    )


def test_null_counts_per_column(stats: BatchStats) -> None:
    for column in ["passenger_count", "RatecodeID", "payment_type", "store_and_fwd_flag"]:
        assert stats.null_counts[column].count == c("null_share")
    assert stats.null_counts["congestion_surcharge"].count == c("null_share")
    assert stats.null_counts["lpep_dropoff_datetime"].count == c("null_timestamp_share")
    assert stats.null_counts["trip_distance"].count == 0
    assert stats.null_counts["ehail_fee"].share == 1.0
    assert set(stats.null_counts) == set(stats.columns)


def test_metadata_and_accessors(stats: BatchStats, contract) -> None:
    assert stats.row_count == N
    assert stats.month == "2024-06"
    assert stats.contract_version == contract.contract_version
    assert list(stats.checks()) == list(CHECK_NAMES)
    assert stats.check("duplicates") == stats.duplicates
    with pytest.raises(KeyError):
        stats.check("nope")


def test_json_roundtrip(stats: BatchStats) -> None:
    text = stats.model_dump_json()
    data = json.loads(text)
    assert data["joint_missing"]["count"] == c("null_share")
    assert BatchStats.model_validate_json(text) == stats


def test_joint_block_needs_all_five_columns(contract) -> None:
    raw = make_raw_batch("2024-06", n=1000, seed=8, null_share=0.0)
    frame, _ = enforce_schema(raw)
    # Only four of the five block columns missing in the first 50 rows: not a joint block.
    idx = frame.index[:50]
    for column in ["passenger_count", "RatecodeID", "payment_type", "store_and_fwd_flag"]:
        frame.loc[idx, column] = pd.NA
    stats = compute_batch_stats(frame, "2024-06", contract)
    assert stats.joint_missing.count == 0
    assert stats.null_counts["passenger_count"].count == 50
    frame.loc[idx, "congestion_surcharge"] = float("nan")
    assert compute_batch_stats(frame, "2024-06", contract).joint_missing.count == 50


def test_null_pickup_is_not_counted_outside_month(contract) -> None:
    frame, _ = enforce_schema(make_raw_batch("2024-06", n=500, seed=9, outside_month_share=0.0))
    frame.loc[frame.index[:3], PICKUP] = pd.NaT
    stats = compute_batch_stats(frame, Month(2024, 6), contract)
    assert stats.outside_month.count == 0
    assert stats.negative_distance_or_null_timestamp.count == 3


def test_missing_distance_or_zone_counts_as_a_core_field_failure(contract) -> None:
    frame, _ = enforce_schema(make_raw_batch("2024-06", n=500, seed=9))
    base = compute_batch_stats(frame, Month(2024, 6), contract)
    assert base.negative_distance_or_null_timestamp.count == 0
    frame.loc[frame.index[:4], "trip_distance"] = float("nan")
    frame.loc[frame.index[2:6], "PULocationID"] = pd.NA  # rows 2-3 overlap: counted once
    frame.loc[frame.index[10], "DOLocationID"] = pd.NA
    stats = compute_batch_stats(frame, Month(2024, 6), contract)
    assert stats.negative_distance_or_null_timestamp.count == 7
    assert stats.zero_distance.count == base.zero_distance.count


def test_empty_batch(contract) -> None:
    frame, _ = enforce_schema(make_raw_batch("2024-06", n=100).iloc[0:0])
    stats = compute_batch_stats(frame, "2024-06", contract)
    assert stats.row_count == 0
    assert stats.joint_missing == CountShare(count=0, share=0.0)


def test_missing_needed_column_raises(contract) -> None:
    frame, _ = enforce_schema(make_raw_batch("2024-06", n=100))
    with pytest.raises(ValueError, match="trip_type"):
        compute_batch_stats(frame.drop(columns=["trip_type"]), "2024-06", contract)
