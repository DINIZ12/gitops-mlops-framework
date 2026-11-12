"""Training entry point: record rules, drop counts, derived columns, determinism."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

from mlops_framework.common.config import DataContract
from mlops_framework.common.rules import apply_record_rules, duration_minutes
from mlops_framework.common.schema import STRING_DTYPE, SchemaError, enforce_schema
from mlops_framework.features import (
    DROP_REASONS,
    FEATURE_TABLE_COLUMNS,
    JOINT_MISSING_BLOCK,
    TARGET,
    build_training_table,
)
from mlops_framework.features.columns import (
    CATEGORICAL_FEATURES,
    FLOAT_FEATURES,
    INT_FEATURES,
)
from synth import expected_count, make_raw_batch

MONTH = "2024-03"
PU, DO = "lpep_pickup_datetime", "lpep_dropoff_datetime"
CLEAN = {
    "null_share": 0.0,
    "outside_month_share": 0.0,
    "non_positive_share": 0.0,
    "short_share": 0.0,
    "long_share": 0.0,
    "zero_distance_share": 0.0,
    "far_distance_share": 0.0,
    "negative_fare_share": 0.0,
    "passenger_zero_share": 0.0,
    "passenger_high_share": 0.0,
    "unknown_zone_share": 0.0,
}


def _clean_batch(n: int = 30, seed: int = 3) -> pd.DataFrame:
    return make_raw_batch(MONTH, n=n, seed=seed, **CLEAN)


def _set_trip(
    frame: pd.DataFrame, row: int, pickup: str, minutes: float | None, distance: float
) -> None:
    start = pd.Timestamp(pickup)
    frame.loc[row, PU] = start
    frame.loc[row, DO] = pd.NaT if minutes is None else start + pd.Timedelta(minutes=minutes)
    frame.loc[row, "trip_distance"] = distance


def test_record_rules_at_their_boundaries() -> None:
    batch = _clean_batch()
    mid = "2024-03-10 12:00:00"
    cases = [
        (mid, 1.0, 2.0, True),  # duration exactly 1 min
        (mid, 59 / 60, 2.0, False),  # just under 1 min
        (mid, 60.0, 2.0, True),  # exactly 60 min
        (mid, 60 + 1 / 60, 2.0, False),  # just over 60 min
        (mid, 0.0, 2.0, False),  # non-positive
        (mid, 10.0, 0.0, False),  # zero distance
        (mid, 10.0, 0.01, True),
        (mid, 10.0, 100.0, True),  # distance exactly 100
        (mid, 10.0, 100.01, False),
        (mid, 10.0, np.nan, False),  # missing distance
        ("2024-03-01 00:00:00", 10.0, 2.0, True),  # first instant of the month
        ("2024-02-29 23:59:59", 10.0, 2.0, False),  # previous month
        ("2024-03-31 23:59:59", 10.0, 2.0, True),  # last second; drop-off in April is fine
        ("2024-04-01 00:00:00", 10.0, 2.0, False),  # next month
        (mid, None, 2.0, False),  # missing drop-off
    ]
    for row, (pickup, minutes, distance, _) in enumerate(cases):
        _set_trip(batch, row, pickup, minutes, distance)
    # Row 16 is an exact copy of row 15.
    batch.loc[16] = batch.loc[15]

    table = build_training_table(batch, MONTH)

    assert table.drops == {
        "duplicates": 1,
        "missing_timestamp": 1,
        "outside_month": 2,
        "duration_out_of_range": 3,
        "distance_out_of_range": 3,
    }
    assert tuple(table.drops) == DROP_REASONS
    assert table.rows_in == 30
    assert table.rows_out == 30 - 10
    durations = table.frame[TARGET]
    assert {1.0, 60.0} <= set(durations.round(6))
    assert {0.01, 100.0} <= set(table.frame["trip_distance"])


def test_drops_match_injected_anomalies() -> None:
    n = 5000
    shares = {
        "outside_month_share": 0.004,
        "non_positive_share": 0.002,
        "short_share": 0.02,
        "long_share": 0.01,
        "zero_distance_share": 0.05,
        "far_distance_share": 0.001,
        "null_timestamp_share": 0.001,
        "duplicate_share": 0.003,
    }
    batch = make_raw_batch(MONTH, n=n, seed=11, **shares)
    table = build_training_table(batch, MONTH)

    count = {k: expected_count(v, n) for k, v in shares.items()}
    assert table.drops == {
        "duplicates": count["duplicate_share"],
        "missing_timestamp": count["null_timestamp_share"],
        "outside_month": count["outside_month_share"],
        "duration_out_of_range": count["non_positive_share"]
        + count["short_share"]
        + count["long_share"],
        "distance_out_of_range": count["zero_distance_share"] + count["far_distance_share"],
    }
    assert table.rows_out == n - sum(table.drops.values())
    assert table.retained_share == pytest.approx(table.rows_out / n)


def test_retained_rows_equal_the_common_record_rules() -> None:
    batch = make_raw_batch(MONTH, n=3000, seed=5, duplicate_share=0.01, null_timestamp_share=0.002)
    table = build_training_table(batch, MONTH)
    expected = apply_record_rules(enforce_schema(batch).frame, MONTH)
    np.testing.assert_array_equal(
        table.frame["pickup_datetime"].to_numpy(), expected[PU].to_numpy()
    )
    np.testing.assert_allclose(table.frame[TARGET], duration_minutes(expected))


@pytest.mark.parametrize("era", ["2023", "2025", "2026"])
def test_columns_and_dtype_contract(era: str) -> None:
    batch = make_raw_batch(MONTH, n=2000, seed=7, era=era)
    frame = build_training_table(batch, MONTH).frame
    assert tuple(frame.columns) == FEATURE_TABLE_COLUMNS
    for column in CATEGORICAL_FEATURES:
        assert frame[column].dtype == STRING_DTYPE, column
        assert frame[column].notna().all(), column
    for column in FLOAT_FEATURES:
        assert frame[column].dtype == np.dtype("float64"), column
    for column in INT_FEATURES:
        assert frame[column].dtype == np.dtype("int64"), column
    assert frame["pickup_borough"].dtype == STRING_DTYPE
    assert frame["release_month"].eq(MONTH).all()
    assert frame["month"].eq(3).all()
    assert frame.index.equals(pd.RangeIndex(len(frame)))


def test_derived_columns() -> None:
    batch = make_raw_batch(MONTH, n=2000, seed=8)
    frame = build_training_table(batch, MONTH).frame
    pickup = frame["pickup_datetime"]
    assert (frame["pickup_hour"] == pickup.dt.hour).all()
    assert (frame["day_of_week"] == pickup.dt.day_of_week).all()
    assert (frame["is_weekend"] == (pickup.dt.day_of_week >= 5).astype("int64")).all()
    assert (frame["zone_pair"] == frame["PULocationID"] + "_" + frame["DOLocationID"]).all()
    np.testing.assert_allclose(frame["log_trip_distance"], np.log(frame["trip_distance"]))
    assert frame[TARGET].between(1, 60).all()
    assert frame["trip_distance"].gt(0).all()
    assert set(frame["hour_band"]) <= {"night", "morning_peak", "midday", "evening_peak", "evening"}


def test_missing_values_and_passenger_rules() -> None:
    batch = make_raw_batch(
        MONTH,
        n=4000,
        seed=9,
        null_share=0.1,
        passenger_zero_share=0.01,
        passenger_high_share=0.005,
        unknown_zone_share=0.02,
    )
    frame = build_training_table(batch, MONTH).frame
    block = frame["missing_block"] == 1
    assert block.any()
    assert frame.loc[block, "RatecodeID"].eq("unknown").all()
    assert frame.loc[block, "trip_type"].eq("unknown").all()
    assert frame.loc[block, "passenger_count"].isna().all()
    assert frame.loc[~block, "RatecodeID"].ne("unknown").all()
    # passenger counts 0 and 7-9 are missing, but they do not set the block indicator
    raw_counts = enforce_schema(batch).frame["passenger_count"]
    assert ((raw_counts == 0) | raw_counts.between(7, 9)).sum() > 0
    present = frame.loc[~block, "passenger_count"]
    assert present.isna().sum() > 0
    assert present.dropna().between(1, 6).all()
    # zones without a lookup borough / geometry
    unknown_pu = frame["PULocationID"].isin(["264", "265"])
    assert unknown_pu.any()
    assert set(frame.loc[unknown_pu, "pickup_borough"]) <= {"Unknown", "N/A"}
    unknown_any = unknown_pu | frame["DOLocationID"].isin(["264", "265"])
    assert frame.loc[unknown_any, "centroid_distance"].isna().all()
    assert frame.loc[~unknown_any, "centroid_distance"].notna().all()


def test_contract_from_yaml_matches_defaults(contract: DataContract) -> None:
    assert tuple(contract.columns.joint_missing_block) == JOINT_MISSING_BLOCK
    batch = make_raw_batch(MONTH, n=1500, seed=10)
    with_contract = build_training_table(batch, MONTH, contract=contract)
    default = build_training_table(batch, MONTH)
    pd.testing.assert_frame_equal(with_contract.frame, default.frame)
    assert with_contract.drops == default.drops


def test_schema_error_propagates() -> None:
    batch = make_raw_batch(MONTH, n=100, seed=1).drop(columns=["trip_distance"])
    with pytest.raises(SchemaError):
        build_training_table(batch, MONTH)


def test_accepts_an_already_canonical_batch() -> None:
    batch = make_raw_batch(MONTH, n=1500, seed=12, era="2026")
    from_raw = build_training_table(batch, MONTH)
    from_canonical = build_training_table(enforce_schema(batch).frame, MONTH)
    pd.testing.assert_frame_equal(from_raw.frame, from_canonical.frame)
    assert not [n for n in from_canonical.schema_notes if n.kind == "coerced"]


def test_empty_after_filtering() -> None:
    batch = make_raw_batch(MONTH, n=50, seed=1)
    table = build_training_table(batch, "2025-01")  # every pick-up is outside this month
    assert table.rows_out == 0
    assert table.drops["outside_month"] == 50
    assert tuple(table.frame.columns) == FEATURE_TABLE_COLUMNS


def _parquet_bytes(frame: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=False)
    return buffer.getvalue()


def test_build_is_deterministic() -> None:
    batch = make_raw_batch(MONTH, n=3000, seed=13, duplicate_share=0.002)
    first = build_training_table(batch, MONTH)
    second = build_training_table(batch.copy(), MONTH)
    pd.testing.assert_frame_equal(first.frame, second.frame)
    assert first.drops == second.drops
    assert _parquet_bytes(first.frame) == _parquet_bytes(second.frame)
