"""The synthetic generator itself: era dtypes, determinism and learnable structure."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mlops_framework.common.rules import duration_minutes, valid_trip_mask
from mlops_framework.common.schema import REQUIRED_COLUMNS, enforce_schema
from synth import JOINT_BLOCK, make_raw_batch


def test_deterministic_for_seed() -> None:
    a = make_raw_batch("2024-01", n=300, seed=11)
    b = make_raw_batch("2024-01", n=300, seed=11)
    c = make_raw_batch("2024-01", n=300, seed=12)
    pd.testing.assert_frame_equal(a, b)
    assert not a["trip_distance"].equals(c["trip_distance"])


@pytest.mark.parametrize(
    ("era", "vendor", "codes", "extra"),
    [
        ("2023", "int64", "float64", []),
        ("2025", "int32", "Int64", ["cbd_congestion_fee"]),
        ("2026", "int32", "Int64", ["cbd_congestion_fee", "request_source"]),
    ],
)
def test_era_dtypes(era: str, vendor: str, codes: str, extra: list[str]) -> None:
    df = make_raw_batch("2024-01", n=100, era=era)  # type: ignore[arg-type]
    assert str(df["VendorID"].dtype) == vendor
    assert str(df["PULocationID"].dtype) == vendor
    assert str(df["RatecodeID"].dtype) == codes
    assert list(df.columns) == [*REQUIRED_COLUMNS[:14], "ehail_fee", *REQUIRED_COLUMNS[14:], *extra]


def test_joint_block_is_joint() -> None:
    df = make_raw_batch("2024-01", n=2000, null_share=0.1)
    block = df[JOINT_BLOCK].isna()
    assert block.all(axis=1).sum() == 200
    assert block.any(axis=1).sum() == 200
    assert df.loc[block.all(axis=1), "trip_type"].isna().all()


def test_too_many_anomalies_rejected() -> None:
    with pytest.raises(ValueError, match="add up"):
        make_raw_batch("2024-01", n=100, short_share=0.6, long_share=0.6)


def test_duration_is_learnable_from_distance_hour_and_zone() -> None:
    frame, _ = enforce_schema(make_raw_batch("2024-02", n=20_000, seed=13))
    valid = frame.loc[valid_trip_mask(frame, "2024-02")]
    duration = duration_minutes(valid)
    assert np.corrcoef(valid["trip_distance"], duration)[0, 1] > 0.8
    # Same distance band is slower in the evening peak than at night.
    band = valid["trip_distance"].between(2, 4)
    hours = valid["lpep_pickup_datetime"].dt.hour
    peak = duration[band & hours.between(16, 18)].median()
    night = duration[band & hours.between(1, 4)].median()
    assert peak > night * 1.3
