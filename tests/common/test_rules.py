from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mlops_framework.common.config import RecordRules
from mlops_framework.common.rules import (
    DROPOFF,
    PICKUP,
    apply_record_rules,
    duplicate_mask,
    duration_distance_mask,
    duration_minutes,
    in_release_month,
    timestamps_present,
    valid_distance,
    valid_duration,
    valid_trip_mask,
)
from mlops_framework.common.schema import enforce_schema
from synth import expected_count, make_raw_batch


def _trips(rows: list[tuple[str, str | None, float]]) -> pd.DataFrame:
    """Tiny canonical-ish frame: (pickup, dropoff, distance)."""
    return pd.DataFrame(
        {
            "VendorID": pd.array([2] * len(rows), dtype="Int32"),
            PICKUP: pd.to_datetime([r[0] for r in rows]).astype("datetime64[us]"),
            DROPOFF: pd.to_datetime([r[1] for r in rows]).astype("datetime64[us]"),
            "PULocationID": pd.array([74] * len(rows), dtype="Int32"),
            "DOLocationID": pd.array([75] * len(rows), dtype="Int32"),
            "trip_distance": [r[2] for r in rows],
            "total_amount": [10.0] * len(rows),
        }
    )


def test_duration_minutes() -> None:
    df = _trips(
        [
            ("2024-01-01 10:00:00", "2024-01-01 10:30:00", 1.0),
            ("2024-01-01 10:00:00", "2024-01-01 09:59:00", 1.0),
            ("2024-01-01 10:00:00", None, 1.0),
        ]
    )
    d = duration_minutes(df)
    assert d.iloc[0] == 30.0
    assert d.iloc[1] == -1.0
    assert np.isnan(d.iloc[2])
    assert d.dtype == np.dtype("float64")
    assert timestamps_present(df).tolist() == [True, True, False]


def test_duration_boundaries_are_inclusive() -> None:
    d = pd.Series([0.99, 1.0, 30.0, 60.0, 60.01, -5.0, np.nan])
    assert valid_duration(d).tolist() == [False, True, True, True, False, False, False]
    custom = RecordRules(min_duration_min=2.0, max_duration_min=30.0)
    assert valid_duration(d, custom).tolist() == [False, False, True, False, False, False, False]


def test_distance_boundaries() -> None:
    d = pd.Series([0.0, 0.01, 100.0, 100.01, -1.0, np.nan])
    assert valid_distance(d).tolist() == [False, True, True, False, False, False]
    assert valid_distance(d, RecordRules(max_distance_miles=50)).tolist() == [
        False,
        True,
        False,
        False,
        False,
        False,
    ]


def test_in_release_month_half_open() -> None:
    df = _trips(
        [
            ("2024-01-31 23:59:59", "2024-02-01 00:10:00", 1.0),
            ("2024-02-01 00:00:00", "2024-02-01 00:10:00", 1.0),
            ("2024-02-29 23:59:59", "2024-03-01 00:10:00", 1.0),
            ("2024-03-01 00:00:00", "2024-03-01 00:10:00", 1.0),
        ]
    )
    assert in_release_month(df, "2024-02").tolist() == [False, True, True, False]


def test_in_release_month_null_pickup_is_false() -> None:
    df = _trips([("2024-02-01 10:00:00", "2024-02-01 10:10:00", 1.0)])
    df[PICKUP] = pd.Series([pd.NaT], dtype="datetime64[us]")
    assert in_release_month(df, "2024-02").tolist() == [False]


def test_valid_trip_mask_combines_all_rules() -> None:
    df = _trips(
        [
            ("2024-02-10 10:00:00", "2024-02-10 10:20:00", 3.0),  # valid
            ("2024-01-31 23:50:00", "2024-02-01 00:10:00", 3.0),  # outside month
            ("2024-02-10 10:00:00", "2024-02-10 10:00:30", 3.0),  # < 1 min
            ("2024-02-10 10:00:00", "2024-02-10 11:30:00", 3.0),  # > 60 min
            ("2024-02-10 10:00:00", "2024-02-10 10:20:00", 0.0),  # zero distance
            ("2024-02-10 10:00:00", "2024-02-10 10:20:00", 150.0),  # > 100 miles
            ("2024-02-10 10:00:00", None, 3.0),  # null drop-off
        ]
    )
    assert valid_trip_mask(df, "2024-02").tolist() == [True] + [False] * 6
    # Without the month rule the second trip is kept.
    assert duration_distance_mask(df).tolist() == [True, True] + [False] * 5


def test_duplicates_keep_first() -> None:
    df = _trips(
        [
            ("2024-02-10 10:00:00", "2024-02-10 10:20:00", 3.0),
            ("2024-02-10 10:00:00", "2024-02-10 10:20:00", 3.0),
            ("2024-02-10 10:00:00", "2024-02-10 10:20:00", 3.5),
            ("2024-02-10 10:00:00", "2024-02-10 10:20:00", 3.0),
        ]
    )
    assert duplicate_mask(df).tolist() == [False, True, False, True]


def test_apply_record_rules_on_synthetic_batch() -> None:
    n = 4000
    raw = make_raw_batch("2024-04", n=n, seed=5, duplicate_share=0.005)
    frame, _ = enforce_schema(raw)
    kept = apply_record_rules(frame, "2024-04")
    removed = (
        expected_count(0.0002, n)  # outside month
        + expected_count(0.0013, n)  # non-positive
        + expected_count(0.025, n)  # short
        + expected_count(0.015, n)  # long
        + expected_count(0.05, n)  # zero distance
        + expected_count(0.0007, n)  # far
        + expected_count(0.005, n)  # duplicates
    )
    assert len(kept) == n - removed
    assert not duplicate_mask(kept).any()
    assert valid_trip_mask(kept, "2024-04").all()
    assert kept.index.isin(frame.index).all()


@pytest.mark.parametrize("era", ["2023", "2025", "2026"])
def test_rules_work_on_every_era(era: str) -> None:
    frame, _ = enforce_schema(make_raw_batch("2024-04", n=500, seed=6, era=era))
    mask = valid_trip_mask(frame, "2024-04")
    assert mask.dtype == bool
    assert 0.8 < mask.mean() < 1.0
