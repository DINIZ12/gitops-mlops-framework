"""Single transformations of the feature library."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mlops_framework.common.schema import STRING_DTYPE
from mlops_framework.features.transform import (
    holiday_flag,
    hour_band,
    joint_missing_indicator,
    recode_passenger_count,
    to_category,
)


@pytest.mark.parametrize(
    ("hour", "band"),
    [
        (0, "night"),
        (5, "night"),
        (6, "morning_peak"),
        (9, "morning_peak"),
        (10, "midday"),
        (15, "midday"),
        (16, "evening_peak"),
        (19, "evening_peak"),
        (20, "evening"),
        (23, "evening"),
    ],
)
def test_hour_band_edges(hour: int, band: str) -> None:
    assert hour_band(pd.Series([hour])).tolist() == [band]


def test_hour_band_rejects_out_of_range_hours() -> None:
    with pytest.raises(ValueError, match=r"0\.\.23"):
        hour_band(pd.Series([24]))


def test_hour_band_dtype_and_index() -> None:
    bands = hour_band(pd.Series([1, 12], index=[7, 8]))
    assert bands.dtype == STRING_DTYPE
    assert list(bands.index) == [7, 8]


@pytest.mark.parametrize(
    ("timestamp", "expected"),
    [
        ("2023-07-04 10:00", 1),  # Independence Day
        ("2023-11-23 23:59", 1),  # Thanksgiving
        ("2023-12-25 00:00", 1),  # Christmas
        ("2023-02-13 08:00", 1),  # Lincoln's Birthday (observed), a NY state holiday
        ("2023-11-07 08:00", 1),  # Election Day, a NY state holiday
        ("2026-07-03 12:00", 1),  # Independence Day (observed)
        ("2023-07-05 10:00", 0),
        ("2023-12-24 12:00", 0),
        ("2024-03-02 12:00", 0),  # a Saturday, not a holiday
    ],
)
def test_holiday_flag(timestamp: str, expected: int) -> None:
    flag = holiday_flag(pd.Series(pd.to_datetime([timestamp])))
    assert flag.dtype == np.dtype("int64")
    assert flag.tolist() == [expected]


def test_holiday_flag_spans_several_years() -> None:
    stamps = pd.Series(pd.to_datetime(["2023-12-25 10:00", "2024-01-01 01:00", "2024-01-02 00:00"]))
    assert holiday_flag(stamps).tolist() == [1, 1, 0]


def test_to_category_writes_codes_without_decimals() -> None:
    assert to_category(pd.Series([1, None, 99], dtype="Int64")).tolist() == ["1", "unknown", "99"]
    assert to_category(pd.Series([2.0, np.nan])).tolist() == ["2", "unknown"]
    assert to_category(pd.Series([132], dtype="Int32")).dtype == STRING_DTYPE


def test_recode_passenger_count() -> None:
    counts = pd.Series([0, 1, 6, 7, 8, 9, 10, None], dtype="Int64")
    recoded = recode_passenger_count(counts)
    assert recoded.dtype == np.dtype("float64")
    expected = [np.nan, 1.0, 6.0, np.nan, np.nan, np.nan, 10.0, np.nan]
    np.testing.assert_array_equal(recoded.to_numpy(), np.array(expected))


def test_joint_missing_indicator_needs_every_column_null() -> None:
    frame = pd.DataFrame(
        {
            "a": pd.Series([None, None, 1, 1], dtype="Int64"),
            "b": pd.Series([None, "x", None, "y"], dtype=STRING_DTYPE),
        }
    )
    indicator = joint_missing_indicator(frame, ["a", "b"])
    assert indicator.tolist() == [1, 0, 0, 0]
    assert indicator.dtype == np.dtype("int64")
    with pytest.raises(ValueError, match="at least one column"):
        joint_missing_indicator(frame, [])
