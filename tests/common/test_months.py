from __future__ import annotations

import pandas as pd
import pytest

from mlops_framework.common.months import Month, month_range, training_window


def test_parse_and_format_roundtrip() -> None:
    m = Month.parse("2023-01")
    assert (m.year, m.month) == (2023, 1)
    assert str(m) == "2023-01"
    assert Month.parse(m) == m
    assert Month.parse(" 2026-08 ") == Month(2026, 8)


@pytest.mark.parametrize("bad", ["2023-13", "2023-00", "2023-1", "23-01", "2023/01", "", "x"])
def test_parse_rejects_invalid(bad: str) -> None:
    with pytest.raises(ValueError, match="month"):
        Month.parse(bad)


def test_shift_across_years() -> None:
    m = Month.parse("2023-11")
    assert str(m.shift(2)) == "2024-01"
    assert str(m.shift(-11)) == "2022-12"
    assert str(m + 14) == "2025-01"
    assert str(m - 23) == "2021-12"
    assert m.shift(0) == m


def test_month_difference_and_order() -> None:
    a, b = Month.parse("2023-09"), Month.parse("2024-02")
    assert b - a == 5
    assert a - b == -5
    assert a < b
    assert sorted([b, a]) == [a, b]
    assert len({a, Month(2023, 9)}) == 1


def test_bounds_are_half_open() -> None:
    start, end = Month.parse("2024-02").bounds()
    assert start == pd.Timestamp("2024-02-01")
    assert end == pd.Timestamp("2024-03-01")
    assert Month.parse("2023-12").end == pd.Timestamp("2024-01-01")


def test_from_timestamp() -> None:
    assert Month.from_timestamp("2025-07-31 23:59:59") == Month(2025, 7)


def test_month_range_inclusive() -> None:
    months = [str(m) for m in month_range("2023-11", "2024-02")]
    assert months == ["2023-11", "2023-12", "2024-01", "2024-02"]
    assert month_range("2024-01", "2024-01") == [Month(2024, 1)]
    assert month_range("2024-02", "2024-01") == []
    assert len(month_range("2024-01", "2026-08")) == 32


def test_training_window_is_k_months_before() -> None:
    assert [str(m) for m in training_window("2023-12", 3)] == ["2023-09", "2023-10", "2023-11"]
    assert [str(m) for m in training_window("2024-02", 2)] == ["2023-12", "2024-01"]
    with pytest.raises(ValueError, match="window length"):
        training_window("2024-01", 0)
