from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mlops_framework.common.schema import (
    COLUMN_KINDS,
    OPTIONAL_COLUMNS,
    REQUIRED_COLUMNS,
    STRING_DTYPE,
    SchemaError,
    canonical_dtype,
    enforce_schema,
)
from synth import make_raw_batch, raw_arrow_schema, write_raw_parquet

ERAS = ["2023", "2025", "2026"]


def _assert_canonical(frame: pd.DataFrame) -> None:
    for column in frame.columns:
        if column in COLUMN_KINDS:
            assert frame[column].dtype == canonical_dtype(COLUMN_KINDS[column]), column


@pytest.mark.parametrize("era", ERAS)
def test_all_eras_cast_to_the_same_canonical_schema(era: str) -> None:
    raw = make_raw_batch("2024-05", n=800, seed=3, era=era)
    frame, notes = enforce_schema(raw)
    _assert_canonical(frame)
    assert list(frame.columns[: len(REQUIRED_COLUMNS)]) == list(REQUIRED_COLUMNS)
    assert len(frame) == len(raw)
    assert frame.index.equals(raw.index)
    # Values survive the cast.
    np.testing.assert_allclose(frame["trip_distance"], raw["trip_distance"])
    assert frame["passenger_count"].isna().sum() == raw["passenger_count"].isna().sum()
    assert frame["store_and_fwd_flag"].isna().sum() == raw["store_and_fwd_flag"].isna().sum()
    assert all(n.kind != "unknown_column" for n in notes)


@pytest.mark.parametrize("era", ERAS)
def test_all_eras_from_physical_parquet(era: str, tmp_path: Path) -> None:
    """Files with the exact physical schema of each era read back and cast cleanly."""
    raw = make_raw_batch("2024-05", n=500, seed=4, era=era)
    path = write_raw_parquet(raw, tmp_path / f"{era}.parquet", era)
    assert pq.read_schema(path).equals(raw_arrow_schema(era))
    frame, _ = enforce_schema(pd.read_parquet(path))
    _assert_canonical(frame)
    assert frame["RatecodeID"].isna().sum() == raw["RatecodeID"].isna().sum()


def test_notes_for_2023_era() -> None:
    _, notes = enforce_schema(make_raw_batch("2023-01", n=200, era="2023"))
    coerced = {n.column: (n.from_dtype, n.to_dtype) for n in notes if n.kind == "coerced"}
    assert coerced["VendorID"] == ("int64", "Int32")
    assert coerced["RatecodeID"] == ("float64", "Int64")
    assert coerced["ehail_fee"] == ("object", "float64")
    assert "trip_distance" not in coerced  # already canonical
    optional = [n.column for n in notes if n.kind == "optional_column"]
    assert optional == ["ehail_fee"]


def test_notes_for_2026_era() -> None:
    frame, notes = enforce_schema(make_raw_batch("2026-08", n=200, era="2026"))
    optional = [n.column for n in notes if n.kind == "optional_column"]
    assert optional == ["ehail_fee", "cbd_congestion_fee", "request_source"]
    coerced = {n.column for n in notes if n.kind == "coerced"}
    assert {"VendorID", "store_and_fwd_flag", "request_source"} <= coerced
    assert frame["request_source"].dtype == STRING_DTYPE
    assert list(frame.columns[-3:]) == list(OPTIONAL_COLUMNS)


def test_unknown_column_is_kept_and_noted() -> None:
    raw = make_raw_batch("2024-01", n=100).assign(airport_fee=1.75)
    frame, notes = enforce_schema(raw)
    assert "airport_fee" in frame.columns
    assert frame.columns[-1] == "airport_fee"
    unknown = [n for n in notes if n.kind == "unknown_column"]
    assert [(n.column, n.from_dtype) for n in unknown] == [("airport_fee", "float64")]


def test_missing_required_column_raises_with_details() -> None:
    raw = make_raw_batch("2024-01", n=100).drop(columns=["trip_distance", "VendorID"])
    with pytest.raises(SchemaError) as info:
        enforce_schema(raw)
    problems = {(p.column, p.kind) for p in info.value.problems}
    assert problems == {
        ("trip_distance", "missing_required"),
        ("VendorID", "missing_required"),
    }
    assert "trip_distance" in str(info.value)
    assert info.value.to_dict()["problems"][0]["kind"] == "missing_required"


def test_missing_optional_column_is_fine() -> None:
    raw = make_raw_batch("2024-01", n=100).drop(columns=["ehail_fee"])
    frame, notes = enforce_schema(raw)
    assert "ehail_fee" not in frame.columns
    assert not [n for n in notes if n.kind == "optional_column"]


def test_text_in_numeric_column_is_incompatible() -> None:
    raw = make_raw_batch("2024-01", n=100)
    raw["trip_distance"] = raw["trip_distance"].astype(str)
    with pytest.raises(SchemaError) as info:
        enforce_schema(raw)
    [problem] = info.value.problems
    assert (problem.column, problem.kind) == ("trip_distance", "incompatible_type")
    assert problem.dtype == "str"


def test_non_integral_code_is_incompatible() -> None:
    raw = make_raw_batch("2024-01", n=100)
    raw["passenger_count"] = raw["passenger_count"] + 0.5
    with pytest.raises(SchemaError, match="non-integral"):
        enforce_schema(raw)


def test_out_of_range_id_is_incompatible() -> None:
    raw = make_raw_batch("2024-01", n=100)
    raw["PULocationID"] = raw["PULocationID"].astype("int64") + 2**40
    with pytest.raises(SchemaError, match="int32 range"):
        enforce_schema(raw)


def test_boolean_in_numeric_column_is_incompatible() -> None:
    raw = make_raw_batch("2024-01", n=100)
    raw["fare_amount"] = raw["fare_amount"] > 0
    with pytest.raises(SchemaError, match="boolean"):
        enforce_schema(raw)


def test_number_in_text_column_is_incompatible() -> None:
    raw = make_raw_batch("2024-01", n=100)
    raw["store_and_fwd_flag"] = 1.0
    with pytest.raises(SchemaError, match="not text"):
        enforce_schema(raw)


def test_timestamp_strings_parse_but_garbage_fails() -> None:
    raw = make_raw_batch("2024-01", n=50)
    as_text = raw.assign(
        lpep_pickup_datetime=raw["lpep_pickup_datetime"].dt.strftime("%Y-%m-%d %H:%M:%S")
    )
    frame, notes = enforce_schema(as_text)
    pd.testing.assert_series_equal(frame["lpep_pickup_datetime"], raw["lpep_pickup_datetime"])
    assert any(n.column == "lpep_pickup_datetime" and n.kind == "coerced" for n in notes)

    garbage = as_text.assign(lpep_pickup_datetime="not a time")
    with pytest.raises(SchemaError) as info:
        enforce_schema(garbage)
    assert info.value.problems[0].column == "lpep_pickup_datetime"


def test_numeric_timestamps_are_incompatible() -> None:
    raw = make_raw_batch("2024-01", n=20)
    raw["lpep_dropoff_datetime"] = np.arange(20, dtype="int64")
    with pytest.raises(SchemaError, match="not a timestamp"):
        enforce_schema(raw)


def test_timezone_aware_timestamps_become_naive_new_york_time() -> None:
    raw = make_raw_batch("2024-07", n=20)
    utc = raw["lpep_pickup_datetime"].dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    frame, _ = enforce_schema(raw.assign(lpep_pickup_datetime=utc))
    pd.testing.assert_series_equal(frame["lpep_pickup_datetime"], raw["lpep_pickup_datetime"])


def test_nanosecond_timestamps_are_cast_to_microseconds() -> None:
    raw = make_raw_batch("2024-01", n=20)
    raw["lpep_pickup_datetime"] = raw["lpep_pickup_datetime"].astype("datetime64[ns]")
    frame, notes = enforce_schema(raw)
    assert frame["lpep_pickup_datetime"].dtype == np.dtype("datetime64[us]")
    assert any(n.column == "lpep_pickup_datetime" for n in notes)


def test_arrow_backed_frame_is_accepted(tmp_path: Path) -> None:
    raw = make_raw_batch("2025-07", n=300, era="2025")
    path = write_raw_parquet(raw, tmp_path / "b.parquet", "2025")
    frame, _ = enforce_schema(pd.read_parquet(path, dtype_backend="pyarrow"))
    _assert_canonical(frame)


def test_all_null_column_of_any_type_is_accepted() -> None:
    raw = make_raw_batch("2024-01", n=30)
    raw["congestion_surcharge"] = pd.Series([None] * 30, dtype=object)
    raw["ehail_fee"] = pd.array([None] * 30, dtype=pd.ArrowDtype(pa.null()))
    frame, _ = enforce_schema(raw)
    assert frame["congestion_surcharge"].isna().all()
    assert frame["congestion_surcharge"].dtype == np.dtype("float64")
    assert frame["ehail_fee"].dtype == np.dtype("float64")


def test_object_numbers_are_accepted() -> None:
    raw = make_raw_batch("2024-01", n=10)
    raw["RatecodeID"] = pd.Series([1, None, 5, 1, 1, 2, 1, 1, 1, 99], dtype=object)
    frame, _ = enforce_schema(raw)
    assert frame["RatecodeID"].dtype == pd.Int64Dtype()
    assert frame["RatecodeID"].isna().sum() == 1


def test_custom_required_columns() -> None:
    raw = make_raw_batch("2024-01", n=10)[["trip_distance", "VendorID"]]
    frame, _ = enforce_schema(raw, required=["VendorID", "trip_distance"], optional=[])
    assert list(frame.columns) == ["VendorID", "trip_distance"]
    with pytest.raises(ValueError, match="no canonical kind"):
        enforce_schema(raw, required=["made_up"])
