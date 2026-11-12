"""Corrupted-batch builders produce the intended fault; the runner routes the batch."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from harness.corrupt import (
    CONTROL,
    DROPPED_COLUMN,
    FAULTS,
    RENAMED_COLUMN,
    TEXT_COLUMN,
    distance_unit_error,
    drop_column,
    duplicate_rows,
    empty_file,
    negative_distances,
    not_parquet,
    numeric_as_text,
    passenger_count_all_missing,
    rename_column,
    run_fault,
    shift_one_month,
    to_bytes,
    trip_type_missing,
    truncate,
)
from mlops_framework.common.config import DataContract
from mlops_framework.common.rules import DUPLICATE_KEY, duration_minutes
from synth import make_raw_batch


@pytest.fixture
def raw() -> pd.DataFrame:
    return make_raw_batch("2024-04", n=4000, seed=21)


def test_fault_ids_are_unique_and_expectations_complete() -> None:
    ids = [f.id for f in FAULTS]
    assert len(ids) == len(set(ids)) == 12
    for fault in FAULTS:
        assert fault.expected_status in {"pass", "warn", "fail"}
        assert (fault.expected_check is None) == (fault.expected_status == "pass")


def test_structural_builders(raw: pd.DataFrame) -> None:
    assert DROPPED_COLUMN not in drop_column(raw, 0).columns
    renamed = rename_column(raw, 0)
    assert RENAMED_COLUMN[0] not in renamed.columns
    pd.testing.assert_series_equal(
        renamed[RENAMED_COLUMN[1]], raw[RENAMED_COLUMN[0]], check_names=False
    )
    text = numeric_as_text(raw, 0)
    assert pd.api.types.is_string_dtype(text[TEXT_COLUMN].dtype)
    assert len(truncate(raw, 0, rows=1500)) == 1500
    empty = empty_file(raw, 0)
    assert len(empty) == 0
    assert list(empty.columns) == list(raw.columns)
    with pytest.raises(pa.ArrowException):
        pq.read_table(io.BytesIO(not_parquet(raw, 0)))


def test_shift_one_month_keeps_durations(raw: pd.DataFrame) -> None:
    shifted = shift_one_month(raw, 0)
    pickup = shifted["lpep_pickup_datetime"].dropna()
    assert (pickup.dt.month == 5).mean() > 0.99
    np.testing.assert_allclose(
        duration_minutes(shifted).dropna(), duration_minutes(raw).dropna(), atol=1e-9
    )


def test_duplicate_rows_share(raw: pd.DataFrame) -> None:
    out = duplicate_rows(raw, 1)
    assert len(out) == len(raw)
    share = out.duplicated(subset=list(DUPLICATE_KEY)).mean()
    assert share == pytest.approx(0.05, abs=0.002)
    assert list(out.dtypes) == list(raw.dtypes)


def test_value_builders(raw: pd.DataFrame) -> None:
    negative = negative_distances(raw, 1)
    assert (negative["trip_distance"] < 0).mean() == pytest.approx(0.02, abs=1e-4)
    missing = trip_type_missing(raw, 1)
    assert missing["trip_type"].isna().mean() == pytest.approx(0.30, abs=1e-4)
    assert passenger_count_all_missing(raw, 1)["passenger_count"].isna().all()
    np.testing.assert_allclose(
        distance_unit_error(raw, 1)["trip_distance"], raw["trip_distance"] * 1000
    )


def test_builders_do_not_change_the_input(raw: pd.DataFrame) -> None:
    before = raw.copy()
    for fault in FAULTS:
        fault.build(raw, 3)
    pd.testing.assert_frame_equal(raw, before)


@pytest.mark.parametrize(
    ("fault_id", "status", "check", "stage"),
    [
        ("F01_drop_required", "fail", "required_columns", "quarantine"),
        ("F12_not_parquet", "fail", "readable", "quarantine"),
        ("F06_duplicates_5pct", "fail", "duplicates", "quarantine"),
    ],
)
def test_run_fault_routes_the_batch(
    raw: pd.DataFrame, contract: DataContract, fault_id: str, status: str, check: str, stage: str
) -> None:
    small = contract.model_copy(update={"min_rows": 100})
    fault = next(f for f in FAULTS if f.id == fault_id)
    result = run_fault(fault, raw, "2024-04", small, seed=0)
    assert result["actual_status"] == status
    assert check in result["fired"]
    assert result["routed_to"] == stage
    assert result["file_in_quarantine"] is True
    assert result["file_in_validated"] is False
    assert result["as_expected"] is True


def test_control_uses_the_original_bytes(raw: pd.DataFrame, contract: DataContract) -> None:
    small = contract.model_copy(update={"min_rows": 100})
    result = run_fault(CONTROL, raw, "2024-04", small, seed=0, raw_bytes=to_bytes(raw))
    assert result["actual_status"] in {"pass", "warn"}
    assert result["routed_to"] == "validated"
