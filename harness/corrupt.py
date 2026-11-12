"""Corrupted copies of a raw monthly batch, with the verdict the data contract should give.

Each :class:`Fault` builds one corrupted copy from the raw batch and states, before any
run, the verdict expected from ``configs/data_contract.yaml`` (contract 1.0.0) and the
check that should fire. :func:`run_fault` writes the copy into a temporary local store,
runs the real validation pipeline on it and records what actually happened.
"""

from __future__ import annotations

import io
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from mlops_framework.common.config import DataContract
from mlops_framework.common.months import Month
from mlops_framework.common.storage import DataStore, raw_key
from mlops_framework.validation.pipeline import validate_month

Status = Literal["pass", "warn", "fail"]
Payload = pd.DataFrame | bytes

#: Column dropped / renamed / stored as text by the structural faults.
DROPPED_COLUMN = "trip_distance"
RENAMED_COLUMN = ("PULocationID", "PUlocationID")
TEXT_COLUMN = "trip_distance"
NOT_PARQUET = b"this is not a Parquet file\n" * 64


@dataclass(frozen=True)
class Fault:
    """One corruption, the expected verdict and the check expected to fire."""

    id: str
    description: str
    expected_status: Status
    expected_check: str | None
    """Contract check expected to fire (``None`` when the expected verdict is ``pass``)."""
    rationale: str
    build: Callable[[pd.DataFrame, int], Payload]


# --------------------------------------------------------------------------- builders
def drop_column(raw: pd.DataFrame, seed: int) -> pd.DataFrame:
    return raw.drop(columns=[DROPPED_COLUMN])


def rename_column(raw: pd.DataFrame, seed: int) -> pd.DataFrame:
    old, new = RENAMED_COLUMN
    return raw.rename(columns={old: new})


def numeric_as_text(raw: pd.DataFrame, seed: int) -> pd.DataFrame:
    out = raw.copy()
    out[TEXT_COLUMN] = raw[TEXT_COLUMN].astype("str")
    return out


def shift_one_month(raw: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Pick-up and drop-off both one calendar month later (durations unchanged)."""
    out = raw.copy()
    for name in ("lpep_pickup_datetime", "lpep_dropoff_datetime"):
        out[name] = raw[name] + pd.DateOffset(months=1)
    return out


def truncate(raw: pd.DataFrame, seed: int, rows: int = 15_000) -> pd.DataFrame:
    return raw.iloc[:rows].copy()


def duplicate_rows(raw: pd.DataFrame, seed: int, share: float = 0.05) -> pd.DataFrame:
    """Overwrite a seeded ``share`` of rows with exact copies of other rows (same row count)."""
    rng = np.random.default_rng(seed)
    n = len(raw)
    k = round(share * n)
    order = rng.permutation(n)
    rows = np.arange(n)
    rows[order[:k]] = order[k : 2 * k]
    return raw.iloc[rows].reset_index(drop=True)


def negative_distances(raw: pd.DataFrame, seed: int, share: float = 0.02) -> pd.DataFrame:
    """Negate the distance of a seeded ``share`` of rows that have a positive distance."""
    rng = np.random.default_rng(seed)
    positive = np.flatnonzero(raw["trip_distance"].to_numpy(dtype="float64") > 0)
    rows = rng.choice(positive, size=round(share * len(raw)), replace=False)
    out = raw.copy()
    values = out["trip_distance"].to_numpy(dtype="float64").copy()
    values[rows] = -values[rows]
    out["trip_distance"] = values
    return out


def trip_type_missing(raw: pd.DataFrame, seed: int, share: float = 0.30) -> pd.DataFrame:
    """Null ``trip_type`` in extra rows until exactly ``round(share * n)`` rows miss it."""
    rng = np.random.default_rng(seed)
    present = np.flatnonzero(raw["trip_type"].notna().to_numpy())
    missing_now = len(raw) - len(present)
    extra = max(round(share * len(raw)) - missing_now, 0)
    rows = rng.choice(present, size=extra, replace=False)
    out = raw.copy()
    values = out["trip_type"].to_numpy(dtype="float64", na_value=np.nan).copy()
    values[rows] = np.nan
    out["trip_type"] = values
    return out


def passenger_count_all_missing(raw: pd.DataFrame, seed: int) -> pd.DataFrame:
    out = raw.copy()
    out["passenger_count"] = np.full(len(raw), np.nan)
    return out


def distance_unit_error(raw: pd.DataFrame, seed: int) -> pd.DataFrame:
    out = raw.copy()
    out["trip_distance"] = raw["trip_distance"].to_numpy(dtype="float64") * 1000.0
    return out


def empty_file(raw: pd.DataFrame, seed: int) -> pd.DataFrame:
    return raw.iloc[:0].copy()


def not_parquet(raw: pd.DataFrame, seed: int) -> bytes:
    return NOT_PARQUET


def unchanged(raw: pd.DataFrame, seed: int) -> pd.DataFrame:
    return raw.copy()


#: The faults of check R7. Expected verdicts were derived from contract 1.0.0 before the
#: first run (docs/robustness.md explains each one).
FAULTS: tuple[Fault, ...] = (
    Fault(
        "F01_drop_required",
        f"required column {DROPPED_COLUMN} dropped",
        "fail",
        "required_columns",
        "schema_checks.missing_required_column = fail",
        drop_column,
    ),
    Fault(
        "F02_rename_required",
        f"required column {RENAMED_COLUMN[0]} renamed to {RENAMED_COLUMN[1]}",
        "fail",
        "required_columns",
        "the old name is a missing required column (fail); the new name is an unknown "
        "column (warn)",
        rename_column,
    ),
    Fault(
        "F03_numeric_as_text",
        f"{TEXT_COLUMN} stored as text",
        "fail",
        "column_types",
        "schema_checks.incompatible_type = fail (text in a float column)",
        numeric_as_text,
    ),
    Fault(
        "F04_shift_one_month",
        "pick-up and drop-off times shifted one month later",
        "fail",
        "outside_month",
        "outside_month fail > 1 % (all pick-ups fall in the next month)",
        shift_one_month,
    ),
    Fault(
        "F05_truncated",
        "file cut to the first 15,000 rows",
        "fail",
        "row_count",
        "min_rows = 20,000",
        truncate,
    ),
    Fault(
        "F06_duplicates_5pct",
        "5 % of rows overwritten with exact copies of other rows",
        "fail",
        "duplicates",
        "duplicates fail > 1 %",
        duplicate_rows,
    ),
    Fault(
        "F07_negative_distance_2pct",
        "2 % of rows with a negative distance",
        "fail",
        "negative_distance_or_null_timestamp",
        "negative_distance_or_null_timestamp fail > 0.1 %",
        negative_distances,
    ),
    Fault(
        "F08_trip_type_missing_30pct",
        "trip_type missing in 30 % of the rows",
        "fail",
        "trip_type_missing",
        "trip_type_missing fail > 25 %",
        trip_type_missing,
    ),
    Fault(
        "F09_passenger_count_all_missing",
        "passenger_count null in every row (column kept)",
        "pass",
        None,
        "no contract check covers one column of the joint block on its own: joint_missing "
        "needs all five block columns null, passenger_count is nullable and the contract "
        "allows an all-null column; only the null_counts report shows it",
        passenger_count_all_missing,
    ),
    Fault(
        "F10_distance_x1000",
        "trip_distance multiplied by 1,000 (unit error)",
        "fail",
        "distance_over_100",
        "distance_over_100 fail > 1 %",
        distance_unit_error,
    ),
    Fault(
        "F11_empty",
        "empty file with the right columns",
        "fail",
        "row_count",
        "min_rows = 20,000 (0 rows)",
        empty_file,
    ),
    Fault(
        "F12_not_parquet",
        "file that is not valid Parquet",
        "fail",
        "readable",
        "the validation pipeline quarantines an unreadable file (check 'readable')",
        not_parquet,
    ),
)
#: Control: the untouched file (expected verdict: the real month's own status).
CONTROL = Fault(
    "C0_unchanged", "untouched copy (control)", "pass", None, "real 2023-12 passes", unchanged
)


# --------------------------------------------------------------------------- running
def to_bytes(payload: Payload) -> bytes:
    """Parquet bytes of a frame (bytes are passed through)."""
    if isinstance(payload, bytes):
        return payload
    buffer = io.BytesIO()
    payload.to_parquet(buffer, index=False)
    return buffer.getvalue()


def fired_checks(report: Any) -> list[str]:
    """Checks at the report's overall status (failures if it failed, else warnings)."""
    if report.status == "fail":
        return list(report.failures)
    if report.status == "warn":
        return list(report.warnings)
    return []


def run_fault(
    fault: Fault,
    raw: pd.DataFrame,
    month: str | Month,
    contract: DataContract,
    *,
    seed: int,
    raw_bytes: bytes | None = None,
) -> dict[str, Any]:
    """Validate the corrupted copy in a fresh temporary store; return expected vs actual.

    ``raw_bytes`` (the original file) is used for the control, so that it is byte-identical.
    """
    payload = fault.build(raw, seed)
    data = raw_bytes if fault is CONTROL and raw_bytes is not None else to_bytes(payload)
    rows = None if isinstance(payload, bytes) else len(payload)
    with tempfile.TemporaryDirectory(prefix="harness-r7-") as tmp:
        store = DataStore.local(Path(tmp) / "data")
        store.write_bytes("raw", raw_key(month), data)
        report = validate_month(month, store, contract)
        in_validated = store.exists("validated", raw_key(month))
        in_quarantine = store.exists("quarantine", raw_key(month))
    fired = fired_checks(report)
    as_expected = report.status == fault.expected_status and (
        fault.expected_check is None or fault.expected_check in fired
    )
    return {
        "fault": fault.id,
        "description": fault.description,
        "rows_written": rows,
        "expected_status": fault.expected_status,
        "expected_check": fault.expected_check,
        "rationale": fault.rationale,
        "actual_status": report.status,
        "failures": list(report.failures),
        "warnings": list(report.warnings),
        "fired": fired,
        "routed_to": report.routed_to,
        "file_in_validated": in_validated,
        "file_in_quarantine": in_quarantine,
        "evaluated": report.evaluated,
        "as_expected": as_expected,
    }
