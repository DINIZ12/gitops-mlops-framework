"""Request-level view of a real month, aligned row by row with its feature table.

Some checks change a request field (distance, an optional field, the pick-up zone) and
rebuild the model inputs through the serving entry point of the feature library
(:func:`~mlops_framework.features.build_serving_frame`). For that they need, for every row
of the month's feature table, the original request fields. :func:`aligned_month` applies
the framework's own schema and record rules to the raw batch, keeps the index, and checks
that the feature table built from the kept rows equals the stored one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from mlops_framework.common.config import DataContract
from mlops_framework.common.months import Month
from mlops_framework.common.rules import PICKUP, apply_record_rules
from mlops_framework.common.schema import enforce_schema
from mlops_framework.common.storage import DataStore, raw_key
from mlops_framework.features import (
    FEATURE_TABLE_COLUMNS,
    MODEL_INPUTS_A,
    REQUEST_FIELDS,
    build_serving_frame,
    build_training_table,
)


@dataclass(frozen=True)
class AlignedMonth:
    """Feature table and request fields of the same rows, in the same order."""

    month: str
    table: pd.DataFrame
    requests: pd.DataFrame
    matches_stored: bool | None
    """Whether :attr:`table` equals the stored feature table (``None``: none stored)."""
    source_rows: np.ndarray | None = None
    """Position in the input batch of every row of :attr:`table` (rows the rules kept)."""


def request_view(canonical: pd.DataFrame) -> pd.DataFrame:
    """The :data:`REQUEST_FIELDS` of canonical trip records (pick-up renamed)."""
    view = canonical[[PICKUP, *REQUEST_FIELDS[1:]]].rename(columns={PICKUP: "pickup_datetime"})
    return view.reset_index(drop=True)


def aligned_from_raw(
    raw: pd.DataFrame,
    month: str | Month,
    contract: DataContract,
    stored: pd.DataFrame | None = None,
) -> AlignedMonth:
    """Build the aligned view of a raw batch; compare with ``stored`` when given."""
    m = Month.parse(month)
    canonical = enforce_schema(
        raw.reset_index(drop=True),
        required=contract.columns.required,
        optional=contract.columns.optional,
    ).frame
    kept = apply_record_rules(
        canonical, m, contract.record_rules, tuple(contract.columns.duplicate_key)
    )
    table = build_training_table(kept, m, contract=contract).frame
    if len(table) != len(kept):
        raise RuntimeError(f"{m}: the feature library dropped rows the record rules kept")
    matches = None
    if stored is not None:
        matches = _frames_equal(table, stored)
    return AlignedMonth(
        month=str(m),
        table=table,
        requests=request_view(kept),
        matches_stored=matches,
        source_rows=canonical.index.get_indexer(kept.index),
    )


def aligned_month(store: DataStore, month: str | Month, contract: DataContract) -> AlignedMonth:
    """Aligned view of a stored raw month, checked against its stored feature table."""
    from mlops_framework.training.data import load_features

    raw = store.read_parquet("raw", raw_key(month))
    return aligned_from_raw(raw, month, contract, stored=load_features(store, month))


def _frames_equal(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    columns = list(FEATURE_TABLE_COLUMNS)
    try:
        pd.testing.assert_frame_equal(
            a[columns].reset_index(drop=True), b[columns].reset_index(drop=True)
        )
    except AssertionError:
        return False
    return True


def serving_inputs(requests: pd.DataFrame) -> pd.DataFrame:
    """Variant (a) model inputs of ``requests`` through the serving entry point."""
    return build_serving_frame(requests, variant="a")


def column_differences(a: pd.DataFrame, b: pd.DataFrame, columns: Any = MODEL_INPUTS_A) -> dict:
    """Rows that differ per column between two aligned frames (NaN equals NaN)."""
    out = {}
    for name in columns:
        left = a[name].reset_index(drop=True)
        right = b[name].reset_index(drop=True)
        same = (left == right).fillna(False).to_numpy(dtype=bool) | (
            left.isna().to_numpy() & right.isna().to_numpy()
        )
        out[name] = int((~same).sum())
    return out


def mae(y: np.ndarray, pred: np.ndarray) -> float:
    """Mean absolute error (``nan`` for an empty selection)."""
    if len(y) == 0:
        return float("nan")
    return float(np.mean(np.abs(np.asarray(y, dtype="float64") - np.asarray(pred, "float64"))))
