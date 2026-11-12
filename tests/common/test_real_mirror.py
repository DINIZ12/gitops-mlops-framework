"""Sanity checks of schema and statistics on three real TLC files (needs ``$TLC_MIRROR``)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from mlops_framework.common.schema import COLUMN_KINDS, canonical_dtype, enforce_schema
from mlops_framework.common.stats import compute_batch_stats

pytestmark = pytest.mark.integration

# Facts verified on the real files (implementation brief, section 4.2).
REAL = {
    "2023-01": {"rows": 68_211, "joint": 0.063, "optional": ["ehail_fee"]},
    "2025-07": {"rows": 48_205, "joint": 0.108, "optional": ["ehail_fee", "cbd_congestion_fee"]},
    "2026-08": {
        "rows": 40_687,
        "joint": 0.155,
        "optional": ["ehail_fee", "cbd_congestion_fee", "request_source"],
    },
}


@pytest.mark.parametrize("month", sorted(REAL))
def test_real_file_schema_and_stats(tlc_mirror: Path, contract, month: str) -> None:
    path = tlc_mirror / "trip-data" / f"green_tripdata_{month}.parquet"
    frame, notes = enforce_schema(pd.read_parquet(path))
    for column in frame.columns:
        assert frame[column].dtype == canonical_dtype(COLUMN_KINDS[column]), column
    assert [n.column for n in notes if n.kind == "optional_column"] == REAL[month]["optional"]
    assert not [n for n in notes if n.kind == "unknown_column"]

    stats = compute_batch_stats(frame, month, contract)
    assert stats.row_count == REAL[month]["rows"]
    assert stats.joint_missing.share == pytest.approx(REAL[month]["joint"], abs=0.0005)
    assert stats.duplicates.count == 0
    assert stats.negative_distance_or_null_timestamp.count == 0
    # Usable share in line with report Table 16 (92.7 % for 2023 overall).
    assert 0.90 < stats.retained_after_duration_distance.share < 0.96
    print(
        f"\n{month}: rows={stats.row_count} joint_missing={stats.joint_missing.share:.4f} "
        f"retained_dd={stats.retained_after_duration_distance.share:.4f}"
    )
