"""Feature library on the real TLC files (needs ``$TLC_MIRROR``; run with ``-m integration``)."""

from __future__ import annotations

import importlib.util
from importlib import resources
from pathlib import Path

import pandas as pd
import pytest

from mlops_framework.common.rules import apply_record_rules
from mlops_framework.common.schema import enforce_schema
from mlops_framework.features import (
    JOINT_MISSING_BLOCK,
    MODEL_INPUTS_A,
    build_serving_frame,
    build_training_table,
)

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA = resources.files("mlops_framework.features").joinpath("data")


def test_shipped_lookup_is_the_tlc_file(tlc_mirror: Path) -> None:
    shipped = DATA.joinpath("taxi_zone_lookup.csv").read_bytes()
    assert shipped == (tlc_mirror / "misc" / "taxi_zone_lookup.csv").read_bytes()


def test_shipped_centroids_are_reproducible(tlc_mirror: Path) -> None:
    spec = importlib.util.spec_from_file_location(
        "build_zone_reference", REPO_ROOT / "scripts" / "build_zone_reference.py"
    )
    assert spec is not None
    assert spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    rows = script.zone_centroid_rows((tlc_mirror / "misc" / "taxi_zones.zip").read_bytes())
    shipped = pd.read_csv(DATA.joinpath("zone_centroids.csv").open("rb"))
    pd.testing.assert_frame_equal(pd.DataFrame(rows), shipped)


@pytest.mark.parametrize("month", ["2023-01", "2025-07", "2026-08"])
def test_real_month_parity(tlc_mirror: Path, month: str) -> None:
    raw = pd.read_parquet(tlc_mirror / "trip-data" / f"green_tripdata_{month}.parquet")
    table = build_training_table(raw, month)
    assert table.rows_out == table.rows_in - sum(table.drops.values())
    assert 0.85 < table.retained_share < 0.97

    canonical = enforce_schema(raw).frame
    kept = apply_record_rules(canonical, month)
    requests = raw.loc[
        kept.index, ["lpep_pickup_datetime", *list(MODEL_INPUTS_A[:2]), "trip_distance"]
    ].rename(columns={"lpep_pickup_datetime": "pickup_datetime"})
    for column in ("VendorID", "passenger_count", "RatecodeID", "trip_type"):
        requests[column] = raw.loc[kept.index, column]
    served = build_serving_frame(requests).reset_index(drop=True)

    # Identical except where only part of the joint block is null (documented gap).
    partial = (
        kept[["passenger_count", "RatecodeID"]].isna().all(axis=1)
        & ~kept[list(JOINT_MISSING_BLOCK)].isna().all(axis=1)
    ).to_numpy()
    mismatch = (served["missing_block"] != table.frame["missing_block"]).to_numpy()
    assert (mismatch == partial).all()
    others = [c for c in MODEL_INPUTS_A if c != "missing_block"]
    pd.testing.assert_frame_equal(served[others], table.frame[others])
