"""Scenario generators: each changes only what it should and is deterministic for a seed."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from harness.checks import shift
from harness.frames import AlignedMonth, column_differences
from harness.scenarios import (
    MANIFEST_FILE,
    busiest_zones,
    concept_shift,
    content_hash,
    noisy_distance,
    pick_rows,
    rebuild_table,
    replace_pickup_zone,
    resample_rows,
    scale_distance,
    set_missing,
    write_scenario,
    zone_ids,
)
from mlops_framework.features import FEATURE_TABLE_COLUMNS, MODEL_INPUTS_A, TARGET

UNTOUCHED_ANALYSIS = [TARGET, "pickup_datetime", "release_month", "month"]


def changed_columns(a: pd.DataFrame, b: pd.DataFrame) -> set[str]:
    columns = [c for c in a.columns if c in b.columns]
    return {k for k, v in column_differences(a, b, columns).items() if v}


def test_aligned_month_matches_the_feature_library(aligned: AlignedMonth) -> None:
    assert aligned.matches_stored is None
    assert len(aligned.requests) == len(aligned.table)
    assert list(aligned.table.columns) == list(FEATURE_TABLE_COLUMNS)


def test_clean_rebuild_reproduces_the_training_table(aligned: AlignedMonth) -> None:
    rebuilt = rebuild_table(aligned.table, aligned.requests)
    assert changed_columns(rebuilt, aligned.table) == set()
    pd.testing.assert_frame_equal(rebuilt, aligned.table)


def test_noisy_distance_changes_only_the_distance(aligned: AlignedMonth) -> None:
    noisy = noisy_distance(aligned.requests, 0.1, seed=3)
    assert changed_columns(noisy, aligned.requests) == {"trip_distance"}
    rebuilt = rebuild_table(aligned.table, noisy)
    assert changed_columns(rebuilt, aligned.table) == {"trip_distance", "log_trip_distance"}
    factor = noisy["trip_distance"] / aligned.requests["trip_distance"]
    assert 0.9 < float(np.median(factor)) < 1.1


def test_noisy_distance_is_deterministic_for_a_seed(aligned: AlignedMonth) -> None:
    a = noisy_distance(aligned.requests, 0.2, seed=5)
    b = noisy_distance(aligned.requests, 0.2, seed=5)
    c = noisy_distance(aligned.requests, 0.2, seed=6)
    pd.testing.assert_frame_equal(a, b)
    assert not a["trip_distance"].equals(c["trip_distance"])
    pd.testing.assert_frame_equal(noisy_distance(aligned.requests, 0.0, 5), aligned.requests)


def test_scale_distance(aligned: AlignedMonth) -> None:
    scaled = scale_distance(aligned.requests, 1.2)
    np.testing.assert_allclose(scaled["trip_distance"], aligned.requests["trip_distance"] * 1.2)
    assert changed_columns(scaled, aligned.requests) == {"trip_distance"}


@pytest.mark.parametrize(
    ("columns", "share"),
    [(["passenger_count"], 1.0), (["RatecodeID", "trip_type"], 1.0), (["trip_type"], 0.25)],
)
def test_set_missing_changes_only_the_named_fields(
    aligned: AlignedMonth, columns: list[str], share: float
) -> None:
    out, affected = set_missing(aligned.requests, columns, share, seed=1)
    assert changed_columns(out, aligned.requests) <= set(columns)
    selected = pick_rows(len(out), share, 1)
    for name in columns:
        assert out.loc[selected, name].isna().all()
        pd.testing.assert_series_equal(
            out.loc[~selected, name], aligned.requests.loc[~selected, name]
        )
    had = aligned.requests[columns].notna().any(axis=1).to_numpy()
    np.testing.assert_array_equal(affected, had & selected)
    again, _ = set_missing(aligned.requests, columns, share, seed=1)
    pd.testing.assert_frame_equal(out, again)


def test_both_block_fields_missing_switch_the_serving_indicator(aligned: AlignedMonth) -> None:
    out, _ = set_missing(aligned.requests, ["passenger_count", "RatecodeID"])
    rebuilt = rebuild_table(aligned.table, out)
    assert (rebuilt["missing_block"] == 1).all()
    assert (rebuilt["RatecodeID"] == "unknown").all()
    assert rebuilt["passenger_count"].isna().all()


def test_replace_pickup_zone(aligned: AlignedMonth) -> None:
    zones = [104, 105]
    out, selected = replace_pickup_zone(aligned.requests, zones, 0.2, seed=4)
    assert int(selected.sum()) == round(0.2 * len(out))
    assert changed_columns(out, aligned.requests) == {"PULocationID"}
    assert set(out.loc[selected, "PULocationID"].astype(int)) <= set(zones)
    pd.testing.assert_series_equal(
        out.loc[~selected, "PULocationID"],
        aligned.requests.loc[~selected, "PULocationID"].astype("Int32"),
    )
    again, _ = replace_pickup_zone(aligned.requests, zones, 0.2, seed=4)
    pd.testing.assert_frame_equal(out, again)
    rebuilt = rebuild_table(aligned.table, out)
    assert changed_columns(rebuilt, aligned.table) <= {
        "PULocationID",
        "zone_pair",
        "centroid_distance",
        "pickup_borough",
    }
    assert not set(UNTOUCHED_ANALYSIS) & changed_columns(rebuilt, aligned.table)


def test_resample_keeps_rows_and_raises_the_target_share(aligned: AlignedMonth) -> None:
    table = aligned.table
    night = table["pickup_hour"].to_numpy() < 6
    out, stats = resample_rows(table, night, 3.0, seed=2)
    assert len(out) == len(table)
    assert stats["share_after"] > stats["share_before"]
    assert stats["share_after"] == pytest.approx(stats["expected_share_after"], abs=0.03)
    assert list(out.columns) == list(table.columns)
    again, _ = resample_rows(table, night, 3.0, seed=2)
    pd.testing.assert_frame_equal(out, again)
    with pytest.raises(ValueError, match="no target rows"):
        resample_rows(table, np.zeros(len(table), dtype=bool), 3.0, seed=2)


def test_s2_is_a_queens_pickup_resampling_with_weight_3(aligned: AlignedMonth) -> None:
    assert (shift.S2_BOROUGH, shift.S2_FACTOR) == ("Queens", 3.0)
    assert shift.S2_NAME == "S2_categorical_queens_pickups"
    table = aligned.table
    queens = (table["pickup_borough"] == shift.S2_BOROUGH).to_numpy()
    if not queens.any():
        pytest.skip("synthetic month without Queens pick-ups")
    out, stats = resample_rows(table, queens, shift.S2_FACTOR, shift.R5_SEED)
    assert len(out) == len(table)
    assert stats["share_after"] > stats["share_before"]
    assert stats["factor"] == 3.0


def test_busiest_zones_is_the_smallest_covering_set() -> None:
    pickup = pd.Series(["1"] * 40 + ["2"] * 30 + ["3"] * 20 + ["4"] * 10)
    zones, covered = busiest_zones(pickup, 0.5)
    assert zones == ["1", "2"]
    assert covered == pytest.approx(0.7)
    assert busiest_zones(pickup, 0.4) == (["1"], 0.4)


def test_concept_shift_changes_only_the_target(aligned: AlignedMonth) -> None:
    table = aligned.table
    zones, _ = busiest_zones(table["PULocationID"], 0.5)
    out, mask = concept_shift(table, zones, 1.25)
    for name in MODEL_INPUTS_A:
        assert out[name].equals(table[name])
    assert changed_columns(out, table) == {TARGET}
    np.testing.assert_allclose(out.loc[mask, TARGET], table.loc[mask, TARGET] * 1.25)
    np.testing.assert_array_equal(out.loc[~mask, TARGET], table.loc[~mask, TARGET])
    assert mask.mean() >= 0.5


def test_zone_ids() -> None:
    assert zone_ids(pd.Series(["132", "unknown", "7"])).tolist() == [132, -1, 7]


def test_write_scenario_manifest(tmp_path: Path, aligned: AlignedMonth) -> None:
    manifest = write_scenario(
        tmp_path,
        "S9_test",
        aligned.table,
        source_month="2024-04",
        seed=1,
        parameters={"factor": 2},
        source_rows=len(aligned.table),
    )
    for key in ("scenario", "source_month", "seed", "parameters", "rows", "content_sha256"):
        assert key in manifest
    stored = pd.read_parquet(tmp_path / "S9_test" / "features.parquet")
    assert content_hash(stored) == manifest["content_sha256"] == content_hash(aligned.table)
    index = json.loads((tmp_path / MANIFEST_FILE).read_text(encoding="utf-8"))
    assert index["scenarios"]["S9_test"]["rows"] == len(aligned.table)
