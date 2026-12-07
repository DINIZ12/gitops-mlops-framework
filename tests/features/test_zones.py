"""Zone reference: lookup, borough mapping and centroid distances."""

from __future__ import annotations

import hashlib
import json
import math
from importlib import resources

import numpy as np
import pandas as pd
import pytest

from mlops_framework.features import (
    FEATURE_SET_VERSION,
    borough_of,
    centroid_distance_miles,
    load_zone_centroids,
    load_zone_lookup,
)
from mlops_framework.features.zones import FEET_PER_MILE


def test_feature_set_version_marks_the_hypot_free_centroid_distance() -> None:
    assert FEATURE_SET_VERSION == "1.0.1"


def test_lookup_keeps_literal_na_text() -> None:
    lookup = load_zone_lookup()
    assert len(lookup) == 265
    assert list(lookup.index[:3]) == [1, 2, 3]
    assert lookup.loc[264, "Borough"] == "Unknown"
    assert lookup.loc[265, "Borough"] == "N/A"
    assert lookup.loc[264, "Zone"] == "N/A"
    assert not lookup.isna().any().any()


def test_shipped_lookup_bytes_match_the_recorded_source_hash() -> None:
    """The packaged lookup is the unchanged TLC file (CRLF) on every checkout (.gitattributes)."""
    data = resources.files("mlops_framework.features").joinpath("data")
    reference = json.loads(data.joinpath("zone_reference.json").read_text("utf-8"))
    shipped = data.joinpath("taxi_zone_lookup.csv").read_bytes()
    assert b"\r\n" in shipped
    assert hashlib.sha256(shipped).hexdigest() == reference["sources"]["misc/taxi_zone_lookup.csv"]


def test_centroids_exist_for_every_zone_with_geometry() -> None:
    centroids = load_zone_centroids()
    assert len(centroids) == 263
    assert set(centroids.index) == set(range(1, 264))
    assert {264, 265}.isdisjoint(centroids.index)


def test_loaders_are_cached() -> None:
    assert load_zone_lookup() is load_zone_lookup()
    assert load_zone_centroids() is load_zone_centroids()


def test_borough_lookup_including_unknown_zones() -> None:
    ids = pd.Series([1, 132, 236, 264, 265, None, 999], dtype="Int32")
    assert borough_of(ids).tolist() == [
        "EWR",
        "Queens",
        "Manhattan",
        "Unknown",
        "N/A",
        "unknown",
        "unknown",
    ]


def test_centroid_distance_is_symmetric_and_zero_on_the_diagonal() -> None:
    rng = np.random.default_rng(0)
    pu = pd.Series(rng.integers(1, 264, size=500), dtype="Int32")
    do = pd.Series(rng.integers(1, 264, size=500), dtype="Int32")
    forward = centroid_distance_miles(pu, do)
    backward = centroid_distance_miles(do, pu)
    np.testing.assert_array_equal(forward.to_numpy(), backward.to_numpy())
    assert (forward >= 0).all()
    same = centroid_distance_miles(pu, pu)
    assert (same == 0.0).all()


def test_centroid_distance_is_bit_identical_to_sqrt_per_row() -> None:
    """sqrt(dx*dx + dy*dy) with correctly rounded operations, never the platform hypot."""
    centroids = load_zone_centroids()
    ids = centroids.index.to_numpy()
    pu_ids, do_ids = np.repeat(ids, len(ids)), np.tile(ids, len(ids))
    distance = centroid_distance_miles(
        pd.Series(pu_ids, dtype="Int32"), pd.Series(do_ids, dtype="Int32")
    ).to_numpy()
    x = centroids["centroid_x_ft"].to_dict()
    y = centroids["centroid_y_ft"].to_dict()
    expected = []
    for p, d in zip(pu_ids.tolist(), do_ids.tolist(), strict=True):
        dx, dy = x[p] - x[d], y[p] - y[d]
        expected.append(math.sqrt(dx * dx + dy * dy) / FEET_PER_MILE)
    assert len(distance) == 263 * 263
    assert distance.tobytes() == np.array(expected, dtype="float64").tobytes()


def test_centroid_distance_does_not_call_hypot(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_hypot(*args: object, **kwargs: object) -> None:
        raise AssertionError("np.hypot rounds differently on Windows and Linux")

    monkeypatch.setattr(np, "hypot", no_hypot)
    pu = pd.Series([132, 1], dtype="Int32")
    do = pd.Series([230, 2], dtype="Int32")
    assert centroid_distance_miles(pu, do).notna().all()


def test_centroid_distance_is_nan_without_geometry() -> None:
    pu = pd.Series([264, 265, 1, None, 0, 400], dtype="Int32")
    do = pd.Series([1, 2, 265, 1, 1, 1], dtype="Int32")
    assert centroid_distance_miles(pu, do).isna().all()


def test_centroid_distance_is_in_miles() -> None:
    # JFK Airport (132) to Times Sq/Theatre District (230): about 13 miles in a straight line.
    jfk_times_square = centroid_distance_miles(pd.Series([132]), pd.Series([230])).iloc[0]
    assert jfk_times_square == pytest.approx(13.0, abs=1.0)
    # Neighbouring zones are close together.
    neighbours = centroid_distance_miles(pd.Series([237]), pd.Series([236])).iloc[0]
    assert 0 < neighbours < 1.5


def test_centroid_distance_keeps_the_index() -> None:
    pu = pd.Series([1, 2], index=[10, 20])
    do = pd.Series([2, 1], index=[10, 20])
    assert list(centroid_distance_miles(pu, do).index) == [10, 20]
