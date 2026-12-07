"""Static TLC zone reference: zone -> borough lookup and zone-centroid distances.

Both tables ship as package data (``mlops_framework/features/data``) and are produced by
``scripts/build_zone_reference.py``. Centroids are in NY State Plane Long Island
coordinates (US survey feet), so the planar distance divided by 5,280 is in miles.
"""

from __future__ import annotations

from functools import cache
from importlib import resources

import numpy as np
import pandas as pd

from mlops_framework.common.schema import STRING_DTYPE
from mlops_framework.features.columns import UNKNOWN

FEET_PER_MILE = 5280.0


def _read_csv(name: str, **kwargs: object) -> pd.DataFrame:
    with resources.files("mlops_framework.features").joinpath("data", name).open("rb") as fh:
        return pd.read_csv(fh, **kwargs)


def _indexed_by_location(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    frame["LocationID"] = frame["LocationID"].astype("int64")
    indexed = frame.set_index("LocationID").sort_index()
    if not indexed.index.is_unique:
        raise ValueError(f"{name}: duplicate LocationID values")
    return indexed


@cache
def load_zone_lookup() -> pd.DataFrame:
    """TLC zone lookup (``LocationID, Borough, Zone, service_zone``), indexed by LocationID.

    Read with ``keep_default_na=False``: the lookup uses the literal text ``"N/A"``
    (borough of zone 265, zone name of 264), which must not become a missing value.
    Treat the returned frame as read-only (it is cached).
    """
    frame = _read_csv(
        "taxi_zone_lookup.csv",
        keep_default_na=False,
        dtype={"Borough": STRING_DTYPE, "Zone": STRING_DTYPE, "service_zone": STRING_DTYPE},
    )
    return _indexed_by_location(frame, "taxi_zone_lookup.csv")


@cache
def load_zone_centroids() -> pd.DataFrame:
    """Zone centroids in feet (``centroid_x_ft, centroid_y_ft``), indexed by LocationID.

    Zones without geometry (264, 265) are absent. Treat the frame as read-only (cached).
    """
    return _indexed_by_location(_read_csv("zone_centroids.csv"), "zone_centroids.csv")


@cache
def _centroid_arrays() -> tuple[np.ndarray, np.ndarray]:
    """Dense x/y arrays indexed by zone id (NaN where a zone has no centroid)."""
    centroids = load_zone_centroids()
    size = int(max(centroids.index.max(), load_zone_lookup().index.max())) + 1
    xs = np.full(size, np.nan)
    ys = np.full(size, np.nan)
    ids = centroids.index.to_numpy()
    xs[ids] = centroids["centroid_x_ft"].to_numpy(dtype="float64")
    ys[ids] = centroids["centroid_y_ft"].to_numpy(dtype="float64")
    return xs, ys


def _ids_as_float(ids: pd.Series) -> np.ndarray:
    return pd.to_numeric(ids, errors="coerce").to_numpy(dtype="float64", na_value=np.nan)


def centroid_distance_miles(pu: pd.Series, do: pd.Series) -> pd.Series:
    """Straight-line distance in miles between the pick-up and drop-off zone centroids.

    NaN when either id is missing or has no centroid (264, 265, ids outside the lookup).
    Computed as ``sqrt(dx*dx + dy*dy)`` with plain NumPy operations, not ``hypot``: these
    are correctly rounded IEEE operations, so Windows and Linux give bit-identical values
    (``hypot`` comes from the platform C library and differed in the last bit).
    """
    xs, ys = _centroid_arrays()
    pu_ids, do_ids = _ids_as_float(pu), _ids_as_float(do)
    result = np.full(len(pu_ids), np.nan)
    ok = (
        ~np.isnan(pu_ids)
        & ~np.isnan(do_ids)
        & (pu_ids >= 0)
        & (pu_ids < len(xs))
        & (do_ids >= 0)
        & (do_ids < len(xs))
    )
    p, d = pu_ids[ok].astype("int64"), do_ids[ok].astype("int64")
    dx = xs[p] - xs[d]
    dy = ys[p] - ys[d]
    result[ok] = np.sqrt(dx * dx + dy * dy) / FEET_PER_MILE
    return pd.Series(result, index=pu.index, dtype="float64", name="centroid_distance")


def borough_of(ids: pd.Series) -> pd.Series:
    """Borough of each zone id from the lookup; ``"unknown"`` for missing/unlisted ids.

    Zone 264 maps to ``"Unknown"`` and 265 to ``"N/A"``, as in the TLC lookup.
    """
    boroughs = load_zone_lookup()["Borough"]
    keys = pd.to_numeric(ids, errors="coerce").astype("Int64")
    mapped = keys.map(boroughs)
    return mapped.astype(STRING_DTYPE).fillna(UNKNOWN).rename("pickup_borough")
