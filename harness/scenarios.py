"""Scenario generator: seeded, pure transformations of a month and the scenario store.

Two kinds of transformation:

* request-level (change a request field, then rebuild the model inputs through the feature
  library): :func:`noisy_distance`, :func:`scale_distance`, :func:`set_missing`,
  :func:`replace_pickup_zone`, followed by :func:`rebuild_table`;
* table-level (change which rows are present, or the target only): :func:`resample_rows`,
  :func:`concept_shift`.

Every function returns new frames and never changes its inputs. Each scenario is stored as a
feature table with a manifest by :func:`write_scenario`.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mlops_framework.features import (
    MODEL_INPUTS_A,
    TARGET,
    borough_of,
    build_serving_frame,
)

SCENARIO_FILE = "features.parquet"
MANIFEST_FILE = "manifest.json"
#: Airport zones of the TLC lookup: Newark (1, EWR), JFK (132), LaGuardia (138).
AIRPORT_ZONES: tuple[int, ...] = (1, 132, 138)
#: Night hours (the "night" hour band of the feature library).
NIGHT_HOURS: tuple[int, ...] = (0, 1, 2, 3, 4, 5)


# --------------------------------------------------------------------------- request level
def noisy_distance(requests: pd.DataFrame, sigma: float, seed: int) -> pd.DataFrame:
    """``trip_distance`` times ``exp(sigma * Z)``, ``Z ~ N(0, 1)`` per trip (median factor 1)."""
    if sigma < 0:
        raise ValueError("sigma must be >= 0")
    rng = np.random.default_rng(seed)
    factor = np.exp(sigma * rng.standard_normal(len(requests)))
    out = requests.copy()
    out["trip_distance"] = requests["trip_distance"].to_numpy(dtype="float64") * factor
    return out


def scale_distance(requests: pd.DataFrame, factor: float) -> pd.DataFrame:
    """``trip_distance`` times a constant ``factor``."""
    out = requests.copy()
    out["trip_distance"] = requests["trip_distance"].to_numpy(dtype="float64") * factor
    return out


def pick_rows(n: int, share: float, seed: int) -> np.ndarray:
    """Boolean mask selecting ``round(share * n)`` rows at random (seeded)."""
    if not 0 <= share <= 1:
        raise ValueError("share must be in [0, 1]")
    mask = np.zeros(n, dtype=bool)
    k = round(share * n)
    if k:
        mask[np.random.default_rng(seed).choice(n, size=k, replace=False)] = True
    return mask


def set_missing(
    requests: pd.DataFrame, columns: Sequence[str], share: float = 1.0, seed: int = 0
) -> tuple[pd.DataFrame, np.ndarray]:
    """Set ``columns`` to missing for a seeded ``share`` of the trips.

    Returns the new requests and the mask of affected trips: selected trips where at least
    one of the columns had a value before.
    """
    selected = pick_rows(len(requests), share, seed)
    out = requests.copy()
    had_value = np.zeros(len(requests), dtype=bool)
    for name in columns:
        had_value |= requests[name].notna().to_numpy() & selected
        column = out[name].copy()
        column[selected] = pd.NA
        out[name] = column
    return out, had_value


def replace_pickup_zone(
    requests: pd.DataFrame, zones: Sequence[int], share: float, seed: int
) -> tuple[pd.DataFrame, np.ndarray]:
    """Replace the pick-up zone of a seeded ``share`` of trips by a random id from ``zones``."""
    if not zones:
        raise ValueError("need at least one replacement zone")
    rng = np.random.default_rng(seed)
    selected = pick_rows(len(requests), share, int(rng.integers(2**31)))
    new_ids = rng.choice(np.asarray(zones, dtype="int64"), size=int(selected.sum()))
    out = requests.copy()
    column = out["PULocationID"].astype("Int32").copy()
    column[selected] = new_ids
    out["PULocationID"] = column
    return out, selected


def rebuild_table(table: pd.DataFrame, requests: pd.DataFrame) -> pd.DataFrame:
    """``table`` with every request-derived column rebuilt from ``requests``.

    The model inputs and ``centroid_distance`` come from :func:`build_serving_frame`
    (variants a and b), ``pickup_borough`` from the zone lookup and ``log_trip_distance``
    from the distance; the target and the other analysis columns are kept.
    """
    if len(table) != len(requests):
        raise ValueError("table and requests must be aligned (same length)")
    req = requests.reset_index(drop=True)
    out = table.reset_index(drop=True).copy()
    inputs_a = build_serving_frame(req, variant="a")
    inputs_b = build_serving_frame(req, variant="b")
    for name in MODEL_INPUTS_A:
        out[name] = inputs_a[name].astype(table[name].dtype)
    out["centroid_distance"] = inputs_b["centroid_distance"].astype("float64")
    out["pickup_borough"] = borough_of(req["PULocationID"]).astype(table["pickup_borough"].dtype)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["log_trip_distance"] = np.log(req["trip_distance"].to_numpy(dtype="float64"))
    return out


# --------------------------------------------------------------------------- table level
def zone_ids(column: pd.Series) -> np.ndarray:
    """Zone ids of a categorical zone column (``"unknown"`` -> -1)."""
    return pd.to_numeric(column, errors="coerce").fillna(-1).to_numpy(dtype="int64")


def resample_rows(
    table: pd.DataFrame, target: np.ndarray, factor: float, seed: int
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Resample ``len(table)`` rows with replacement; ``target`` rows get weight ``factor``.

    Every other row has weight 1, so the expected target share becomes
    ``factor * s / (factor * s + 1 - s)`` for an original share ``s``. Returns the new
    table (fresh index) and the shares before/after.
    """
    mask = np.asarray(target, dtype=bool)
    if len(mask) != len(table):
        raise ValueError("target mask must have one entry per row")
    if factor <= 0:
        raise ValueError("factor must be > 0")
    if not mask.any():
        raise ValueError("no target rows to over-represent")
    weights = np.where(mask, factor, 1.0)
    rng = np.random.default_rng(seed)
    rows = rng.choice(len(table), size=len(table), replace=True, p=weights / weights.sum())
    rows.sort()
    out = table.iloc[rows].reset_index(drop=True)
    share_before = float(mask.mean())
    expected = factor * share_before / (factor * share_before + 1 - share_before)
    stats = {
        "factor": factor,
        "target_rows_before": int(mask.sum()),
        "share_before": share_before,
        "share_after": float(mask[rows].mean()),
        "expected_share_after": expected,
        "distinct_source_rows": len(np.unique(rows)),
        "distinct_target_rows_after": len(np.unique(rows[mask[rows]])),
    }
    return out, stats


def busiest_zones(pickup: pd.Series, coverage: float = 0.5) -> tuple[list[str], float]:
    """Smallest set of pick-up zones whose trips make up at least ``coverage`` of all trips.

    Zones are taken in decreasing trip count (ties by zone label); returns the zones and the
    share of trips they cover.
    """
    counts = pickup.astype("str").value_counts()
    order = sorted(counts.index, key=lambda z: (-int(counts[z]), str(z)))
    total, covered, chosen = int(counts.sum()), 0, []
    for zone in order:
        chosen.append(str(zone))
        covered += int(counts[zone])
        if covered / total >= coverage:
            break
    return chosen, covered / total


def concept_shift(
    table: pd.DataFrame, zones: Iterable[str], factor: float
) -> tuple[pd.DataFrame, np.ndarray]:
    """Multiply the target of trips that start in ``zones`` by ``factor``; inputs unchanged."""
    out = table.copy()
    mask = table["PULocationID"].astype("str").isin(set(zones)).to_numpy()
    y = table[TARGET].to_numpy(dtype="float64").copy()
    y[mask] *= factor
    out[TARGET] = y
    return out, mask


# --------------------------------------------------------------------------- store
def content_hash(frame: pd.DataFrame) -> str:
    """SHA-256 of the frame's columns, dtypes and row values (independent of Parquet bytes)."""
    digest = hashlib.sha256()
    digest.update(json.dumps([[str(c), str(t)] for c, t in frame.dtypes.items()]).encode())
    values = pd.util.hash_pandas_object(frame, index=False).to_numpy(dtype="uint64")
    digest.update(values.tobytes())
    return digest.hexdigest()


def write_scenario(
    root: Path,
    name: str,
    frame: pd.DataFrame,
    *,
    source_month: str,
    seed: int | None,
    parameters: dict[str, Any],
    source_rows: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write ``<root>/<name>/features.parquet`` and its ``manifest.json``; return the manifest."""
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(directory / SCENARIO_FILE, index=False)
    manifest = {
        "scenario": name,
        "source_month": source_month,
        "seed": seed,
        "parameters": parameters,
        "rows_source": source_rows,
        "rows": len(frame),
        "content_sha256": content_hash(frame),
        "file": f"{name}/{SCENARIO_FILE}",
        **(extra or {}),
    }
    text = json.dumps(manifest, indent=2, default=_plain) + "\n"
    (directory / MANIFEST_FILE).write_text(text, encoding="utf-8")
    _update_index(root, manifest)
    return json.loads(text)


def _plain(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    return str(value)


def _update_index(root: Path, manifest: dict[str, Any]) -> None:
    """Keep ``<root>/manifest.json``: one entry per scenario (latest write wins)."""
    path = root / MANIFEST_FILE
    index: dict[str, Any] = {}
    if path.is_file():
        index = json.loads(path.read_text(encoding="utf-8"))
    entries = index.get("scenarios", {})
    entries[manifest["scenario"]] = manifest
    index = {"scenarios": dict(sorted(entries.items()))}
    path.write_text(json.dumps(index, indent=2, default=_plain) + "\n", encoding="utf-8")
