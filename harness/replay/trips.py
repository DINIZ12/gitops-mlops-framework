"""Trips of a month file: scenario at raw-record level, day filter, request bodies.

A scenario of the distribution-shift check R5 (``harness/checks/shift.py``) is applied **once
to the month's raw TLC file**, with the same harness functions and parameters as R5. The
shifted file is what the driver publishes to the bucket ``tlc-mirror`` and also what it
builds the requests from, so requests and the published file come from the same shifted
month. The raw level is the only one at which the published file can carry the shift: the
cluster ingests, validates and featurises that file itself.

* ``S1_covariate_distance_x1.2``: :func:`~harness.scenarios.scale_distance` on the raw
  ``trip_distance`` of every record (factor ``S1_FACTOR``).
* ``S2_categorical_queens_pickups`` / ``S3_temporal_night``:
  :func:`~harness.scenarios.resample_rows` of the raw records (Queens pick-ups or night pick-up
  hours get weight 3, seed ``R5_SEED``). Resampling with replacement repeats records exactly;
  the data contract fails a batch with more than 1 % exact duplicates, so these scenarios are
  refused before anything is sent (see :func:`check_contract_duplicates`).
* ``S4_concept_busiest_zones_x1.25``: durations of trips that start in the busiest pick-up
  zones (computed, as in R5, over the records the record rules keep) are multiplied by 1.25
  with :func:`~harness.scenarios.concept_shift`; the drop-off time is moved accordingly. The
  request fields are unchanged.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from harness.replay.clients import ReplayError

TRIP_KEY = "trip-data/green_tripdata_{month}.parquet"


def trip_key(month: str) -> str:
    """Object key (= path in the mirror) of a month's green trip file."""
    return TRIP_KEY.format(month=month)


def mirror_file(mirror: Path, month: str) -> Path:
    """The month's file in a local TLC mirror; :class:`ReplayError` when it is missing."""
    path = Path(mirror) / trip_key(month)
    if not path.is_file():
        raise ReplayError(f"not in the mirror: {path}")
    return path


# --------------------------------------------------------------------------- scenarios
@dataclass(frozen=True)
class ScenarioSpec:
    """A shift scenario of R5: its id, short id and parameters."""

    name: str
    short: str
    parameters: dict[str, Any]


def scenario_specs() -> dict[str, ScenarioSpec]:
    """The four synthetic scenarios of R5, by full id (parameters from ``checks/shift.py``)."""
    from harness.checks import shift

    specs = [
        ScenarioSpec("S1_covariate_distance_x1.2", "S1", {"factor": shift.S1_FACTOR}),
        ScenarioSpec(
            shift.S2_NAME,
            "S2",
            {"pickup_borough": shift.S2_BOROUGH, "factor": shift.S2_FACTOR, "seed": shift.R5_SEED},
        ),
        ScenarioSpec(
            "S3_temporal_night",
            "S3",
            {"hours": list(shift_night_hours()), "factor": shift.S3_FACTOR, "seed": shift.R5_SEED},
        ),
        ScenarioSpec(
            "S4_concept_busiest_zones_x1.25",
            "S4",
            {"coverage": shift.S4_COVERAGE, "factor": shift.S4_FACTOR},
        ),
    ]
    return {s.name: s for s in specs}


def shift_night_hours() -> tuple[int, ...]:
    from harness.scenarios import NIGHT_HOURS

    return NIGHT_HOURS


def resolve_scenario(text: str) -> ScenarioSpec:
    """A scenario by full id (``S4_concept_busiest_zones_x1.25``) or short id (``S4``)."""
    for spec in scenario_specs().values():
        if text in (spec.name, spec.short):
            return spec
    names = ", ".join(f"{s.short} ({s.name})" for s in scenario_specs().values())
    raise ReplayError(f"unknown scenario {text!r}; known: {names}")


def canonical(raw: pd.DataFrame, contract: Any) -> pd.DataFrame:
    """Raw records in the canonical schema (index kept)."""
    from mlops_framework.common.schema import enforce_schema

    return enforce_schema(
        raw, required=contract.columns.required, optional=contract.columns.optional
    ).frame


def apply_scenario(
    raw: pd.DataFrame, month: str, spec: ScenarioSpec, contract: Any
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The shifted raw month and facts about the shift (the input is not changed)."""
    from harness.scenarios import busiest_zones, concept_shift, resample_rows, scale_distance
    from mlops_framework.common.rules import DROPOFF, PICKUP, apply_record_rules, duration_minutes
    from mlops_framework.features import TARGET, borough_of

    raw = raw.reset_index(drop=True)
    p = spec.parameters
    info: dict[str, Any] = {"scenario": spec.name, "level": "raw records", "rows_before": len(raw)}
    if spec.short == "S1":
        out = scale_distance(raw, p["factor"])
        info["changed_rows"] = int((out["trip_distance"] != raw["trip_distance"]).sum())
    elif spec.short in ("S2", "S3"):
        if spec.short == "S2":
            mask = (borough_of(raw["PULocationID"]) == p["pickup_borough"]).to_numpy()
        else:
            hours = canonical(raw, contract)[PICKUP].dt.hour
            mask = hours.isin(p["hours"]).fillna(False).to_numpy(dtype=bool)
        out, stats = resample_rows(raw, mask, p["factor"], p["seed"])
        info.update(stats)
    else:
        canon = canonical(raw, contract)
        kept = apply_record_rules(
            canon, month, contract.record_rules, tuple(contract.columns.duplicate_key)
        )
        zones, covered = busiest_zones(kept["PULocationID"], p["coverage"])
        frame = raw.copy()
        frame[TARGET] = duration_minutes(canon).to_numpy()
        shifted, mask = concept_shift(frame, zones, p["factor"])
        out = raw.copy()
        new_dropoff = raw[PICKUP] + pd.to_timedelta(shifted[TARGET], unit="min")
        dropoff = out[DROPOFF].copy()
        dropoff[mask] = new_dropoff[mask].astype(dropoff.dtype)
        out[DROPOFF] = dropoff
        info.update(zones=zones, trip_share_in_zones=covered, shifted_trips=int(mask.sum()))
    info["rows_after"] = len(out)
    return out, info


def check_contract_duplicates(frame: pd.DataFrame, contract: Any) -> float:
    """Share of exact duplicates on the contract key; refuse above its fail limit."""
    from mlops_framework.common.rules import duplicate_mask

    canon = canonical(frame, contract)
    share = float(duplicate_mask(canon, tuple(contract.columns.duplicate_key)).mean())
    limit = contract.checks["duplicates"].fail
    if limit is not None and share > limit:
        raise ReplayError(
            f"the shifted month has {share:.1%} exact duplicate records (contract fail limit "
            f"{limit:.0%}): validation would quarantine it and de-duplication would undo the "
            "shift; this scenario cannot be replayed through ingestion"
        )
    return share


def write_parquet(frame: pd.DataFrame, path: Path) -> str:
    """Write ``frame`` (no index) and return the file's sha256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- requests
@dataclass
class MonthTrips:
    """Request fields of a month's records with their pick-up date, in pick-up order."""

    month: str
    requests: pd.DataFrame
    """Request fields plus ``pickup_date`` (``datetime.date``), sorted by pick-up (stable)."""
    rows: int
    outside_month: int
    """Records whose pick-up date is missing or outside the month (counted, never sent)."""

    def day(self, day: date) -> pd.DataFrame:
        """Records picked up on ``day`` (pick-up order)."""
        return self.requests.loc[self.requests["pickup_date"] == day]


def month_trips(raw: pd.DataFrame, month: str, contract: Any) -> MonthTrips:
    """Request fields of ``raw`` by pick-up date (New York local time, as in the file)."""
    from harness.frames import request_view
    from mlops_framework.common.months import Month
    from mlops_framework.common.rules import PICKUP
    from mlops_framework.features import REQUEST_FIELDS

    canon = canonical(raw.reset_index(drop=True), contract)
    for name in REQUEST_FIELDS[1:]:
        if name not in canon.columns:
            canon[name] = pd.NA
    view = request_view(canon)
    start, end = Month.parse(month).bounds()
    pickup = canon[PICKUP].reset_index(drop=True)
    inside = ((pickup >= start) & (pickup < end)).fillna(False).to_numpy(dtype=bool)
    view = view.loc[inside].copy()
    view["pickup_date"] = view["pickup_datetime"].dt.date
    view = view.sort_values("pickup_datetime", kind="mergesort").reset_index(drop=True)
    return MonthTrips(month, view, rows=len(canon), outside_month=int((~inside).sum()))


def _plain(value: Any) -> Any:
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def to_requests(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """API request bodies (one dict per trip) of request-field rows."""
    from mlops_framework.features import REQUEST_FIELDS

    out = []
    for row in frame[list(REQUEST_FIELDS)].to_dict("records"):
        trip: dict[str, Any] = {}
        for name, value in row.items():
            value = _plain(value)
            if value is None:
                trip[name] = None
            elif name == "pickup_datetime":
                trip[name] = pd.Timestamp(value).isoformat()
            elif name == "trip_distance":
                number = float(value)
                trip[name] = number if math.isfinite(number) else None
            else:
                trip[name] = int(value)
        out.append(trip)
    return out


def background_trips(
    raw: pd.DataFrame, month: str, contract: Any, limits: Any, n: int = 5000
) -> list[dict[str, Any]]:
    """Up to ``n`` valid trips of a month for the warm-up load (record rules, zone range)."""
    from mlops_framework.common.rules import apply_record_rules

    canon = canonical(raw.reset_index(drop=True), contract)
    kept = apply_record_rules(
        canon, month, contract.record_rules, tuple(contract.columns.duplicate_key)
    )
    zones_ok = np.ones(len(kept), dtype=bool)
    for name in ("PULocationID", "DOLocationID"):
        ids = kept[name]
        zones_ok &= ids.between(limits.zone_id_min, limits.zone_id_max).fillna(False).to_numpy()
    zones_ok &= kept["VendorID"].notna().to_numpy()
    kept = kept.loc[zones_ok]
    trips = month_trips(kept, month, contract)
    requests = to_requests(trips.requests.head(n))
    if not requests:
        raise ReplayError(f"background month {month} has no valid trip")
    return requests


def chunks(items: Sequence[Any], size: int) -> list[Sequence[Any]]:
    """``items`` in slices of ``size``."""
    return [items[i : i + size] for i in range(0, len(items), size)]
