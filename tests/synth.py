"""Synthetic NYC green-taxi batches for offline tests.

:func:`make_raw_batch` builds one monthly batch with the physical dtypes of a chosen era of
the real TLC files (report brief 4.2), a joint missing block, invalid records with exact,
controllable counts, and durations that are a noisy function of distance, pick-up hour and
zone, so that models trained on synthetic months can learn something.

Every injected anomaly has an exact count ``expected_count(share, n)``; anomaly row sets are
disjoint, so the statistics of a batch can be asserted exactly. The "world" (zone speeds,
zone popularity) is fixed and independent of ``seed``, so different months share it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

Era = Literal["2023", "2025", "2026"]
_CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"

JOINT_BLOCK = [
    "passenger_count",
    "RatecodeID",
    "payment_type",
    "store_and_fwd_flag",
    "congestion_surcharge",
]

_WORLD_SEED = 20230101
_world = np.random.default_rng(_WORLD_SEED)
#: Popular zones (real Manhattan/Brooklyn/Queens ids) carry most trips.
POPULAR_ZONES = np.array(
    [7, 41, 42, 74, 75, 82, 95, 97, 129, 130, 166, 181, 244, 255, 260, 25, 65, 66, 236, 116]
)
_POPULAR_WEIGHTS = 1.0 / np.arange(1, len(POPULAR_ZONES) + 1) ** 0.8
_POPULAR_WEIGHTS = _POPULAR_WEIGHTS / _POPULAR_WEIGHTS.sum()
#: Speed multiplier per zone id 0..265 (index = zone id).
ZONE_SPEED = _world.uniform(0.7, 1.3, size=266)
#: Mean speed multiplier per pick-up hour (slower in the peaks).
HOUR_SPEED = np.array(
    [
        1.35,
        1.4,
        1.45,
        1.45,
        1.4,
        1.3,
        1.05,
        0.85,
        0.8,
        0.9,
        1.0,
        1.0,
        0.95,
        0.95,
        0.9,
        0.85,
        0.8,
        0.8,
        0.85,
        0.95,
        1.05,
        1.15,
        1.2,
        1.3,
    ]
)
_HOUR_WEIGHTS = np.array(
    [2, 1.5, 1, 0.8, 0.7, 1, 2.5, 4, 5, 5, 5, 5, 5, 5, 5.5, 6, 6.5, 7, 7, 6, 5, 4, 3.5, 3]
)
_HOUR_WEIGHTS = _HOUR_WEIGHTS / _HOUR_WEIGHTS.sum()
BASE_SPEED_MPH = 11.0


def expected_count(share: float, n: int) -> int:
    """Number of rows that :func:`make_raw_batch` injects for ``share`` of ``n`` rows."""
    return round(share * n)


def make_raw_batch(
    month: str,
    n: int = 5000,
    seed: int = 0,
    *,
    era: Era = "2023",
    null_share: float = 0.07,
    trip_type_extra_null_share: float = 0.0,
    outside_month_share: float = 0.0002,
    non_positive_share: float = 0.0013,
    short_share: float = 0.025,
    long_share: float = 0.015,
    zero_distance_share: float = 0.05,
    far_distance_share: float = 0.0007,
    negative_distance_share: float = 0.0,
    null_timestamp_share: float = 0.0,
    negative_fare_share: float = 0.003,
    passenger_zero_share: float = 0.008,
    passenger_high_share: float = 0.0002,
    unknown_zone_share: float = 0.012,
    duplicate_share: float = 0.0,
) -> pd.DataFrame:
    """A synthetic raw batch for release ``month`` ("YYYY-MM") with the dtypes of ``era``.

    Anomaly shares (each an exact count, on disjoint rows):
    ``outside_month_share`` pick-ups in the previous month; ``non_positive_share`` drop-off
    <= pick-up; ``short_share`` 0 < duration < 1 min; ``long_share`` duration > 60 min;
    ``zero_distance_share`` distance 0; ``far_distance_share`` distance > 100;
    ``negative_distance_share`` distance < 0; ``null_timestamp_share`` missing drop-off;
    ``unknown_zone_share`` pick-up or drop-off zone 264/265; ``duplicate_share`` exact copies
    of other rows. ``null_share`` rows form the joint missing block (all five columns null,
    trip_type null too); ``trip_type_extra_null_share`` more rows miss only trip_type.
    ``negative_fare_share``, ``passenger_zero_share`` and ``passenger_high_share`` (7-9) are
    drawn from rows outside the joint block and outside every other anomaly set.
    """
    rng = np.random.default_rng(seed)
    start = pd.Timestamp(f"{month}-01")
    end = start + pd.offsets.MonthBegin(1)
    month_seconds = int((end - start).total_seconds())

    # ---------------------------------------------------------------- clean trips
    hour = rng.choice(24, size=n, p=_HOUR_WEIGHTS)
    day_offset = rng.integers(0, month_seconds // 86400, size=n)
    second_in_hour = rng.integers(0, 3600, size=n)
    pickup = (
        start
        + pd.to_timedelta(day_offset, unit="D")
        + pd.to_timedelta(hour, unit="h")
        + pd.to_timedelta(second_in_hour, unit="s")
    )
    pu = _draw_zones(rng, n)
    do = _draw_zones(rng, n)
    distance = np.clip(rng.lognormal(mean=0.8, sigma=0.7, size=n), 0.1, 40.0).round(2)
    speed = BASE_SPEED_MPH * HOUR_SPEED[hour] * np.sqrt(ZONE_SPEED[pu] * ZONE_SPEED[do])
    duration = 2.0 + 60.0 * distance / speed
    duration = duration * rng.lognormal(mean=0.0, sigma=0.15, size=n)
    duration = np.clip(duration, 1.5, 59.0)

    # ---------------------------------------------------------------- anomalies (disjoint rows)
    order = rng.permutation(n)
    cursor = 0

    def take(share: float) -> np.ndarray:
        nonlocal cursor
        k = expected_count(share, n)
        if cursor + k > n:
            raise ValueError("anomaly shares add up to more than the batch")
        rows = order[cursor : cursor + k]
        cursor += k
        return rows

    rows_outside = take(outside_month_share)
    rows_nonpos = take(non_positive_share)
    rows_short = take(short_share)
    rows_long = take(long_share)
    rows_zero = take(zero_distance_share)
    rows_far = take(far_distance_share)
    rows_negdist = take(negative_distance_share)
    rows_nullts = take(null_timestamp_share)
    rows_unknown = take(unknown_zone_share)
    rows_negfare = take(negative_fare_share)
    rows_pzero = take(passenger_zero_share)
    rows_phigh = take(passenger_high_share)
    rows_tt_null = take(trip_type_extra_null_share)
    n_dup = expected_count(duplicate_share, n)
    rows_dup_target = take(duplicate_share)
    rows_dup_source = take(duplicate_share)
    # Joint missing block: any rows not used for passenger/fare/duplicate anomalies.
    reserved = np.concatenate(
        [rows_negfare, rows_pzero, rows_phigh, rows_tt_null, rows_dup_target, rows_dup_source]
    )
    pool = np.setdiff1d(order, reserved, assume_unique=True)
    rows_null = rng.choice(pool, size=expected_count(null_share, n), replace=False)

    pickup_s = pd.Series(pickup)
    pickup_s.iloc[rows_outside] = start - pd.to_timedelta(
        rng.integers(60, 86400, size=len(rows_outside)), unit="s"
    )
    duration[rows_nonpos] = -rng.uniform(0.0, 5.0, size=len(rows_nonpos))
    duration[rows_nonpos[: len(rows_nonpos) // 2]] = 0.0
    duration[rows_short] = rng.uniform(0.05, 0.95, size=len(rows_short))
    duration[rows_long] = rng.uniform(61.0, 300.0, size=len(rows_long))
    distance[rows_zero] = 0.0
    distance[rows_far] = rng.uniform(101.0, 500.0, size=len(rows_far)).round(2)
    distance[rows_negdist] = -rng.uniform(0.1, 5.0, size=len(rows_negdist)).round(2)
    half = len(rows_unknown) // 2
    pu[rows_unknown[:half]] = rng.choice([264, 265], size=half)
    do[rows_unknown[half:]] = rng.choice([264, 265], size=len(rows_unknown) - half)

    dropoff_s = pickup_s + pd.to_timedelta(np.round(duration * 60.0), unit="s")
    dropoff_s.iloc[rows_nullts] = pd.NaT

    # ---------------------------------------------------------------- other fields
    passenger = rng.choice([1, 2, 3, 4, 5, 6], size=n, p=[0.8, 0.1, 0.04, 0.03, 0.02, 0.01])
    passenger = passenger.astype("float64")
    passenger[rows_pzero] = 0
    passenger[rows_phigh] = rng.choice([7, 8, 9], size=len(rows_phigh))
    ratecode = rng.choice([1, 2, 3, 4, 5, 99], size=n, p=[0.95, 0.005, 0.002, 0.003, 0.038, 0.002])
    payment = rng.choice([1, 2, 3, 4], size=n, p=[0.6, 0.37, 0.02, 0.01])
    trip_type = np.where(ratecode == 5, 2, 1).astype("float64")
    vendor_codes = [1, 2] if era == "2023" else [1, 2, 6]
    vendor_p = [0.15, 0.85] if era == "2023" else [0.12, 0.85, 0.03]
    vendor = rng.choice(vendor_codes, size=n, p=vendor_p)
    flag = np.where(rng.random(n) < 0.004, "Y", "N").astype(object)

    abs_minutes = np.abs(duration)
    fare = (3.0 + 2.5 * np.abs(distance) + 0.5 * abs_minutes).round(2)
    fare[rows_negfare] = -fare[rows_negfare]
    extra = rng.choice([0.0, 0.5, 1.0, 2.5], size=n)
    mta_tax = np.full(n, 0.5)
    tip = np.where(payment == 1, (fare.clip(0) * rng.uniform(0.1, 0.25, size=n)).round(2), 0.0)
    tolls = np.where(rng.random(n) < 0.02, 6.94, 0.0)
    improvement = np.full(n, 1.0)
    congestion = np.where(rng.random(n) < 0.25, 2.75, 0.0)
    cbd = np.where(rng.random(n) < 0.1, 0.75, 0.0)
    total = (fare + extra + mta_tax + tip + tolls + improvement + congestion).round(2)
    if era != "2023":
        total = (total + cbd).round(2)

    ratecode_f = ratecode.astype("float64")
    payment_f = payment.astype("float64")
    congestion_f = congestion.astype("float64")
    for arr in (passenger, ratecode_f, payment_f, congestion_f, trip_type):
        arr[rows_null] = np.nan
    trip_type[rows_tt_null] = np.nan
    flag[rows_null] = None

    frame = pd.DataFrame(
        {
            "VendorID": vendor,
            "lpep_pickup_datetime": pickup_s.astype("datetime64[us]").to_numpy(),
            "lpep_dropoff_datetime": dropoff_s.astype("datetime64[us]").to_numpy(),
            "store_and_fwd_flag": flag,
            "RatecodeID": ratecode_f,
            "PULocationID": pu,
            "DOLocationID": do,
            "passenger_count": passenger,
            "trip_distance": distance,
            "fare_amount": fare,
            "extra": extra,
            "mta_tax": mta_tax,
            "tip_amount": tip,
            "tolls_amount": tolls,
            "ehail_fee": np.full(n, np.nan),
            "improvement_surcharge": improvement,
            "total_amount": total,
            "payment_type": payment_f,
            "trip_type": trip_type,
            "congestion_surcharge": congestion_f,
        }
    )
    if era != "2023":
        frame["cbd_congestion_fee"] = cbd
    if era == "2026":
        source = np.full(n, None, dtype=object)
        source[rng.random(n) < 0.05] = "app"
        frame["request_source"] = source

    if n_dup:
        for col in frame.columns:
            values = frame[col].to_numpy(copy=True)
            values[rows_dup_target] = values[rows_dup_source]
            frame[col] = values
    return _apply_era_dtypes(frame, era)


def _draw_zones(rng: np.random.Generator, n: int) -> np.ndarray:
    popular = rng.choice(POPULAR_ZONES, size=n, p=_POPULAR_WEIGHTS)
    anywhere = rng.integers(1, 264, size=n)
    return np.where(rng.random(n) < 0.85, popular, anywhere).astype("int64")


_INT_CODES = ["RatecodeID", "passenger_count", "payment_type", "trip_type"]
_IDS = ["VendorID", "PULocationID", "DOLocationID"]
_FLOATS = [
    "trip_distance",
    "fare_amount",
    "extra",
    "mta_tax",
    "tip_amount",
    "tolls_amount",
    "improvement_surcharge",
    "total_amount",
    "congestion_surcharge",
]


def _apply_era_dtypes(frame: pd.DataFrame, era: Era) -> pd.DataFrame:
    """Give the frame the dtypes a reader sees for the physical types of ``era``."""
    out = {}
    for col in frame.columns:
        s = frame[col]
        if col in ("lpep_pickup_datetime", "lpep_dropoff_datetime"):
            out[col] = s.astype("datetime64[us]")
        elif col in _IDS:
            out[col] = s.astype("int64" if era == "2023" else "int32")
        elif col in _INT_CODES:
            # 2023: double; later: int64 with nulls (nullable Int64 keeps int64 physically).
            out[col] = s.astype("float64" if era == "2023" else "Int64")
        elif col in ("store_and_fwd_flag", "request_source"):
            out[col] = s.astype("str" if era == "2023" else pd.ArrowDtype(pa.large_string()))
        elif col == "ehail_fee":
            # 2023: Arrow null type, read by pandas as an all-None object column.
            out[col] = (
                pd.Series([None] * len(s), dtype=object) if era == "2023" else s.astype("float64")
            )
        else:
            out[col] = s.astype("float64")
    return pd.DataFrame(out)


def raw_arrow_schema(era: Era) -> pa.Schema:
    """Exact physical Arrow schema of the real TLC files of ``era``."""
    ids = pa.int64() if era == "2023" else pa.int32()
    codes = pa.float64() if era == "2023" else pa.int64()
    text = pa.string() if era == "2023" else pa.large_string()
    fields = [
        ("VendorID", ids),
        ("lpep_pickup_datetime", pa.timestamp("us")),
        ("lpep_dropoff_datetime", pa.timestamp("us")),
        ("store_and_fwd_flag", text),
        ("RatecodeID", codes),
        ("PULocationID", ids),
        ("DOLocationID", ids),
        ("passenger_count", codes),
        *[(c, pa.float64()) for c in _FLOATS[:6]],
        ("ehail_fee", pa.null() if era == "2023" else pa.float64()),
        ("improvement_surcharge", pa.float64()),
        ("total_amount", pa.float64()),
        ("payment_type", codes),
        ("trip_type", codes),
        ("congestion_surcharge", pa.float64()),
    ]
    if era != "2023":
        fields.append(("cbd_congestion_fee", pa.float64()))
    if era == "2026":
        fields.append(("request_source", pa.large_string()))
    return pa.schema(fields)


def small_batch_contract(contract: Any, min_rows: int = 100) -> Any:
    """``contract`` with a lower ``min_rows``, so that small synthetic batches can pass."""
    return contract.model_copy(update={"min_rows": min_rows})


def run_data_path(
    store: Any,
    month: str,
    batch: pd.DataFrame,
    work_dir: str | Path,
    *,
    contract: Any,
    era: Era = "2023",
    ingest: bool = True,
    validate: bool = True,
    features: bool = True,
) -> dict[str, Any]:
    """Run the real data steps on a synthetic batch: ingest, validate, build features.

    The batch is written as a TLC file into a local mirror under ``work_dir`` and ingested
    from there (``ingest=False`` stores it in the raw stage without ingest metadata).
    ``validate=False`` stops after the raw stage. The feature step runs only when
    ``features`` and the batch did not fail the contract. Returns
    ``{"report": ValidationReport | None, "features_meta": dict | None}``.
    """
    from mlops_framework.common.config import load_base_config
    from mlops_framework.common.storage import raw_key
    from mlops_framework.features.pipeline import features_month
    from mlops_framework.ingestion.ingest import ingest_month
    from mlops_framework.ingestion.source import TripSource
    from mlops_framework.validation.pipeline import validate_month

    mirror = Path(work_dir) / "mirror"
    local = write_raw_parquet(batch, mirror / "trip-data" / f"green_tripdata_{month}.parquet", era)
    if ingest:
        settings = load_base_config(_CONFIG_DIR, apply_env=False).source
        ingest_month(month, TripSource(settings, str(mirror)), store)
    else:
        store.put_file(local, "raw", raw_key(month))
    if not validate:
        return {"report": None, "features_meta": None}
    report = validate_month(month, store, contract)
    meta = None
    if features and report.status != "fail":
        meta = features_month(month, store, contract=contract)
    return {"report": report, "features_meta": meta}


def write_raw_parquet(frame: pd.DataFrame, path: str | Path, era: Era) -> Path:
    """Write a batch with the exact physical Parquet schema of ``era``."""
    schema = raw_arrow_schema(era)
    arrays = []
    for f in schema:
        if pa.types.is_null(f.type):
            arrays.append(pa.nulls(len(frame)))
        else:
            arrays.append(pa.array(frame[f.name], type=f.type, from_pandas=True))
    table = pa.Table.from_arrays(arrays, schema=schema)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, target)
    return target
