"""Daily drift on synthetic windows (pure computation; the MLflow run is tested in test_runs)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, timedelta
from typing import Any

import pandas as pd
import pytest

from mlops_framework.common.config import MonitoringConfig
from mlops_framework.common.storage import DataStore
from mlops_framework.monitoring.drift import (
    compute_drift,
    drift_report_key,
    parse_day,
    store_drift_report,
)
from mlops_framework.monitoring.reference import publish_reference

MODEL = "nyc-green-duration"
DAY = date(2024, 2, 10)


@pytest.fixture
def store_with_reference(
    memory_store: DataStore,
    feature_table: pd.DataFrame,
    write_features: Callable[..., None],
    monitoring_config: MonitoringConfig,
) -> DataStore:
    write_features(memory_store, "2024-01", feature_table)
    publish_reference(
        memory_store,
        model=MODEL,
        version="1",
        run_id="run",
        train_window="2024-01..2024-01",
        features=monitoring_config.drift.features,
    )
    return memory_store


@pytest.fixture
def fill_window(
    write_log: Callable[..., str], make_record: Callable[..., dict], to_requests: Callable
) -> Callable[..., int]:
    """Spread request records of ``frame`` over the 7 days before ``day``; return their count."""

    def _fill(
        store: DataStore,
        frame: pd.DataFrame,
        day: date = DAY,
        *,
        change: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        warmup: int = 0,
    ) -> int:
        requests = to_requests(frame)
        if change is not None:
            requests = [change(r) for r in requests]
        per_day: dict[date, list[dict]] = {}
        for i, inputs in enumerate(requests):
            d = day - timedelta(days=1 + i % 7)
            per_day.setdefault(d, []).append(make_record(inputs, request_id=f"r{i}"))
        for i in range(warmup):
            per_day[day - timedelta(days=1)].append(
                make_record(requests[0], request_id=f"w{i}", traffic_class="warmup")
            )
        for d, records in per_day.items():
            write_log(store, d, records)
        return len(requests)

    return _fill


def _run(store: DataStore, config: MonitoringConfig, day: date = DAY, **kw: Any) -> dict:
    return compute_drift(day, store=store, config=config, model=MODEL, champion_version="1", **kw)


def _scores(report: dict) -> dict[str, float]:
    return {f["name"]: f["score"] for f in report["features"]}


def test_no_shift(
    store_with_reference: DataStore,
    feature_table: pd.DataFrame,
    fill_window: Callable[..., int],
    small_window_config: MonitoringConfig,
) -> None:
    n = fill_window(store_with_reference, feature_table, warmup=5)
    report = _run(store_with_reference, small_window_config)
    assert report["status"] == "ok"
    assert report["window"] == {
        "start": "2024-02-03",
        "end": "2024-02-10",
        "rows": n,
        "warmup_rows_excluded": 5,
        "objects": 7,
        "unparsed_records": 0,
        "unreadable_objects": 0,
        "duplicates_dropped": 0,
    }
    assert report["reference"] == {
        "key": "nyc-green-duration/v1/reference.parquet",
        "rows": len(feature_table),
        "months": ["2024-01"],
    }
    assert all(score == pytest.approx(0.0, abs=1e-12) for score in _scores(report).values())
    assert report["drifted_features"] == []
    assert report["significant_drift"] is False
    row = report["features"][0]
    assert set(row) >= {
        "name",
        "kind",
        "statistic",
        "score",
        "threshold",
        "drifted",
        "drifted_previous_days",
        "persistent",
        "n_reference",
        "n_current",
    }
    assert row["n_current"] == n
    passengers = next(f for f in report["features"] if f["name"] == "passenger_count")
    assert passengers["n_current"] == feature_table["passenger_count"].notna().sum()
    assert report["previous_reports"] == [
        {"date": "2024-02-09", "found": False, "counts": False, "reason": "missing"}
    ]


def test_shifted_numerical_feature(
    store_with_reference: DataStore,
    feature_table: pd.DataFrame,
    fill_window: Callable[..., int],
    small_window_config: MonitoringConfig,
) -> None:
    fill_window(
        store_with_reference,
        feature_table,
        change=lambda r: r | {"trip_distance": r["trip_distance"] * 1.6},
    )
    report = _run(store_with_reference, small_window_config)
    assert report["drifted_features"] == ["trip_distance"]
    assert _scores(report)["trip_distance"] >= 0.1
    assert report["significant_drift"] is False  # first day: not persistent yet


def test_shifted_categorical_feature(
    store_with_reference: DataStore,
    feature_table: pd.DataFrame,
    fill_window: Callable[..., int],
    small_window_config: MonitoringConfig,
) -> None:
    fill_window(store_with_reference, feature_table, change=lambda r: r | {"VendorID": 1})
    report = _run(store_with_reference, small_window_config)
    assert report["drifted_features"] == ["VendorID"]
    vendor = next(f for f in report["features"] if f["name"] == "VendorID")
    assert vendor["statistic"] == "jensen_shannon_distance"


def test_persistence_over_two_days(
    store_with_reference: DataStore,
    feature_table: pd.DataFrame,
    fill_window: Callable[..., int],
    small_window_config: MonitoringConfig,
) -> None:
    def longer(r: dict) -> dict:
        return r | {"trip_distance": r["trip_distance"] * 2}

    fill_window(store_with_reference, feature_table, change=longer)
    first_day = DAY - timedelta(days=1)
    first = _run(store_with_reference, small_window_config, day=first_day)
    assert first["drifted_features"] == ["trip_distance"]
    store_drift_report(store_with_reference, first)
    assert store_with_reference.exists("monitoring", drift_report_key(first_day))

    second = _run(store_with_reference, small_window_config)
    assert second["previous_reports"] == [  # same champion, status ok: counts as before
        {"date": "2024-02-09", "found": True, "counts": True, "reason": None}
    ]
    distance = next(f for f in second["features"] if f["name"] == "trip_distance")
    assert distance["drifted_previous_days"] == ["2024-02-09"]
    assert distance["persistent"] is True
    assert second["persistent_features"] == ["trip_distance"]
    assert second["significant_drift"] is True


def test_missing_previous_report_means_not_drifted(
    store_with_reference: DataStore,
    feature_table: pd.DataFrame,
    fill_window: Callable[..., int],
    small_window_config: MonitoringConfig,
) -> None:
    fill_window(store_with_reference, feature_table, change=lambda r: r | {"VendorID": 1})
    three = small_window_config.model_copy(
        update={"drift": small_window_config.drift.model_copy(update={"persistence_days": 3})}
    )
    # day-1 drifted on VendorID, day-2 missing
    store_drift_report(
        store_with_reference,
        {
            "date": "2024-02-09",
            "status": "ok",
            "champion_version": "1",
            "features": [{"name": "VendorID", "drifted": True}],
        },
    )
    report = _run(store_with_reference, three)
    assert report["previous_reports"] == [
        {"date": "2024-02-09", "found": True, "counts": True, "reason": None},
        {"date": "2024-02-08", "found": False, "counts": False, "reason": "missing"},
    ]
    vendor = next(f for f in report["features"] if f["name"] == "VendorID")
    assert vendor["drifted"] is True
    assert vendor["drifted_previous_days"] == ["2024-02-09"]
    assert vendor["persistent"] is False
    assert report["significant_drift"] is False


def test_insufficient_data(
    store_with_reference: DataStore,
    feature_table: pd.DataFrame,
    fill_window: Callable[..., int],
    monitoring_config: MonitoringConfig,
) -> None:
    n = fill_window(
        store_with_reference,
        feature_table.head(300),
        change=lambda r: r | {"VendorID": 1},
    )
    assert n < monitoring_config.drift.min_window_rows
    report = _run(store_with_reference, monitoring_config)
    assert report["status"] == "insufficient_data"
    assert _scores(report)["VendorID"] >= 0.1  # scored, but never counted as drifted
    assert report["drifted_features"] == []
    assert not any(f["drifted"] for f in report["features"])


def test_empty_window(store_with_reference: DataStore, monitoring_config: MonitoringConfig) -> None:
    report = _run(store_with_reference, monitoring_config)
    assert report["status"] == "insufficient_data"
    assert report["window"]["rows"] == 0
    assert all(f["score"] is None and f["error"] for f in report["features"])


def test_no_champion_and_no_reference(
    memory_store: DataStore, monitoring_config: MonitoringConfig
) -> None:
    none = compute_drift(
        DAY, store=memory_store, config=monitoring_config, model=MODEL, champion_version=None
    )
    assert none["status"] == "no_champion"
    assert none["features"] == []
    assert none["reference"] is None
    missing = compute_drift(
        DAY, store=memory_store, config=monitoring_config, model=MODEL, champion_version="4"
    )
    assert missing["status"] == "no_reference"
    assert missing["reference"] == {
        "key": "nyc-green-duration/v4/reference.parquet",
        "rows": None,
        "months": None,
    }


def test_rerun_overwrites_the_report(memory_store: DataStore) -> None:
    store_drift_report(memory_store, {"date": "2024-02-10", "status": "ok"})
    store_drift_report(memory_store, {"date": "2024-02-10", "status": "no_champion"})
    stored = memory_store.read_json("monitoring", "drift/dt=2024-02-10/report.json")
    assert stored["status"] == "no_champion"


@pytest.mark.parametrize("bad", ["2024-2-10", "20240210", "2024-02-30"])
def test_parse_day_rejects_other_forms(bad: str) -> None:
    with pytest.raises(ValueError):  # noqa: PT011 - two different messages
        parse_day(bad)


def _longer(r: dict) -> dict:
    return r | {"trip_distance": r["trip_distance"] * 2}


def test_champion_change_restarts_persistence(
    store_with_reference: DataStore,
    feature_table: pd.DataFrame,
    fill_window: Callable[..., int],
    small_window_config: MonitoringConfig,
) -> None:
    """M3-03: d-1 judged against v1, d against v2: d is a first reading, d+1 counts."""
    publish_reference(
        store_with_reference,
        model=MODEL,
        version="2",
        run_id="run2",
        train_window="2024-01..2024-01",
        features=small_window_config.drift.features,
    )
    fill_window(store_with_reference, feature_table, change=_longer)
    before = DAY - timedelta(days=1)
    first = _run(store_with_reference, small_window_config, day=before)  # champion 1
    assert first["drifted_features"] == ["trip_distance"]
    store_drift_report(store_with_reference, first)

    def run_v2(day: date) -> dict:
        return compute_drift(
            day,
            store=store_with_reference,
            config=small_window_config,
            model=MODEL,
            champion_version=2,  # compared as str with the stored "1"/"2"
        )

    today = run_v2(DAY)
    distance = next(f for f in today["features"] if f["name"] == "trip_distance")
    assert distance["drifted"] is True
    assert distance["drifted_previous_days"] == []
    assert distance["persistent"] is False
    assert today["significant_drift"] is False
    assert today["previous_reports"] == [
        {"date": "2024-02-09", "found": True, "counts": False, "reason": "other_champion"}
    ]
    store_drift_report(store_with_reference, today)

    tomorrow = run_v2(DAY + timedelta(days=1))
    distance = next(f for f in tomorrow["features"] if f["name"] == "trip_distance")
    assert distance["drifted"] is True
    assert distance["persistent"] is True
    assert tomorrow["significant_drift"] is True
    assert tomorrow["previous_reports"] == [
        {"date": "2024-02-10", "found": True, "counts": True, "reason": None}
    ]


def test_previous_report_without_status_ok_does_not_count(
    store_with_reference: DataStore,
    feature_table: pd.DataFrame,
    fill_window: Callable[..., int],
    small_window_config: MonitoringConfig,
) -> None:
    fill_window(store_with_reference, feature_table, change=_longer)
    store_drift_report(
        store_with_reference,
        {
            "date": "2024-02-09",
            "status": "insufficient_data",
            "champion_version": "1",
            "features": [{"name": "trip_distance", "drifted": True}],
        },
    )
    report = _run(store_with_reference, small_window_config)
    assert report["previous_reports"][0]["reason"] == "insufficient_data"
    assert report["significant_drift"] is False
