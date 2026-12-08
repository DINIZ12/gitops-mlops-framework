"""Monthly performance: the Eq. (12) condition and the join of predictions and labels."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import pandas as pd
import pytest

from mlops_framework.common.config import MonitoringConfig
from mlops_framework.common.months import Month
from mlops_framework.common.storage import DataStore
from mlops_framework.features.columns import TARGET
from mlops_framework.monitoring.performance import (
    JOIN_KEY,
    ChampionInfo,
    compute_performance,
    online_error,
    performance_report_key,
    reusable,
    store_performance_report,
    stored_report,
)
from mlops_framework.monitoring.predictions import read_prediction_log

MONTH = "2024-01"
CHAMPION = ChampionInfo(version="1", reference_mae=2.0, reference_validation_month="2023-12")


def _fake_evaluate(mae: float, rows: int = 100) -> Callable[[str, Month], dict[str, Any]]:
    calls: list[tuple[str, Month]] = []

    def evaluate(version: str, month: Month) -> dict[str, Any]:
        calls.append((version, month))
        return {"mae": mae, "rows": rows}

    evaluate.calls = calls  # type: ignore[attr-defined]
    return evaluate


def _labels(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """A feature-table-shaped label frame from request-like rows plus ``target``."""
    from mlops_framework.features import build_serving_frame

    requests = [{k: v for k, v in r.items() if k != "target"} for r in rows]
    frame = build_serving_frame(requests)
    frame["pickup_datetime"] = pd.to_datetime([r["pickup_datetime"] for r in rows]).astype(
        "datetime64[us]"
    )
    frame[TARGET] = [float(r["target"]) for r in rows]
    return frame


def _trip(minute: int, **changes: Any) -> dict[str, Any]:
    trip = {
        "pickup_datetime": f"2024-01-02T08:{minute:02d}:00",
        "PULocationID": 74,
        "DOLocationID": 75,
        "trip_distance": 1.5,
        "VendorID": 2,
        "passenger_count": 1,
        "RatecodeID": 1,
        "trip_type": 1,
    }
    return trip | changes


def _log_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in records:
        rows.append(
            {
                **r["inputs"],
                "ts": r["ts"],
                "request_id": r["request_id"],
                "trip_index": r["trip_index"],
                "model_version": r["model_version"],
                "prediction": r["prediction"],
            }
        )
    return pd.DataFrame(rows)


def _rec(trip: dict, prediction: float, *, version: str = "1", ts: int = 0, idx: int = 0) -> dict:
    return {
        "inputs": trip,
        "prediction": prediction,
        "model_version": version,
        "ts": f"2024-01-02T09:00:{ts:02d}+00:00",
        "request_id": f"req{ts}",
        "trip_index": idx,
    }


# --------------------------------------------------------------------------- join
def test_exact_matches_and_mae() -> None:
    trips = [_trip(m) for m in (1, 2, 3)]
    labels = _labels([t | {"target": 10.0 + i} for i, t in enumerate(trips)])
    log = _log_frame([_rec(t, 11.0, ts=i) for i, t in enumerate(trips)])
    online = online_error(log, labels)
    # errors |11-10|, |11-11|, |11-12|
    assert online["mae"] == pytest.approx(2 / 3)
    assert online["matched"] == 3
    assert online["per_version"] == {"1": {"mae": pytest.approx(2 / 3), "matched": 3}}
    assert (online["unmatched_log"], online["unmatched_labels"]) == (0, 0)


def test_duplicate_keys_pair_in_order() -> None:
    trip = _trip(5)
    labels = _labels([trip | {"target": 10.0}, trip | {"target": 20.0}])
    # given out of order: the record with the earlier ts pairs with the first label row
    log = _log_frame([_rec(trip, 19.0, ts=2), _rec(trip, 11.0, ts=1)])
    online = online_error(log, labels)
    assert online["matched"] == 2
    assert online["mae"] == pytest.approx(1.0)
    # same ts and request: trip_index orders the pair (numerically: 2 < 10)
    log = _log_frame([_rec(trip, 19.0, ts=1, idx=10), _rec(trip, 11.0, ts=1, idx=2)])
    assert online_error(log, labels)["mae"] == pytest.approx(1.0)


def test_duplicates_across_two_model_versions_are_left_out() -> None:
    shared, single, other = _trip(7), _trip(8), _trip(9)
    labels = _labels(
        [
            shared | {"target": 10.0},
            shared | {"target": 12.0},
            single | {"target": 5.0},
            other | {"target": 6.0},
        ]
    )
    log = _log_frame(
        [
            _rec(shared, 10.0, version="1", ts=1),
            _rec(shared, 12.0, version="2", ts=2),
            # one label, two logs of two versions: one pair, kept; one log unmatched
            _rec(single, 7.0, version="1", ts=3),
            _rec(single, 9.0, version="2", ts=4),
            _rec(other, 6.5, version="2", ts=5),
        ]
    )
    online = online_error(log, labels)
    assert online["excluded_keys"] == 1
    assert online["excluded_records"] == 2
    assert online["matched"] == 2
    assert online["unmatched_log"] == 1
    assert online["unmatched_labels"] == 0
    assert online["per_version"] == {
        "1": {"mae": pytest.approx(2.0), "matched": 1},
        "2": {"mae": pytest.approx(0.5), "matched": 1},
    }
    assert online["matched"] + online["unmatched_log"] + online["excluded_records"] == len(log)


def test_unmatched_records_on_both_sides() -> None:
    labels = _labels([_trip(1) | {"target": 10.0}, _trip(2) | {"target": 10.0}])
    log = _log_frame(
        [_rec(_trip(1), 9.0, ts=1), _rec(_trip(3), 9.0, ts=2), _rec(_trip(1, VendorID=1), 9.0)]
    )
    online = online_error(log, labels)
    assert online["matched"] == 1
    assert online["unmatched_log"] == 2
    assert online["unmatched_labels"] == 1


def test_missing_values_in_the_key_compare_equal() -> None:
    gaps = _trip(4, passenger_count=None, RatecodeID=None, trip_type=None)
    labels = _labels([gaps | {"target": 8.0}])
    assert math.isnan(labels["passenger_count"].iloc[0])
    assert labels["RatecodeID"].iloc[0] == "unknown"
    log = _log_frame([_rec(gaps, 7.0)])
    online = online_error(log, labels)
    assert online["matched"] == 1
    assert online["mae"] == pytest.approx(1.0)
    # a recoded passenger count (0 -> missing) matches a missing one
    log = _log_frame([_rec(gaps | {"passenger_count": 0}, 7.0)])
    assert online_error(log, labels)["matched"] == 1
    assert set(JOIN_KEY) <= set(labels.columns)


def test_offset_timestamps_are_compared_in_new_york_time() -> None:
    labels = _labels([_trip(6) | {"target": 9.0}])
    sent_utc = _trip(6) | {"pickup_datetime": "2024-01-02T13:06:00+00:00"}  # 08:06 in New York
    assert online_error(_log_frame([_rec(sent_utc, 9.0)]), labels)["matched"] == 1


# --------------------------------------------------------------------------- report
@pytest.fixture
def labelled_store(
    memory_store: DataStore,
    feature_table: pd.DataFrame,
    write_features: Callable[..., None],
) -> DataStore:
    write_features(memory_store, MONTH, feature_table)
    return memory_store


@pytest.mark.parametrize(("above", "expected"), [(False, False), (True, True)])
def test_condition_at_the_boundary(
    labelled_store: DataStore, monitoring_config: MonitoringConfig, above: bool, expected: bool
) -> None:
    limit = (1 + monitoring_config.performance.margin) * CHAMPION.reference_mae
    mae = math.nextafter(limit, math.inf) if above else limit
    report = compute_performance(
        MONTH,
        store=labelled_store,
        config=monitoring_config,
        champion=CHAMPION,
        evaluate=_fake_evaluate(mae),
    )
    assert report["performance_condition"] is expected
    assert report["ratio"] == pytest.approx(1.1)
    assert report["status"] == "no_predictions"  # the offline part is still computed
    assert report["champion_mae"] == mae
    assert report["reference_validation_month"] == "2023-12"


def test_online_error_on_the_month(
    labelled_store: DataStore,
    feature_table: pd.DataFrame,
    monitoring_config: MonitoringConfig,
    write_log: Callable[..., str],
    make_record: Callable[..., dict],
    to_requests: Callable,
) -> None:
    rows = feature_table.head(50)
    requests = to_requests(rows)
    by_day: dict[str, list[dict]] = {}
    for i, (inputs, target) in enumerate(zip(requests, rows["duration_min"], strict=True)):
        record = make_record(inputs, prediction=float(target) + 1.0, request_id=f"r{i}")
        by_day.setdefault(inputs["pickup_datetime"][:10], []).append(record)
    by_day[next(iter(by_day))].append(
        make_record(requests[0], request_id="warm", traffic_class="warmup")
    )
    for day, records in by_day.items():
        write_log(labelled_store, day, records)
    report = compute_performance(
        MONTH,
        store=labelled_store,
        config=monitoring_config,
        champion=CHAMPION,
        evaluate=_fake_evaluate(2.1),
    )
    assert report["status"] == "ok"
    assert report["performance_condition"] is False
    online = report["online"]
    assert online["matched"] == 50
    assert online["mae"] == pytest.approx(1.0)
    assert online["unmatched_labels"] == len(feature_table) - 50
    assert report["prediction_log"]["warmup_records_excluded"] == 1
    assert report["prediction_log"]["duplicates_dropped"] == 0
    batch = read_prediction_log(
        labelled_store,
        "green",
        pd.Timestamp("2024-01-01").date(),
        pd.Timestamp("2024-02-01").date(),
    )
    assert batch.live == 50


def test_statuses(memory_store: DataStore, monitoring_config: MonitoringConfig) -> None:
    evaluate = _fake_evaluate(1.0)
    none = compute_performance(
        MONTH, store=memory_store, config=monitoring_config, champion=None, evaluate=evaluate
    )
    assert none["status"] == "no_champion"
    assert none["champion_version"] is None
    no_labels = compute_performance(
        MONTH, store=memory_store, config=monitoring_config, champion=CHAMPION, evaluate=evaluate
    )
    assert no_labels["status"] == "no_labels"
    assert no_labels["champion_mae"] is None
    assert evaluate.calls == []  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="reference_mae"):
        compute_performance(
            MONTH,
            store=memory_store,
            config=monitoring_config,
            champion=ChampionInfo("2", None, None),
            evaluate=evaluate,
        )


def test_store_and_reuse(memory_store: DataStore) -> None:
    report = {"month": MONTH, "champion_version": "1", "status": "ok"}
    assert performance_report_key(MONTH) == "performance/2024-01/report.json"
    assert stored_report(memory_store, MONTH) is None
    store_performance_report(memory_store, report)
    stored = stored_report(memory_store, MONTH)
    assert stored == report
    assert reusable(stored, "1")
    assert not reusable(stored, "2")
    assert not reusable(stored, None)
    assert not reusable(stored | {"status": "no_labels"}, "1")
    assert not reusable(None, "1")
