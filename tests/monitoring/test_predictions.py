"""Reading the prediction log: days, versions, warm-up, corrupt lines, duplicates."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from typing import Any

import pandas as pd

from mlops_framework.common.storage import DataStore
from mlops_framework.features import build_serving_frame
from mlops_framework.features.columns import MODEL_INPUTS_A
from mlops_framework.monitoring.predictions import (
    list_log_objects,
    log_model_inputs,
    read_prediction_log,
)

TRIP = {
    "pickup_datetime": "2024-01-02T08:15:00",
    "PULocationID": 74,
    "DOLocationID": 75,
    "trip_distance": 1.3,
    "VendorID": 2,
    "passenger_count": 1,
    "RatecodeID": 1,
    "trip_type": 1,
}


def _trip(**changes: Any) -> dict[str, Any]:
    return {**TRIP, **changes}


def test_reads_a_range_of_days_and_versions(
    memory_store: DataStore, write_log: Callable[..., str], make_record: Callable[..., dict]
) -> None:
    write_log(memory_store, "2024-01-01", [make_record(_trip(), request_id="a")], version="1")
    write_log(
        memory_store,
        "2024-01-02",
        [make_record(_trip(), request_id="b", trip_index=i, version="2") for i in range(3)],
        version="2",
    )
    write_log(memory_store, "2024-01-03", [make_record(_trip(), request_id="c")])  # outside
    keys = list_log_objects(memory_store, "green", date(2024, 1, 1), date(2024, 1, 3))
    assert len(keys) == 2
    batch = read_prediction_log(memory_store, "green", date(2024, 1, 1), date(2024, 1, 3))
    assert batch.objects == 2
    assert batch.live == batch.records == 4
    assert sorted(batch.frame["model_version"].unique()) == ["1", "2"]
    assert batch.frame["pickup_date"].tolist() == ["2024-01-01"] + ["2024-01-02"] * 3
    assert batch.counts()["live_records"] == 4


def test_warmup_records_are_left_out_and_missing_class_counts_as_live(
    memory_store: DataStore, write_log: Callable[..., str], make_record: Callable[..., dict]
) -> None:
    records = [
        make_record(_trip(), request_id="w", traffic_class="warmup"),
        make_record(_trip(), request_id="W", traffic_class="WarmUp"),
        make_record(_trip(), request_id="l", traffic_class="live"),
        make_record(_trip(), request_id="n", traffic_class=None),
    ]
    write_log(memory_store, "2024-01-05", records)
    batch = read_prediction_log(memory_store, "green", date(2024, 1, 5), date(2024, 1, 6))
    assert batch.records == 4
    assert batch.warmup_excluded == 2
    assert batch.frame["request_id"].tolist() == ["l", "n"]


def test_corrupt_lines_and_objects_are_counted(
    memory_store: DataStore, write_log: Callable[..., str], make_record: Callable[..., dict]
) -> None:
    good = make_record(_trip(), request_id="ok")
    no_inputs = {k: v for k, v in make_record(_trip(), request_id="x").items() if k != "inputs"}
    bool_prediction = make_record(_trip(), request_id="y") | {"prediction": True}
    write_log(
        memory_store,
        "2024-01-07",
        [good, "{not json", "[1, 2]", "", no_inputs, bool_prediction],
    )
    memory_store.write_bytes(
        "predictions",
        "green/dt=2024-01-07/model_version=1/w9-20240107T000000000000Z-000002.jsonl.gz",
        b"not gzip at all",
    )
    batch = read_prediction_log(memory_store, "green", date(2024, 1, 7), date(2024, 1, 8))
    assert batch.objects == 2
    assert batch.unreadable_objects == 1
    assert batch.unparsed == 4
    assert batch.live == 1


def test_duplicated_object_is_read_once(
    memory_store: DataStore, write_log: Callable[..., str], make_record: Callable[..., dict]
) -> None:
    """At-least-once upload: the same batch stored under two keys counts once."""
    records = [make_record(_trip(), request_id="r1", trip_index=i) for i in range(3)]
    write_log(memory_store, "2024-01-09", records, seq=1)
    write_log(memory_store, "2024-01-09", records, seq=2)  # the retried upload
    # another writer may reuse a request id: a different prediction
    other_writer = make_record(_trip(), request_id="r1", trip_index=0, writer_id="w2")
    write_log(memory_store, "2024-01-09", [other_writer], writer="w2", seq=1)
    old_format = make_record(_trip(), request_id="r9", writer_id=None)
    write_log(memory_store, "2024-01-09", [old_format, old_format], writer="w3", seq=1)
    batch = read_prediction_log(memory_store, "green", date(2024, 1, 9), date(2024, 1, 10))
    assert batch.objects == 4
    assert batch.duplicates_dropped == 4
    assert batch.live == 5
    assert batch.counts()["duplicates_dropped"] == 4


def test_model_inputs_use_the_serving_code_path(
    memory_store: DataStore, write_log: Callable[..., str], make_record: Callable[..., dict]
) -> None:
    trips = [_trip(), _trip(passenger_count=None, RatecodeID=None, trip_type=None)]
    write_log(
        memory_store, "2024-01-02", [make_record(t, trip_index=i) for i, t in enumerate(trips)]
    )
    batch = read_prediction_log(memory_store, "green", date(2024, 1, 2), date(2024, 1, 3))
    inputs = log_model_inputs(batch.frame)
    assert list(inputs.columns) == list(MODEL_INPUTS_A)
    pd.testing.assert_frame_equal(
        inputs.reset_index(drop=True), build_serving_frame(trips).reset_index(drop=True)
    )
    assert inputs["RatecodeID"].tolist() == ["1", "unknown"]


def test_empty_range(memory_store: DataStore) -> None:
    batch = read_prediction_log(memory_store, "green", date(2024, 1, 1), date(2024, 1, 8))
    assert (batch.objects, batch.records, batch.live) == (0, 0, 0)
    assert "prediction" in batch.frame.columns
