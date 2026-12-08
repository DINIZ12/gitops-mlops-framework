"""Reference data: content, meta and idempotence on synthetic months."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime

import pandas as pd
import pytest

from mlops_framework.common.config import MonitoringConfig
from mlops_framework.common.months import Month
from mlops_framework.common.storage import DataStore
from mlops_framework.features import build_training_table
from mlops_framework.monitoring.reference import (
    publish_reference,
    read_reference,
    reference_key,
    reference_meta_key,
    window_months,
)
from synth import make_raw_batch

MODEL = "nyc-green-duration"


@pytest.fixture
def two_months(
    memory_store: DataStore, write_features: Callable[..., None]
) -> tuple[DataStore, list[pd.DataFrame]]:
    frames = []
    for i, month in enumerate(("2024-01", "2024-02")):
        frame = build_training_table(make_raw_batch(month, n=800, seed=30 + i), month).frame
        write_features(memory_store, month, frame)
        frames.append(frame)
    return memory_store, frames


def test_window_months() -> None:
    assert window_months("2023-09..2023-11") == [Month(2023, 9), Month(2023, 10), Month(2023, 11)]
    for bad in ("2023-09", "2023-11..2023-09", "..2023-01"):
        with pytest.raises(ValueError, match="train_window"):
            window_months(bad)


def test_publish_reference_content_and_meta(
    two_months: tuple[DataStore, list[pd.DataFrame]], monitoring_config: MonitoringConfig
) -> None:
    store, frames = two_months
    features = monitoring_config.drift.features
    names = [f.name for f in features]
    now = datetime(2026, 12, 8, 12, 0, tzinfo=UTC)
    result = publish_reference(
        store,
        model=MODEL,
        version=3,
        run_id="abc",
        train_window="2024-01..2024-02",
        features=features,
        now=now,
    )
    assert result["key"] == "nyc-green-duration/v3/reference.parquet" == reference_key(MODEL, 3)
    assert result["months"] == ["2024-01", "2024-02"]
    assert result["rows"] == sum(len(f) for f in frames)
    assert result["written"] is True
    assert [c["name"] for c in result["columns"]] == names
    loaded = read_reference(store, MODEL, 3)
    assert loaded is not None
    data, meta = loaded
    expected = pd.concat([f[names] for f in frames], ignore_index=True)
    pd.testing.assert_frame_equal(data, expected)
    assert meta["run_id"] == "abc"
    assert meta["version"] == "3"
    assert meta["feature_set_version"] == "1.0.1"
    assert meta["created"] == "2026-12-08T12:00:00+00:00"
    assert meta["content_sha256"] == store.sha256("reference", result["key"])
    assert {c["name"]: c["kind"] for c in meta["columns"]}["trip_distance"] == "numerical"
    assert set(meta["source_tables"]) == {"2024-01", "2024-02"}


def test_publish_reference_is_idempotent(
    two_months: tuple[DataStore, list[pd.DataFrame]], monitoring_config: MonitoringConfig
) -> None:
    store, _ = two_months
    kwargs = {
        "model": MODEL,
        "version": "1",
        "run_id": "r",
        "train_window": "2024-01..2024-02",
        "features": monitoring_config.drift.features,
    }
    first = publish_reference(store, **kwargs, now=datetime(2026, 1, 1, tzinfo=UTC))
    meta_before = store.read_bytes("reference", reference_meta_key(MODEL, "1"))
    second = publish_reference(store, **kwargs, now=datetime(2026, 2, 1, tzinfo=UTC))
    assert second["content_sha256"] == first["content_sha256"]
    assert second["written"] is False
    assert store.read_bytes("reference", reference_meta_key(MODEL, "1")) == meta_before
    # a lost meta file is written again, with the same content hash
    store.delete("reference", reference_meta_key(MODEL, "1"))
    third = publish_reference(store, **kwargs)
    assert third["written"] is True
    assert third["content_sha256"] == first["content_sha256"]


def test_missing_feature_table_is_an_error(
    two_months: tuple[DataStore, list[pd.DataFrame]], monitoring_config: MonitoringConfig
) -> None:
    store, _ = two_months
    with pytest.raises(FileNotFoundError, match="2024-03"):
        publish_reference(
            store,
            model=MODEL,
            version=1,
            run_id=None,
            train_window="2024-02..2024-03",
            features=monitoring_config.drift.features,
        )
    assert read_reference(store, MODEL, 1) is None
