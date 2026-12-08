"""monitoring.yaml validation, the Pushgateway override and the two new storage stages."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from mlops_framework.common.config import (
    STAGES,
    MonitoringConfig,
    S3Buckets,
    Settings,
    load_monitoring_config,
)
from mlops_framework.common.storage import DataStore


def _raw(config_dir: Path) -> dict[str, Any]:
    return yaml.safe_load((config_dir / "monitoring.yaml").read_text(encoding="utf-8"))


def test_repository_config(monitoring_config: MonitoringConfig) -> None:
    drift = monitoring_config.drift
    assert (drift.window_days, drift.threshold, drift.persistence_days) == (7, 0.1, 2)
    assert drift.min_window_rows == 1000
    assert [f.name for f in drift.features if f.kind == "categorical"] == [
        "PULocationID",
        "DOLocationID",
        "RatecodeID",
        "trip_type",
        "VendorID",
    ]
    assert [f.name for f in drift.features if f.kind == "numerical"] == [
        "trip_distance",
        "pickup_hour",
        "passenger_count",
    ]
    assert monitoring_config.performance.margin == 0.10
    assert monitoring_config.prediction_log.prefix == "green"
    assert monitoring_config.tracking.experiment_name == "nyc-green-duration-monitoring"
    assert monitoring_config.pushgateway.url is None


@pytest.mark.parametrize(
    ("feature", "message"),
    [
        ({"name": "zone_pair_x", "kind": "categorical"}, "not a model input"),
        ({"name": "centroid_distance", "kind": "numerical"}, "not a model input"),
        ({"name": "trip_distance", "kind": "categorical"}, "numerical in features/columns.py"),
        ({"name": "VendorID", "kind": "numerical"}, "categorical in features/columns.py"),
        ({"name": "VendorID", "kind": "categorical"}, "listed twice"),
    ],
)
def test_features_must_be_variant_a_inputs_of_the_right_kind(
    config_dir: Path, feature: dict[str, str], message: str
) -> None:
    raw = _raw(config_dir)
    if message != "listed twice":  # replace the entry of that name
        raw["drift"]["features"] = [
            f for f in raw["drift"]["features"] if f["name"] != feature["name"]
        ]
    raw["drift"]["features"].append(feature)
    with pytest.raises(ValidationError, match=message):
        MonitoringConfig.model_validate(raw)


def test_unknown_key_is_refused(config_dir: Path) -> None:
    raw = _raw(config_dir)
    raw["drift"]["window"] = 3
    with pytest.raises(ValidationError, match="Extra inputs"):
        MonitoringConfig.model_validate(raw)


def test_pushgateway_url_from_environment(
    config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLOPS_PUSHGATEWAY_URL", "http://pushgateway:9091")
    assert load_monitoring_config(config_dir).pushgateway.url == "http://pushgateway:9091"
    assert load_monitoring_config(config_dir, apply_env=False).pushgateway.url is None
    assert Settings(config_dir).monitoring.pushgateway.url == "http://pushgateway:9091"


def test_stage_list_includes_predictions_and_monitoring(tmp_path: Path) -> None:
    assert STAGES == (
        "raw",
        "validated",
        "quarantine",
        "features",
        "reference",
        "predictions",
        "monitoring",
    )
    buckets = S3Buckets()
    assert buckets.for_stage("predictions") == "predictions"
    assert buckets.for_stage("monitoring") == "monitoring"
    store = DataStore.local(tmp_path)
    store.write_json({"a": 1}, "monitoring", "drift/dt=2024-01-08/report.json")
    assert (tmp_path / "monitoring" / "drift" / "dt=2024-01-08" / "report.json").is_file()


def test_base_yaml_names_a_bucket_for_every_stage(base_config: Any) -> None:
    buckets = base_config.storage.s3.buckets
    assert {s: buckets.for_stage(s) for s in STAGES} == {s: s for s in STAGES}
