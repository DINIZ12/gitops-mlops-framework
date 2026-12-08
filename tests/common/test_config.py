from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from mlops_framework.common import schema
from mlops_framework.common.config import (
    CHECK_NAMES,
    BehaviourSettings,
    CostSettings,
    EnvOverrides,
    RecordRules,
    Settings,
    Tolerance,
    apply_env_overrides,
    load_base_config,
    load_data_contract,
    load_training_config,
)
from mlops_framework.common.config import (
    config_dir as resolve_config_dir,
)
from mlops_framework.common.months import Month
from mlops_framework.common.rules import DUPLICATE_KEY


def test_default_config_dir_is_repo_configs(config_dir: Path) -> None:
    assert resolve_config_dir().resolve() == config_dir.resolve()


def test_config_dir_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MLOPS_CONFIG_DIR", str(tmp_path))
    assert resolve_config_dir() == tmp_path


def test_base_config_values(base_config) -> None:
    assert base_config.storage.kind == "local"
    assert base_config.storage.root == "data"
    assert base_config.storage.s3.buckets.for_stage("quarantine") == "quarantine"
    assert base_config.mlflow.registered_model_name == "nyc-green-duration"
    assert base_config.source.reference_months.months()[0] == Month(2023, 1)
    assert len(base_config.source.reference_months.months()) == 12
    assert len(base_config.source.stream_months.months()) == 32
    assert base_config.zones.unknown_id == 264
    assert base_config.zones.outside_nyc_id == 265


def test_source_urls(base_config) -> None:
    src = base_config.source
    assert (
        src.trip_data_url("2023-01")
        == "https://d37ci6vzurychx.cloudfront.net/trip-data/green_tripdata_2023-01.parquet"
    )
    assert src.trip_data_url(Month(2026, 9), base_url="file:///m/") == (
        "file:///m/trip-data/green_tripdata_2026-09.parquet"
    )
    assert src.misc_url(src.zone_lookup_path).endswith("/misc/taxi_zone_lookup.csv")


def test_env_overrides(monkeypatch: pytest.MonkeyPatch, config_dir: Path) -> None:
    monkeypatch.setenv("MLOPS_STORAGE_KIND", "s3")
    monkeypatch.setenv("MLOPS_STORAGE_ROOT", "/srv/data")
    monkeypatch.setenv("MLOPS_S3_ENDPOINT_URL", "http://seaweedfs:8333")
    monkeypatch.setenv("MLOPS_S3_ACCESS_KEY_ID", "dev-key")
    monkeypatch.setenv("MLOPS_S3_SECRET_ACCESS_KEY", "dev-secret")
    monkeypatch.setenv("MLOPS_MLFLOW_TRACKING_URI", "http://mlflow:5000")
    cfg = load_base_config(config_dir)
    assert cfg.storage.kind == "s3"
    assert cfg.storage.root == "/srv/data"
    assert cfg.storage.s3.endpoint_url == "http://seaweedfs:8333"
    assert cfg.storage.s3.region == "us-east-1"  # untouched
    assert cfg.storage.s3.access_key_id is not None
    assert cfg.storage.s3.access_key_id.get_secret_value() == "dev-key"
    assert cfg.storage.s3.secret_access_key.get_secret_value() == "dev-secret"
    assert "dev-secret" not in cfg.model_dump_json()
    assert cfg.mlflow.tracking_uri == "http://mlflow:5000"
    # Without apply_env the YAML values stay.
    assert load_base_config(config_dir, apply_env=False).storage.kind == "local"


def test_apply_env_overrides_noop(base_config) -> None:
    assert apply_env_overrides(base_config, EnvOverrides()) == base_config


def test_contract_matches_schema_and_rules(contract) -> None:
    assert contract.contract_version == "1.1.0"
    assert tuple(contract.columns.required) == schema.REQUIRED_COLUMNS
    assert tuple(contract.columns.optional) == schema.OPTIONAL_COLUMNS
    assert tuple(contract.columns.duplicate_key) == DUPLICATE_KEY
    assert set(contract.columns.new_optional) == {"cbd_congestion_fee", "request_source"}
    # Code defaults of the record rules equal the contract values.
    assert contract.record_rules == RecordRules()
    assert set(contract.checks) == set(CHECK_NAMES)
    assert contract.min_rows == 20000


@pytest.mark.parametrize(
    ("check", "warn", "fail"),
    [
        ("joint_missing", 0.10, 0.25),
        ("trip_type_missing", 0.10, 0.25),
        ("outside_month", None, 0.01),
        ("non_positive_duration", None, 0.01),
        ("duration_under_1min", 0.05, 0.10),
        ("duration_over_60min", 0.03, 0.10),
        ("zero_distance", 0.10, 0.20),
        ("distance_over_100", None, 0.01),
        ("negative_distance_or_null_timestamp", None, 0.001),
        ("negative_fare", 0.02, None),
        ("passenger_count_zero", 0.05, None),
        ("passenger_count_7_9", 0.01, None),
        ("unknown_zone", 0.05, None),
        ("duplicates", None, 0.01),
    ],
)
def test_contract_limits_match_brief(contract, check: str, warn, fail) -> None:
    assert contract.checks[check] == Tolerance(warn=warn, fail=fail)


def test_tolerance_status_is_strictly_greater() -> None:
    tol = Tolerance(warn=0.10, fail=0.25)
    assert tol.status(0.0) == "pass"
    assert tol.status(0.10) == "pass"
    assert tol.status(0.1001) == "warn"
    assert tol.status(0.25) == "warn"
    assert tol.status(0.30) == "fail"
    assert Tolerance(fail=0.01).status(0.5) == "fail"
    assert Tolerance(warn=0.02).status(0.5) == "warn"
    with pytest.raises(ValidationError):
        Tolerance(warn=0.3, fail=0.2)


def test_training_config_values(training_config) -> None:
    t = training_config
    assert t.window.length_months == 3
    assert t.window.initial_validation_month == Month(2023, 12)
    assert t.search.n_configs == 10
    assert t.search.early_stopping_rounds == 100
    assert t.search.max_trees == 3000
    assert t.features.rare_pair_min_count == 30
    assert t.gate.champion_margin == 0.01
    assert t.gate.slice_tolerance == 0.05
    assert t.evaluation.min_slice_size == 250
    assert t.gate.behaviour.min_within_range_share == 0.999
    assert t.gate.behaviour.max_non_positive_share == 0.0001
    assert t.lightgbm.fixed_params["objective"] == "l1"
    assert t.lightgbm.fixed_params["max_bin"] == 255
    assert t.lightgbm.fixed_params["deterministic"] is True
    assert set(t.search.space) == {
        "num_leaves",
        "min_data_in_leaf",
        "learning_rate",
        "feature_fraction",
        "bagging_fraction",
        "bagging_freq",
        "lambda_l2",
        "cat_smooth",
    }
    assert t.model_dump(mode="json")["window"]["initial_validation_month"] == "2023-12"
    assert t.cost.country_iso_code == "TUR"


@pytest.mark.parametrize("code", ["tr", "TR", "TURK", "Tur", "T1R"])
def test_cost_country_must_be_three_upper_case_letters(code: str) -> None:
    with pytest.raises(ValidationError):
        CostSettings(country_iso_code=code)


def test_cost_section_is_optional(config_dir: Path, tmp_path: Path) -> None:
    d = _copy_configs(config_dir, tmp_path / "cfg")
    data = yaml.safe_load((d / "training.yaml").read_text(encoding="utf-8"))
    del data["cost"]
    (d / "training.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    assert load_training_config(d).cost.country_iso_code == "TUR"


def test_serving_config_values(serving_config) -> None:
    assert serving_config.request.max_batch_size == 100
    assert serving_config.clip.min_minutes == 1.0
    assert serving_config.clip.max_minutes == 60.0
    assert serving_config.prediction_log.sink == "stdout"
    assert serving_config.prediction_log.s3.bucket == "predictions"
    assert serving_config.prediction_log.s3.prefix == "green"
    assert serving_config.prediction_log.s3.flush_seconds == 5.0
    assert serving_config.prediction_log.s3.flush_records == 2000


def test_settings_bundle(config_dir: Path) -> None:
    s = Settings(config_dir)
    assert s.contract.contract_version == "1.1.0"
    assert s.training.seed == 42
    assert s.serving.model.name == s.base.mlflow.registered_model_name


def _copy_configs(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    return dst


def test_contract_rejects_unknown_check(config_dir: Path, tmp_path: Path) -> None:
    d = _copy_configs(config_dir, tmp_path / "cfg")
    data = yaml.safe_load((d / "data_contract.yaml").read_text(encoding="utf-8"))
    data["checks"]["made_up"] = {"warn": 0.1}
    (d / "data_contract.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValidationError, match="made_up"):
        load_data_contract(d)


def test_contract_rejects_typo_field(config_dir: Path, tmp_path: Path) -> None:
    d = _copy_configs(config_dir, tmp_path / "cfg")
    data = yaml.safe_load((d / "data_contract.yaml").read_text(encoding="utf-8"))
    data["min_rowz"] = 1
    (d / "data_contract.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValidationError, match="min_rowz"):
        load_data_contract(d)


def test_non_mapping_yaml_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "base.yaml").write_text("- just\n- a list\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_base_config(tmp_path)


@pytest.mark.parametrize("bad", [None, -0.1, 1.0, 2.0], ids=["missing", "negative", "one", "above"])
def test_max_non_positive_share_is_required_and_in_range(bad) -> None:
    base = {
        "min_prediction": 1.0,
        "max_prediction": 60.0,
        "min_within_range_share": 0.999,
        "distance_deciles": 10,
    }
    if bad is not None:
        base["max_non_positive_share"] = bad
    with pytest.raises(ValidationError):
        BehaviourSettings(**base)
    assert BehaviourSettings(**{**base, "max_non_positive_share": 0.0}).max_non_positive_share == 0
