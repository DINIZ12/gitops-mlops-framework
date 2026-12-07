"""Unit tests: batch plan, B0, search sampler, metrics/slices and the cost tracker."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mlops_framework.common.config import BaseConfig, DataContract, SearchDim, TrainingConfig
from mlops_framework.common.months import Month
from mlops_framework.common.storage import DataStore, month_key, raw_key
from mlops_framework.features.pipeline import meta_key
from mlops_framework.ingestion.ingest import ingest_month, read_meta, write_meta
from mlops_framework.ingestion.source import TripSource
from mlops_framework.training import cost as cost_module
from mlops_framework.training.baseline import GLOBAL_KEY, ZonePairMedian
from mlops_framework.training.cost import CostTracker
from mlops_framework.training.data import (
    DataLineageError,
    load_features,
    plan_batch,
    raw_sha256,
    verify_data_chain,
)
from mlops_framework.training.evaluation import Metrics, evaluate
from mlops_framework.training.search import SEED_PARAMS, lightgbm_params, sample_configs
from mlops_framework.validation.pipeline import validate_month
from synth import make_raw_batch, run_data_path, small_batch_contract, write_raw_parquet


# --------------------------------------------------------------------------- plan / data
def test_plan_of_the_initial_champion(training_config: TrainingConfig) -> None:
    plan = plan_batch("2023-12", training_config)
    assert [str(m) for m in plan.window] == ["2023-09", "2023-10", "2023-11"]
    assert [str(m) for m in plan.fit_months] == ["2023-09", "2023-10"]
    assert [str(m) for m in plan.stop_months] == ["2023-11"]
    assert str(plan.validation_month) == "2023-12"
    assert str(plan.test_month) == "2024-01"
    assert plan.train_window == "2023-09..2023-11"
    assert [str(m) for m in plan.months_used] == ["2023-09", "2023-10", "2023-11", "2023-12"]


def test_load_features_missing_month(memory_store: DataStore) -> None:
    with pytest.raises(FileNotFoundError, match="2030-01"):
        load_features(memory_store, "2030-01")


def test_verified_hashes_come_from_the_raw_files(synthetic_store: DataStore) -> None:
    months = [Month.parse("2024-01"), Month.parse("2024-02")]
    hashes = verify_data_chain(synthetic_store, months)
    for m in months:
        sha = synthetic_store.sha256("raw", raw_key(m))
        meta = read_meta(synthetic_store, m)
        assert meta is not None
        assert hashes[str(m)] == {
            "sha256": sha,
            "dvc_md5": meta.current.dvc_md5,
            "version": meta.current.version,
            "rows": meta.current.row_count,
        }
        assert raw_sha256(synthetic_store, m) == sha


# --------------------------------------------------------------------------- data chain
CHAIN_MONTH = "2024-03"


@pytest.fixture
def chain_store(tmp_store: DataStore, tmp_path: Path, contract: DataContract) -> DataStore:
    """One month ingested, validated and featurised (an intact chain)."""
    batch = make_raw_batch(CHAIN_MONTH, n=600, seed=4)
    run_data_path(tmp_store, CHAIN_MONTH, batch, tmp_path, contract=small_batch_contract(contract))
    return tmp_store


def _broken_at(store: DataStore, link: str) -> None:
    with pytest.raises(DataLineageError, match=CHAIN_MONTH) as info:
        verify_data_chain(store, [Month.parse(CHAIN_MONTH)])
    assert info.value.month == CHAIN_MONTH
    assert info.value.link == link


def test_chain_without_raw_file(memory_store: DataStore) -> None:
    assert raw_sha256(memory_store, CHAIN_MONTH) is None
    _broken_at(memory_store, "raw")


def test_chain_without_validation_report(chain_store: DataStore) -> None:
    chain_store.delete("validated", month_key(CHAIN_MONTH, "validation_report.json"))
    _broken_at(chain_store, "validation_report")


def test_chain_with_features_meta_without_source_hash(chain_store: DataStore) -> None:
    key = meta_key(CHAIN_MONTH)
    meta = chain_store.read_json("features", key)
    del meta["source_sha256"]  # a feature table built before the hash was recorded
    chain_store.write_json(meta, "features", key)
    _broken_at(chain_store, "features_meta")
    chain_store.delete("features", key)
    _broken_at(chain_store, "features_meta")


def test_chain_with_a_stale_ingest_meta(chain_store: DataStore) -> None:
    meta = read_meta(chain_store, CHAIN_MONTH)
    assert meta is not None
    stale = meta.current.model_copy(update={"sha256": "0" * 64})
    write_meta(chain_store, meta.model_copy(update={"current": stale}))
    _broken_at(chain_store, "ingest_meta")


def test_chain_after_a_republished_raw_file(
    chain_store: DataStore, tmp_path: Path, contract: DataContract, base_config: BaseConfig
) -> None:
    """New raw bytes ingested, downstream steps not re-run: the chain is broken."""
    mirror = tmp_path / "mirror"
    write_raw_parquet(
        make_raw_batch(CHAIN_MONTH, n=700, seed=5),
        mirror / "trip-data" / f"green_tripdata_{CHAIN_MONTH}.parquet",
        "2023",
    )
    result = ingest_month(CHAIN_MONTH, TripSource(base_config.source, str(mirror)), chain_store)
    assert result.status == "updated"
    _broken_at(chain_store, "validation_report")


def test_chain_of_a_quarantined_month(chain_store: DataStore, contract: DataContract) -> None:
    bad = small_batch_contract(contract, min_rows=10_000)  # the month now fails row_count
    assert validate_month(CHAIN_MONTH, chain_store, bad).status == "fail"
    _broken_at(chain_store, "validation_report")


def test_chain_without_ingest_meta(
    tmp_store: DataStore, tmp_path: Path, contract: DataContract
) -> None:
    batch = make_raw_batch(CHAIN_MONTH, n=600, seed=4)
    small = small_batch_contract(contract)
    run_data_path(tmp_store, CHAIN_MONTH, batch, tmp_path, contract=small, ingest=False)
    hashes = verify_data_chain(tmp_store, [Month.parse(CHAIN_MONTH)])
    sha = tmp_store.sha256("raw", raw_key(CHAIN_MONTH))
    assert hashes[CHAIN_MONTH] == {"sha256": sha, "dvc_md5": None, "version": None, "rows": None}


# --------------------------------------------------------------------------- B0
def _pairs_frame(pairs: list[str], y: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {"zone_pair": pd.Series(pairs, dtype="str"), "duration_min": pd.Series(y, dtype="float64")}
    )


def test_b0_pair_median_and_global_fallback() -> None:
    window = _pairs_frame(["1_2", "1_2", "1_2", "3_4", "3_4"], [5, 7, 30, 10, 20])
    b0 = ZonePairMedian.fit(window)
    assert b0.medians.to_dict() == {"1_2": 7.0, "3_4": 15.0}
    assert b0.global_median == 10.0
    test = _pairs_frame(["1_2", "3_4", "9_9"], [0, 0, 0])
    np.testing.assert_array_equal(b0.predict(test), [7.0, 15.0, 10.0])
    assert b0.coverage(test) == pytest.approx(2 / 3)


def test_b0_table_round_trip() -> None:
    b0 = ZonePairMedian.fit(_pairs_frame(["1_2", "3_4", "3_4"], [5, 10, 20]))
    table = b0.to_frame()
    assert table["zone_pair"].tolist() == ["1_2", "3_4", GLOBAL_KEY]
    assert table["n_trips"].tolist() == [1, 2, 3]
    restored = ZonePairMedian.from_frame(table)
    test = _pairs_frame(["1_2", "3_4", "x"], [0, 0, 0])
    np.testing.assert_array_equal(restored.predict(test), b0.predict(test))
    with pytest.raises(ValueError, match="global"):
        ZonePairMedian.from_frame(table.iloc[:2])


def test_b0_rejects_empty_window() -> None:
    with pytest.raises(ValueError, match="empty"):
        ZonePairMedian.fit(_pairs_frame([], []))


# --------------------------------------------------------------------------- search
def test_sampler_is_deterministic_and_in_bounds(training_config: TrainingConfig) -> None:
    space = training_config.search.space
    a = sample_configs(space, 10, seed=42)
    assert a == sample_configs(space, 10, seed=42)
    assert a != sample_configs(space, 10, seed=7)
    # independent of the order of the YAML keys
    reordered = dict(reversed(list(space.items())))
    assert sample_configs(reordered, 10, seed=42) == a
    for theta in a:
        assert set(theta) == set(space)
        for name, dim in space.items():
            if dim.kind == "choice":
                assert theta[name] in (dim.values or [])
            else:
                assert dim.low <= theta[name] <= dim.high  # type: ignore[operator]
        assert isinstance(theta["num_leaves"], int)
        assert isinstance(theta["learning_rate"], float)


def test_sampler_log_scale_spreads_over_decades() -> None:
    space = {"x": SearchDim(kind="float", low=0.001, high=10.0, log=True)}
    values = np.array([t["x"] for t in sample_configs(space, 400, seed=0)])
    # log-uniform: about a quarter of the draws below 0.01 (one decade of four)
    assert 0.15 < float((values < 0.01).mean()) < 0.35


def test_sampler_rejects_zero_budget(training_config: TrainingConfig) -> None:
    with pytest.raises(ValueError, match="n must be"):
        sample_configs(training_config.search.space, 0, seed=1)


def test_lightgbm_params_fix_every_seed_and_threads(training_config: TrainingConfig) -> None:
    params = lightgbm_params(training_config, {"num_leaves": 31}, seed=9)
    assert all(params[name] == 9 for name in SEED_PARAMS)
    assert params["num_threads"] == training_config.num_threads
    assert params["deterministic"] is True
    assert params["objective"] == "l1"
    assert params["max_bin"] == 255
    assert params["num_leaves"] == 31


# --------------------------------------------------------------------------- evaluation
def test_metrics_and_slice_eligibility_boundary() -> None:
    n_big, n_small = 250, 249
    y = np.concatenate([np.full(n_big, 10.0), np.full(n_small, 20.0)])
    p = np.concatenate([np.full(n_big, 12.0), np.full(n_small, 21.0)])
    slices = pd.DataFrame({"pickup_borough": ["A"] * n_big + ["B"] * n_small})
    m = evaluate(y, p, slices, ["pickup_borough"], min_slice_size=250)
    assert m.n == 499
    assert m.mae == pytest.approx((2 * 250 + 1 * 249) / 499)
    assert m.rmse == pytest.approx(np.sqrt((4 * 250 + 1 * 249) / 499))
    by_key = m.slice_map()
    assert by_key["pickup_borough=A"].eligible is True  # exactly 250 -> eligible
    assert by_key["pickup_borough=B"].eligible is False  # 249 -> not eligible
    assert by_key["pickup_borough=A"].mae == pytest.approx(2.0)
    restored = Metrics.from_dict(json.loads(json.dumps(m.to_dict())))
    assert restored == m
    flat = m.flat("val_")
    assert flat["val_mae__pickup_borough__A"] == pytest.approx(2.0)


def test_metric_names_are_sanitised() -> None:
    slices = pd.DataFrame({"pickup_borough": ["Staten Island", "N/A"]})
    m = evaluate(np.ones(2), np.ones(2), slices, ["pickup_borough"], 1)
    expected = {"x_mae__pickup_borough__Staten_Island", "x_mae__pickup_borough__N_A"}
    assert set(m.flat("x_")) >= expected


def test_evaluate_rejects_bad_input() -> None:
    frame = pd.DataFrame({"s": ["a"]})
    with pytest.raises(ValueError, match="same length"):
        evaluate(np.ones(2), np.ones(1), frame, ["s"], 1)
    with pytest.raises(ValueError, match="NaN"):
        evaluate(np.ones(1), np.array([np.nan]), frame, ["s"], 1)
    with pytest.raises(ValueError, match="empty"):
        evaluate(np.ones(0), np.ones(0), frame.head(0), ["s"], 1)


# --------------------------------------------------------------------------- cost
def test_cost_tracker_without_energy() -> None:
    with CostTracker(energy=False, sample_interval_s=0.01) as tracker:
        blob = np.ones(5_000_000)  # about 40 MB
        total = float(blob.sum())
    report = tracker.report
    assert total == 5_000_000
    assert report.wall_time_s is not None
    assert report.wall_time_s > 0
    assert report.cpu_time_s is not None
    assert report.cpu_time_s >= 0
    assert report.peak_rss_mb is not None
    assert report.peak_rss_mb > 30
    assert report.energy_kwh is None
    assert report.energy_error == "energy tracking disabled"
    metrics = report.metrics()
    assert "cost_energy_kwh" not in metrics
    assert {"cost_wall_time_s", "cost_cpu_time_s", "cost_peak_rss_mb"} <= set(metrics)
    json.dumps(report.to_dict())


def test_cost_tracker_degrades_when_codecarbon_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "codecarbon", None)
    with CostTracker(energy=True) as tracker:
        pass
    assert tracker.report.energy_kwh is None
    assert tracker.report.energy_error is not None
    assert "could not start" in tracker.report.energy_error
    assert tracker.report.wall_time_s is not None


def test_cost_tracker_country_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(cost_module.COUNTRY_ENV, "DEU")
    assert CostTracker(energy=False).country_iso_code == "DEU"
    monkeypatch.delenv(cost_module.COUNTRY_ENV)
    assert CostTracker(energy=False).country_iso_code == cost_module.DEFAULT_COUNTRY_ISO


def test_cost_tracker_country_from_config_and_environment_override(
    monkeypatch: pytest.MonkeyPatch, training_config: TrainingConfig
) -> None:
    monkeypatch.delenv(cost_module.COUNTRY_ENV, raising=False)
    configured = training_config.model_copy(
        update={"cost": training_config.cost.model_copy(update={"country_iso_code": "FRA"})}
    )
    country = configured.cost.country_iso_code
    assert CostTracker(energy=False, country_iso_code=country).country_iso_code == "FRA"
    monkeypatch.setenv(cost_module.COUNTRY_ENV, "DEU")
    assert CostTracker(energy=False, country_iso_code=country).country_iso_code == "DEU"
    assert CostTracker(energy=False, country_iso_code=country).report.country_iso_code == "DEU"
