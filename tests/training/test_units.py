"""Unit tests: batch plan, B0, search sampler, metrics/slices and the cost tracker."""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import pytest

from mlops_framework.common.config import SearchDim, TrainingConfig
from mlops_framework.common.months import Month
from mlops_framework.common.storage import DataStore
from mlops_framework.training import cost as cost_module
from mlops_framework.training.baseline import GLOBAL_KEY, ZonePairMedian
from mlops_framework.training.cost import CostTracker
from mlops_framework.training.data import load_features, plan_batch, raw_data_hashes
from mlops_framework.training.evaluation import Metrics, evaluate
from mlops_framework.training.search import SEED_PARAMS, lightgbm_params, sample_configs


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


def test_raw_hashes_read_ingest_meta(synthetic_store: DataStore, memory_store: DataStore) -> None:
    hashes = raw_data_hashes(synthetic_store, [Month.parse("2024-01")])
    assert hashes["2024-01"]["sha256"] == f"{100:064x}"
    assert hashes["2024-01"]["dvc_md5"] == f"{100:032x}"
    missing = raw_data_hashes(memory_store, [Month.parse("2024-01")])
    assert missing["2024-01"] == {"sha256": None, "dvc_md5": None, "version": None, "rows": None}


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
