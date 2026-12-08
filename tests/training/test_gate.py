"""Behaviour tests and the gate of Eq. (8): truth table, forced better/worse, no champion."""

from __future__ import annotations

import itertools
import json

import numpy as np
import pytest

from mlops_framework.common.config import BehaviourSettings, TrainingConfig
from mlops_framework.training.evaluation import Metrics, SliceMetric
from mlops_framework.training.gate import BehaviourResult, behaviour_tests, evaluate_gate

DELTA, EPS = 0.01, 0.05


@pytest.fixture
def behaviour_settings(training_config: TrainingConfig) -> BehaviourSettings:
    return training_config.gate.behaviour


def metrics(mae: float, slices: dict[str, tuple[int, float]] | None = None) -> Metrics:
    """Metrics with ``mae`` and slices ``{"col=value": (n, mae)}`` (eligible: n >= 250)."""
    rows = []
    for key, (n, slice_mae) in (slices or {}).items():
        column, value = key.split("=")
        rows.append(SliceMetric(column, value, n, slice_mae, eligible=n >= 250))
    return Metrics(n=1000, mae=mae, rmse=mae * 1.5, mean_prediction=10, mean_target=10,
                   slices=rows, min_slice_size=250)  # fmt: skip


def good_behaviour(settings: BehaviourSettings) -> BehaviourResult:
    distance = np.linspace(0.5, 20, 1000)
    return behaviour_tests(2 + 2.5 * distance, distance, settings)


def bad_behaviour(settings: BehaviourSettings) -> BehaviourResult:
    distance = np.linspace(0.5, 20, 1000)
    return behaviour_tests(np.full(1000, -1.0), distance, settings)


# --------------------------------------------------------------------------- behaviour
def test_behaviour_passes_on_monotone_positive_predictions(
    behaviour_settings: BehaviourSettings,
) -> None:
    result = good_behaviour(behaviour_settings)
    assert result.passed
    assert len(result.decile_mean_predictions) == 10
    assert result.reasons == []
    json.dumps(result.to_dict())


def test_behaviour_non_positive_prediction_fails(behaviour_settings: BehaviourSettings) -> None:
    distance = np.linspace(1, 10, 2000)
    pred = 5 + distance
    pred[0] = 0.0
    result = behaviour_tests(pred, distance, behaviour_settings)
    assert not result.all_positive
    assert result.within_range_ok  # 1 of 2000 outside is within the 0.1 % tolerance
    assert not result.passed


@pytest.mark.parametrize(
    ("n_non_positive", "all_positive"), [(0, True), (1, True), (2, False)], ids=["0", "1", "2"]
)
def test_behaviour_non_positive_share_boundary(
    behaviour_settings: BehaviourSettings, n_non_positive: int, all_positive: bool
) -> None:
    """The limit is 1 of 10,000 (0.01 %): equal passes, above fails."""
    n = 10_000
    distance = np.linspace(1, 10, n)
    pred = 5 + distance
    pred[:n_non_positive] = 0.0
    result = behaviour_tests(pred, distance, behaviour_settings)
    assert result.n_non_positive == n_non_positive
    assert result.non_positive_share == n_non_positive / n
    assert result.max_non_positive_share == 0.0001
    assert result.all_positive is all_positive
    assert result.to_dict()["non_positive_share"] == n_non_positive / n
    if not all_positive:
        assert "0.0200%" in result.reasons[0]


def test_behaviour_range_share_boundary(behaviour_settings: BehaviourSettings) -> None:
    distance = np.linspace(1, 10, 1000)
    pred = np.sort(np.full(1000, 5.0) + distance)
    pred[-1] = 61.0  # 1 of 1000 outside -> exactly 99.9 % inside -> passes
    assert behaviour_tests(pred, distance, behaviour_settings).within_range_ok
    pred[-2] = 61.0  # 2 of 1000 outside -> 99.8 % -> fails
    result = behaviour_tests(pred, distance, behaviour_settings)
    assert not result.within_range_ok
    assert "99.8" in result.reasons[0]


def test_behaviour_slightly_below_one_minute_is_tolerated(
    behaviour_settings: BehaviourSettings,
) -> None:
    distance = np.linspace(0.1, 10, 1000)
    pred = 3 + 2 * distance
    pred[0] = 0.8  # raw prediction < 1 but > 0: allowed by the 0.1 % tolerance
    assert behaviour_tests(pred, distance, behaviour_settings).passed


def test_behaviour_decreasing_decile_fails(behaviour_settings: BehaviourSettings) -> None:
    distance = np.linspace(1, 10, 1000)
    pred = 20 - distance  # longer trips predicted shorter
    result = behaviour_tests(pred, distance, behaviour_settings)
    assert not result.monotone_ok
    assert "decreases" in result.reasons[0]


def test_behaviour_requires_enough_rows(behaviour_settings: BehaviourSettings) -> None:
    with pytest.raises(ValueError, match="at least 10"):
        behaviour_tests(np.ones(5), np.ones(5), behaviour_settings)


# --------------------------------------------------------------------------- gate
def gate(challenger: Metrics, b0: float, champion: Metrics | None, behaviour: BehaviourResult):
    return evaluate_gate(
        challenger=challenger,
        b0=metrics(b0),
        behaviour=behaviour,
        champion=champion,
        champion_margin=DELTA,
        slice_tolerance=EPS,
    )


def test_forced_better_challenger_is_promoted(behaviour_settings: BehaviourSettings) -> None:
    slices = {"pickup_borough=Manhattan": (5000, 4.0), "hour_band=night": (900, 5.0)}
    champion = metrics(5.0, slices)
    challenger = metrics(4.5, {k: (n, m * 0.9) for k, (n, m) in slices.items()})
    report = gate(challenger, 6.0, champion, good_behaviour(behaviour_settings))
    assert report.passed
    assert report.verdict == "pass"
    assert [c.id for c in report.conditions if c.applies] == ["i", "ii", "iii", "iv"]
    payload = json.loads(json.dumps(report.to_dict()))
    assert payload["conditions"][0]["values"]["limit"] == pytest.approx(4.95)
    assert payload["conditions"][0]["margin"] == pytest.approx(0.45)


def test_forced_worse_challenger_is_rejected(behaviour_settings: BehaviourSettings) -> None:
    slices = {"pickup_borough=Manhattan": (5000, 4.0)}
    champion = metrics(5.0, slices)
    challenger = metrics(6.0, {k: (n, m * 1.3) for k, (n, m) in slices.items()})
    report = gate(challenger, 5.5, champion, good_behaviour(behaviour_settings))
    assert not report.passed
    failed = {c.id for c in report.conditions if c.applies and not c.passed}
    assert failed == {"i", "ii", "iii"}
    assert any("(i) FAILED" in r for r in report.reasons)


def test_condition_i_margin_boundary(behaviour_settings: BehaviourSettings) -> None:
    champion = metrics(10.0)
    behaviour = good_behaviour(behaviour_settings)
    assert gate(metrics(9.9), 20.0, champion, behaviour).passed  # exactly (1 - 0.01) * 10
    assert not gate(metrics(9.91), 20.0, champion, behaviour).passed  # only 0.9 % better


def test_condition_ii_is_strict(behaviour_settings: BehaviourSettings) -> None:
    behaviour = good_behaviour(behaviour_settings)
    assert not gate(metrics(5.0), 5.0, None, behaviour).passed
    assert gate(metrics(4.999), 5.0, None, behaviour).passed


def test_slice_tolerance_and_ineligible_slices(behaviour_settings: BehaviourSettings) -> None:
    behaviour = good_behaviour(behaviour_settings)
    champion = metrics(10.0, {"hour_band=night": (250, 4.0), "pickup_borough=EWR": (3, 1.0)})
    within = metrics(9.0, {"hour_band=night": (250, 4.2), "pickup_borough=EWR": (3, 50.0)})
    report = gate(within, 20.0, champion, behaviour)
    assert report.passed  # 4.2 = 1.05 * 4.0 is allowed; EWR (3 trips) is not eligible
    iii = report.conditions[2]
    assert iii.values["ineligible_slices"] == ["pickup_borough=EWR"]
    worse = metrics(9.0, {"hour_band=night": (250, 4.21), "pickup_borough=EWR": (3, 1.0)})
    report = gate(worse, 20.0, champion, behaviour)
    assert not report.passed
    assert "hour_band=night" in report.conditions[2].detail


def test_no_champion_only_ii_and_iv_apply(behaviour_settings: BehaviourSettings) -> None:
    report = gate(metrics(4.0), 5.0, None, good_behaviour(behaviour_settings))
    assert report.passed
    assert not report.champion_present
    payload = report.to_dict()
    assert payload["applicable_conditions"] == ["ii", "iv"]
    assert [c["verdict"] for c in payload["conditions"]] == ["n/a", "pass", "n/a", "pass"]
    assert "only conditions (ii) and (iv) apply" in payload["reasons"][0]
    rejected = gate(metrics(4.0), 5.0, None, bad_behaviour(behaviour_settings))
    assert not rejected.passed
    assert rejected.to_dict()["conditions"][3]["verdict"] == "fail"


@pytest.mark.parametrize(
    ("ok_i", "ok_ii", "ok_iii", "ok_iv"), list(itertools.product([True, False], repeat=4))
)
def test_gate_truth_table(
    behaviour_settings: BehaviourSettings, ok_i: bool, ok_ii: bool, ok_iii: bool, ok_iv: bool
) -> None:
    champion = metrics(10.0, {"hour_band=midday": (1000, 10.0)})
    challenger_mae = 9.0 if ok_i else 9.95
    slice_mae = 10.0 if ok_iii else 11.0
    b0 = challenger_mae + (1.0 if ok_ii else -1.0)
    behaviour = good_behaviour(behaviour_settings) if ok_iv else bad_behaviour(behaviour_settings)
    report = gate(
        metrics(challenger_mae, {"hour_band=midday": (1000, slice_mae)}), b0, champion, behaviour
    )
    verdicts = [c.passed for c in report.conditions]
    assert verdicts == [ok_i, ok_ii, ok_iii, ok_iv]
    assert report.passed is (ok_i and ok_ii and ok_iii and ok_iv)
