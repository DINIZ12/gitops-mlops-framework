"""Offline detection tests PR7A/PR7B: calendar, delay logic, split, conditions (synthetic data)."""

from __future__ import annotations

import gzip
import json
from collections.abc import Callable
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from harness import sensitivity
from harness.checks import by_id
from harness.checks import detection as det
from harness.detection import (
    accept,
    by_day,
    daily_runs,
    detection_delay,
    held_out_mask,
    inside_run_dates,
    is_attributable,
    log_object_key,
    month_dates,
    request_payloads,
    temporary_store,
    within,
    write_log_day,
)
from harness.env import HarnessContext
from harness.results import run_check
from mlops_framework.common.config import (
    DataContract,
    MonitoringConfig,
    ServingConfig,
    TrainingConfig,
    load_monitoring_config,
)
from mlops_framework.common.months import Month
from mlops_framework.common.schema import enforce_schema
from mlops_framework.common.storage import DataStore
from mlops_framework.features import build_training_table
from mlops_framework.features.pipeline import features_key
from mlops_framework.model import DurationPredictor
from mlops_framework.monitoring.predictions import read_prediction_log
from mlops_framework.validation.pipeline import batch_key
from synth import make_raw_batch

TEST_MONTH = "2024-03"
WINDOW = ("2023-11", "2023-12", "2024-01")
ALL_MONTHS = (*WINDOW, "2024-02", TEST_MONTH)


# --------------------------------------------------------------------------- calendar
def test_daily_runs_cover_the_month_and_the_run_before_day_one() -> None:
    runs = daily_runs("2024-03", 7)
    assert [r.k for r in runs] == list(range(32))
    first = runs[0]
    assert first.run_date == date(2024, 3, 1)
    assert (first.window_start, first.window_end) == (date(2024, 2, 23), date(2024, 3, 1))
    day1 = runs[1]
    assert day1.run_date == date(2024, 3, 2)
    assert (day1.window_start, day1.window_end) == (date(2024, 2, 24), date(2024, 3, 2))
    # k < 7 reaches into the month before, k = 7 is the first window inside the month
    assert all(r.window_start < date(2024, 3, 1) for r in runs[1:7])
    assert runs[7].window_start == date(2024, 3, 1)
    assert runs[-1].run_date == date(2024, 4, 1)
    assert all((r.window_end - r.window_start).days == 7 for r in runs)


def test_daily_runs_follow_the_month_length_and_the_window() -> None:
    assert len(daily_runs("2024-02", 7)) == 30  # leap year: 29 days + the run before day 1
    assert len(daily_runs("2025-02", 3)) == 29
    assert daily_runs("2025-02", 3)[0].window_start == date(2025, 1, 29)
    assert month_dates("2025-02")[-1] == date(2025, 2, 28)


def test_inside_run_dates_keep_every_window_inside_the_months() -> None:
    dates = inside_run_dates(["2024-01", "2024-02", "2024-03"], 7)
    assert dates[0] == date(2024, 1, 8)  # window 01-01 .. 01-07
    assert dates[-1] == date(2024, 4, 1)  # window 03-25 .. 03-31
    assert len(dates) == 91 - 7 + 1
    assert len(set(dates)) == len(dates)


# --------------------------------------------------------------------------- delay logic
def test_detection_delay_is_the_first_significant_daily_run() -> None:
    assert detection_delay({0: True, 1: False, 2: False, 3: True, 4: True}) == 3
    assert detection_delay({0: True, 1: False}) is None  # the run before day 1 never counts
    assert detection_delay({}) is None


def test_within_counts_delays_up_to_the_limit() -> None:
    assert within(7, 7)
    assert within(1, 7)
    assert not within(8, 7)
    assert not within(None, 7)


def test_attribution_needs_a_quiet_control_up_to_the_delay() -> None:
    control = {0: True, 1: False, 2: False, 3: True, 9: True}
    assert is_attributable(2, control) is True  # control first significant at k = 3
    assert is_attributable(3, control) is False  # same day as the control
    assert is_attributable(5, control) is False
    assert is_attributable(None, control) is None
    assert is_attributable(4, {0: True}) is True  # k = 0 is shared and not counted


def test_run_summary_names_delay_features_and_attribution() -> None:
    def rows(flags: dict[int, bool]) -> list[dict]:
        return [
            {
                "k": k,
                "run_date": f"d{k}",
                "status": "ok",
                "significant_drift": f,
                "persistent_features": "trip_distance" if f else "",
                "drifted_features": "trip_distance" if f else "",
            }
            for k, f in flags.items()
        ]

    shifted = rows({0: False, 1: False, 2: True, 3: True})
    control = rows({0: False, 1: False, 2: False, 3: True})
    out = det.run_summary("2024-03", "S1", shifted, control)
    assert out["k_star"] == 2
    assert out["features_at_k_star"] == "trip_distance"
    assert out["detected_within_7"] is True
    assert out["attributable"] is True
    assert out["significant_runs"] == 2
    assert det.run_summary("2024-03", "control", control, control)["attributable"] is None


def test_pr7a_summary_counts_per_champion_and_overall() -> None:
    runs = [
        {"month": "a", "scenario": "control", "k_star": None},
        {
            "month": "a",
            "scenario": "S1",
            "k_star": 2,
            "detected_within_7": True,
            "attributable": True,
        },
        {
            "month": "a",
            "scenario": "S2",
            "k_star": 9,
            "detected_within_7": False,
            "attributable": True,
        },
        {
            "month": "a",
            "scenario": "S3",
            "k_star": None,
            "detected_within_7": False,
            "attributable": None,
        },
    ]
    fa = [
        {
            "champion_test_month": "a",
            "batch": "b",
            "runs_ok": 40,
            "runs_significant": 2,
            "false_alarm_share": 0.05,
        }
    ]
    rows = det.pr7a_summary(runs, fa)
    assert rows[0]["detected_within_7"] == 1
    assert rows[0]["detected_at_all"] == 2
    assert rows[0]["attributable"] == 2
    assert rows[-1]["champion"] == "overall"
    assert rows[-1]["false_alarm_share"] == pytest.approx(0.05)


# --------------------------------------------------------------------------- held-out split
def test_held_out_split_is_disjoint_deterministic_and_balanced() -> None:
    first = held_out_mask(1001, 42, "2024-01")
    second = ~first
    assert first.sum() == 500
    assert second.sum() == 501
    assert not (first & second).any()
    assert (first | second).all()
    np.testing.assert_array_equal(first, held_out_mask(1001, 42, "2024-01"))
    assert not np.array_equal(first, held_out_mask(1001, 42, "2024-02"))
    assert not np.array_equal(first, held_out_mask(1001, 7, "2024-01"))
    tiny = held_out_mask(2, 42, "2024-01")
    assert tiny.sum() == 1
    assert (~tiny).sum() == 1


# --------------------------------------------------------------------------- requests and log
@pytest.fixture(scope="module")
def trip_model() -> object:
    from mlops_framework.common.config import load_serving_config
    from model_api.schemas import build_request_models

    return build_request_models(load_serving_config().request)[0]


def requests_of(month: str, n: int = 400, seed: int = 3) -> pd.DataFrame:
    from harness.frames import request_view

    raw = make_raw_batch(month, n=n, seed=seed)
    return request_view(enforce_schema(raw).frame)


def test_payloads_are_plain_json_values() -> None:
    payload = request_payloads(requests_of("2024-03", 50))[0]
    assert set(payload) == {
        "pickup_datetime",
        "PULocationID",
        "DOLocationID",
        "trip_distance",
        "VendorID",
        "passenger_count",
        "RatecodeID",
        "trip_type",
    }
    json.dumps(payload)
    assert isinstance(payload["pickup_datetime"], str)


def test_accept_uses_the_service_request_model(trip_model: object) -> None:
    requests = requests_of("2024-03")
    result = accept(requests, trip_model)
    assert result.sent == len(requests)
    assert len(result.records) + result.refused == result.sent
    # zero distances and the joint missing block are refused by the request model
    zero = int((requests["trip_distance"].fillna(0) <= 0).sum())
    assert result.refused >= zero > 0
    assert any("trip_distance" in reason for reason in result.refused_reasons)
    far = requests.copy()
    far["trip_distance"] = 150.0
    assert len(accept(far, trip_model).records) == 0


def test_log_objects_are_read_back_by_the_framework(trip_model: object) -> None:
    accepted = accept(requests_of("2024-03", 300), trip_model)
    days = by_day(accepted.records)
    day, positions = next(iter(days.items()))
    records = [accepted.records[i] for i in positions]
    preds = [(1.5, 1.5, False)] * len(records)
    with temporary_store("test") as store:
        key = write_log_day(store, "green", day, records, preds, model_name="m", version="v")
        assert key == log_object_key("green", day, "v")
        text = gzip.decompress(store.read_bytes("predictions", key)).decode()
        assert len(text.splitlines()) == len(records)
        batch = read_prediction_log(store, "green", day, date.fromordinal(day.toordinal() + 1))
        assert batch.live == len(records)
        assert batch.unparsed == 0
        root = store.stage_roots["raw"].rsplit("/", 1)[0]
    assert not store.fs.exists(root)


def test_resampling_scenarios_keep_the_count_and_the_request_fields() -> None:
    requests = requests_of("2024-03", 600)
    for name in ("S2", "S3"):
        out, info = det.apply_input_scenario(name, requests)
        assert len(out) == len(requests)
        assert info["share_after"] > info["share_before"] * 0.9
        merged = out.merge(requests.drop_duplicates(), how="left", indicator=True)
        assert (merged["_merge"] == "both").all()  # every drawn row is an original request
    s1, _ = det.apply_input_scenario("S1", requests)
    np.testing.assert_allclose(s1["trip_distance"], requests["trip_distance"] * 1.2)
    assert s1.drop(columns="trip_distance").equals(requests.drop(columns="trip_distance"))
    control, _ = det.apply_input_scenario("control", requests)
    assert control is requests
    with pytest.raises(ValueError, match="unknown input scenario"):
        det.apply_input_scenario("S9", requests)


# --------------------------------------------------------------------------- small replay
@pytest.fixture
def detection_context(
    tmp_path: Path,
    training_config: TrainingConfig,
    contract: DataContract,
    serving_config: ServingConfig,
    config_dir: Path,
    tiny_model: tuple[DurationPredictor, object],
) -> Callable[..., HarnessContext]:
    """A context with five synthetic months (validated + features) and a tiny champion."""
    store = DataStore.local(tmp_path / "data")
    for i, month in enumerate(ALL_MONTHS):
        raw = make_raw_batch(month, n=1200, seed=200 + i)
        store.write_parquet(enforce_schema(raw).frame, "validated", batch_key(month))
        table = build_training_table(raw, month, contract=contract).frame
        store.write_parquet(table, "features", features_key(month))
    base = load_monitoring_config(config_dir, apply_env=False)

    def build(**drift: object) -> HarnessContext:
        config = base.model_copy(
            update={"drift": base.drift.model_copy(update={"min_window_rows": 100, **drift})}
        )
        ctx = HarnessContext(
            store=store,
            config=training_config,
            contract=contract,
            serving=serving_config,
            reports_dir=tmp_path / "reports",
            cache_dir=tmp_path / "cache",
            scenarios_dir=tmp_path / "scenarios",
            monitoring=config,
        )
        m = Month.parse(TEST_MONTH)
        predictor, _ = tiny_model
        champion = det.Champion(
            m, m.shift(-1), tuple(Month.parse(w) for w in WINDOW), predictor, 5.0, None
        )
        ctx._memo[f"detection_champion_{m}"] = champion
        return ctx

    return build


def test_month_runs_replay_the_month_before_and_the_month(
    detection_context: Callable[..., HarnessContext],
) -> None:
    ctx = detection_context()
    model = det.champion(ctx, TEST_MONTH)
    rows, counts = det.month_runs(ctx, model, "control")
    assert [r["k"] for r in rows] == list(range(32))
    assert rows[0]["window_start"] == "2024-02-23"
    assert rows[0]["requests_on_day_k"] == 0
    assert counts["previous_month_tail"]["days"][0] == "2024-02-23"
    assert counts["previous_month_tail"]["requests_logged"] > 0
    # every window holds 7 days of accepted requests (the month before included)
    assert all(r["window_rows"] > 0 for r in rows)
    assert counts["requests_logged_in_month"] == sum(r["requests_on_day_k"] for r in rows)
    assert counts["requests"]["accepted"] >= counts["requests_logged_in_month"]
    assert counts["reference"]["months"] == list(WINDOW)
    assert all(f"score_{f.name}" in rows[1] for f in ctx.monitoring.drift.features)


def test_drift_limits_come_from_the_configuration(
    detection_context: Callable[..., HarnessContext],
) -> None:
    model = det.champion(detection_context(), TEST_MONTH)
    strict = detection_context(threshold=0.0)  # every score >= 0: every feature drifts
    rows, _ = det.month_runs(strict, det.champion(strict, TEST_MONTH), "control")
    assert det.detection_delay({r["k"]: r["significant_drift"] for r in rows}) == 1
    lax = detection_context(threshold=2.0)  # no score reaches 2
    rows, _ = det.month_runs(lax, model, "control")
    assert not any(r["significant_drift"] for r in rows)
    few = detection_context(min_window_rows=10**9)
    rows, _ = det.month_runs(few, model, "control")
    assert {r["status"] for r in rows} == {"insufficient_data"}


def test_false_alarm_runs_use_disjoint_halves(
    detection_context: Callable[..., HarnessContext],
) -> None:
    ctx = detection_context()
    model = det.champion(ctx, TEST_MONTH)
    rows, summary = det.false_alarm_runs(ctx, model)
    assert rows[0]["run_date"] == "2023-11-08"
    assert rows[-1]["run_date"] == "2024-02-01"
    for info in summary["split"]:
        assert info["first_half_rows"] + info["second_half_rows"] == info["batch_rows"]
        assert 0 < info["reference_rows"] < info["feature_rows"]
        assert info["second_half_requests"] > 0
    assert summary["reference"]["rows"] == sum(i["reference_rows"] for i in summary["split"])
    ok = [r for r in rows if r["status"] == "ok"]
    assert summary["runs_ok"] == len(ok)
    share = summary["runs_significant"] / len(ok)
    assert summary["false_alarm_share"] == pytest.approx(share)


def test_held_out_halves_have_no_trip_in_common(
    detection_context: Callable[..., HarnessContext],
) -> None:
    ctx = detection_context()
    table, requests, _ = det.held_out_halves(ctx, Month.parse("2023-12"))
    reference_keys = set(zip(table["pickup_datetime"], table["trip_distance"], strict=True))
    request_keys = set(zip(requests["pickup_datetime"], requests["trip_distance"], strict=True))
    assert reference_keys
    assert request_keys
    assert not reference_keys & request_keys


def test_pr7b_condition_at_its_boundary(
    detection_context: Callable[..., HarnessContext],
) -> None:
    ctx = detection_context()
    model = det.champion(ctx, TEST_MONTH)
    replay = det.replay_month(ctx, model, model.test_month)
    labels = ctx.features(TEST_MONTH)
    first = det.performance_check(ctx, model, labels, replay)
    mae = first["champion_mae"]
    zero = ctx.monitoring.model_copy(
        update={"performance": ctx.monitoring.performance.model_copy(update={"margin": 0.0})}
    )

    def verdict(reference_mae: float, config: MonitoringConfig) -> bool:
        ctx.monitoring = config
        model.reference_mae = reference_mae
        return det.performance_check(ctx, model, labels, replay)["performance_condition"]

    base = detection_context().monitoring
    assert verdict(mae, zero) is False  # equal is not above the limit
    assert verdict(np.nextafter(mae, 0.0), zero) is True  # just above it
    assert verdict(mae / 1.05, base) is False  # ratio 1.05 <= 1 + 0.10
    assert verdict(mae / 1.05, zero) is True  # a changed margin changes the verdict
    row = det.performance_row(TEST_MONTH, "control", first)
    assert row["rows_joined"] + row["unmatched_log"] + row["excluded_records"] == row["log_records"]
    assert row["rows_joined"] > 0


def test_label_variants_shift_only_the_target(
    detection_context: Callable[..., HarnessContext],
) -> None:
    ctx = detection_context()
    tables, info = det.label_tables(ctx, Month.parse(TEST_MONTH))
    control, s4 = tables["control"], tables["S4_with_over_60"]
    assert len(s4) == len(control)
    assert len(tables["S4"]) == len(control) - info["over_max_after_shift"]
    assert (s4["duration_min"] >= control["duration_min"]).all()
    assert s4.drop(columns="duration_min").equals(control.drop(columns="duration_min"))


def test_pr7_checks_are_registered_and_write_their_tables(
    detection_context: Callable[..., HarnessContext], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(det, "INPUT_SCENARIOS", ("control", "S1"))
    assert by_id("pr7a").id == "PR7A"
    assert by_id("PR7B").id == "PR7B"
    ctx = detection_context()
    check = by_id("PR7B")
    small = type(check)(
        check.id,
        check.title,
        check.seed,
        check.parameters,
        lambda c: det.run_pr7b(c, months=(TEST_MONTH,)),
    )
    envelope, ran = run_check(small, ctx)
    assert ran
    assert len(envelope["results"]["rows"]) == 3
    assert envelope["results"]["config"]["monitoring"]["performance"]["margin"] == 0.1
    assert "monitoring_config_sha256" in envelope
    assert (ctx.reports_dir / "PR7B.csv").is_file()
    check = by_id("PR7A")
    small = type(check)(
        check.id,
        check.title,
        check.seed,
        check.parameters,
        lambda c: det.run_pr7a(c, months=(TEST_MONTH,)),
    )
    envelope, _ = run_check(small, ctx)
    assert envelope["csv_files"][:3] == [
        "PR7A_days.csv",
        "PR7A_false_alarms.csv",
        "PR7A_summary.csv",
    ]
    analysis = envelope["results"]["sensitivity_after_the_fact"]
    assert analysis["label"] == "analysis after the fact, not the test of record"
    assert analysis["reproduction_check"]["reproduces_framework"] is True
    assert len(analysis["variants"]) == 10
    assert (ctx.reports_dir / "PR7A_sensitivity_after_the_fact_summary.csv").is_file()
    assert len(envelope["results"]["runs"]) == 2
    assert envelope["results"]["summary"][-1]["champion"] == "overall"
    days = pd.read_csv(ctx.reports_dir / "PR7A_days.csv")
    assert len(days) == 2 * 32


# --------------------------------------------------------------------------- D43 sensitivity
def scored(day: int, status: str = "ok", **scores: float) -> dict:
    row = {"run_date": f"2024-03-{day:02d}", "status": status}
    row.update({f"score_{k}": v for k, v in scores.items()})
    return row


def test_sensitivity_variants_are_the_fixed_ten() -> None:
    names = ["PULocationID", "DOLocationID", "trip_distance"]
    out = sensitivity.variants(names)
    assert [v["limit"] for v in out] == [0.10, 0.10, 0.15, 0.15, 0.20, 0.20, 0.25, 0.25, 0.30, 0.30]
    assert out[0]["features"] == names
    assert out[1]["features"] == ["trip_distance"]


def test_a_changed_limit_changes_the_verdict() -> None:
    rows = [scored(1, trip_distance=0.12), scored(2, trip_distance=0.12)]
    assert [v["significant"] for v in sensitivity.verdicts(rows, ["trip_distance"], 0.10, 2)] == [
        False,
        True,
    ]
    assert not any(v["significant"] for v in sensitivity.verdicts(rows, ["trip_distance"], 0.15, 2))
    # persistence: a gap day, or a previous run without status ok, breaks the pair
    gap = [scored(1, trip_distance=0.2), scored(3, trip_distance=0.2)]
    assert not any(v["significant"] for v in sensitivity.verdicts(gap, ["trip_distance"], 0.1, 2))
    low = [scored(1, "insufficient_data", trip_distance=0.2), scored(2, trip_distance=0.2)]
    assert not any(v["significant"] for v in sensitivity.verdicts(low, ["trip_distance"], 0.1, 2))


def test_the_feature_subset_is_respected() -> None:
    rows = [scored(d, PULocationID=0.3, trip_distance=0.05) for d in (1, 2, 3)]
    all_features = sensitivity.verdicts(rows, ["PULocationID", "trip_distance"], 0.1, 2)
    assert all_features[1]["persistent"] == ["PULocationID"]
    without_zones = sensitivity.verdicts(rows, ["trip_distance"], 0.1, 2)
    assert not any(v["significant"] or v["drifted"] for v in without_zones)


def test_post_processing_reproduces_the_framework_verdicts(
    detection_context: Callable[..., HarnessContext],
) -> None:
    for limit in (0.0, 0.1):
        ctx = detection_context(threshold=limit)
        rows, _ = det.month_runs(ctx, det.champion(ctx, TEST_MONTH), "S1")
        names = [f.name for f in ctx.monitoring.drift.features]
        check = sensitivity.reproduction_check([rows], names, limit, 2)
        assert check["rows_compared"] == 32
        assert check["reproduces_framework"], check["first_mismatches"]
    tampered = [dict(r) for r in rows]
    tampered[5]["significant_drift"] = not tampered[5]["significant_drift"]
    assert sensitivity.reproduction_check([tampered], names, 0.1, 2)["mismatches"] == 1


def test_champion_summary_names_the_fit_cache_entry(
    detection_context: Callable[..., HarnessContext],
) -> None:
    summary = det.champion(detection_context(), TEST_MONTH).summary()
    assert "fit_cache_entry" in summary
    assert "fit_key" not in summary  # the secret scan flags "<...>key": "<64 hex>"
