"""Offline tests of the pure helpers of ``scripts/e2e_compose.py`` (no Docker, no data)."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def e2e() -> ModuleType:
    path = REPO / "scripts" / "e2e_compose.py"
    spec = importlib.util.spec_from_file_location("_e2e_compose_under_test", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_parse_env_file_ignores_comments_and_quotes(e2e: ModuleType) -> None:
    text = "# comment\n\nA=1\nB = 'two'\nC=\"x=y\"\nnot a pair\n"
    assert e2e.parse_env_file(text) == {"A": "1", "B": "two", "C": "x=y"}


def test_select_steps_keeps_canonical_order_and_skips(e2e: ModuleType) -> None:
    assert e2e.select_steps(None, [], []) == list(e2e.STEPS)
    chosen = e2e.select_steps(["latency", "stack", "parity"], ["parity"], [])
    assert chosen == ["stack", "latency"]
    assert "stack" not in e2e.select_steps(None, [], ["stack"])
    with pytest.raises(ValueError, match="unknown step"):
        e2e.select_steps(["nope"], [], [])


@pytest.mark.parametrize("q", [0, 50, 95, 99, 100])
def test_percentile_matches_numpy(e2e: ModuleType, q: float) -> None:
    values = list(np.random.default_rng(1).exponential(size=101))
    assert e2e.percentile(values, q) == pytest.approx(float(np.percentile(values, q)))


def test_latency_summary_is_in_milliseconds(e2e: ModuleType) -> None:
    summary = e2e.latency_summary([0.001, 0.002, 0.003])
    assert summary["n"] == 3
    assert summary["p50_ms"] == pytest.approx(2.0)
    assert summary["mean_ms"] == pytest.approx(2.0)


def test_histogram_totals_reads_one_endpoint(e2e: ModuleType) -> None:
    text = "\n".join(
        [
            "# HELP model_api_http_request_duration_seconds x",
            'model_api_http_request_duration_seconds_bucket{endpoint="/v1/predict",'
            'le="0.1",method="POST"} 3.0',
            'model_api_http_request_duration_seconds_count{endpoint="/v1/predict",'
            'method="POST"} 4.0',
            'model_api_http_request_duration_seconds_sum{endpoint="/v1/predict",method="POST"} 0.2',
            'model_api_http_request_duration_seconds_count{endpoint="/ready",method="GET"} 9.0',
        ]
    )
    total, count = e2e.histogram_totals(text, e2e.LATENCY_METRIC, "/v1/predict")
    assert (total, count) == (pytest.approx(0.2), 4.0)


def test_prediction_log_records_filters_by_prefix(e2e: ModuleType) -> None:
    lines = [
        json.dumps({"request_id": "p-0", "trip_index": 1, "prediction_raw": 3.5}),
        json.dumps({"request_id": "other", "trip_index": 0, "prediction_raw": 1.0}),
        json.dumps({"request_id": "p-0", "msg": "no prediction"}),
        "not json",
        "{broken",
    ]
    assert e2e.prediction_log_records(lines, "p-") == {("p-0", 1): 3.5}


def test_compare_predictions_counts_above_threshold(e2e: ModuleType) -> None:
    out = e2e.compare_predictions([1.0, 2.0, 3.0], [1.0, 2.0 + 1e-12, 3.1])
    assert out["n"] == 3
    assert out["n_identical"] == 1
    assert out["n_above_threshold"] == 1
    assert out["max_abs_diff"] == pytest.approx(0.1)
    with pytest.raises(ValueError, match="length"):
        e2e.compare_predictions([1.0], [])


def test_mean_absolute_error(e2e: ModuleType) -> None:
    assert e2e.mean_absolute_error([1.0, 3.0], [2.0, 1.0]) == pytest.approx(1.5)
    with pytest.raises(ValueError, match="non-empty"):
        e2e.mean_absolute_error([], [])


def test_relative_difference(e2e: ModuleType) -> None:
    assert e2e.relative_difference(2.0, 2.0) == 0.0
    assert e2e.relative_difference(2.0, 2.02) == pytest.approx(0.01)
    assert math.isinf(e2e.relative_difference(0.0, 1.0))


def _summary(mae: float, sha: str) -> dict:
    metrics = {m: {"mae": mae, "rmse": 2 * mae} for m in ("challenger", "variant_b", "b0")}
    return {
        "metrics": metrics,
        "booster_sha256": {"a": sha, "b": sha},
        "n_trees": {"a": 10, "b": 12},
    }


def test_compare_with_reference_identical_and_drifted(e2e: ModuleType) -> None:
    same = e2e.compare_with_reference(_summary(2.0, "x"), _summary(2.0, "x"))
    assert same["all_metrics_identical"]
    assert same["boosters_identical"]
    assert same["within_tolerance"]
    drift = e2e.compare_with_reference(_summary(2.03, "y"), _summary(2.0, "x"))
    assert not drift["all_metrics_identical"]
    assert not drift["boosters_identical"]
    assert not drift["within_tolerance"]
    assert drift["max_abs_rel_diff"] == pytest.approx(0.015)


def test_data_hash_mismatch_kind(e2e: ModuleType) -> None:
    rec = {"2023-09": {"sha256": "a", "rows": 1, "dvc_md5": "m"}}
    assert e2e.data_hash_mismatch_kind(rec, rec) == "none"
    no_dvc = {"2023-09": {"sha256": "a", "rows": 1, "dvc_md5": None}}
    assert e2e.data_hash_mismatch_kind(rec, no_dvc) == "dvc_md5_only"
    other = {"2023-09": {"sha256": "b", "rows": 1, "dvc_md5": "m"}}
    assert e2e.data_hash_mismatch_kind(rec, other) == "content"
    assert e2e.data_hash_mismatch_kind(rec, {}) == "content"


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "x": [0.1, np.nan, 2.0],
            "s": pd.Series(["a", None, "c"], dtype="str"),
            "i": pd.Series([1, None, 3], dtype="Int64"),
        }
    )


def test_frame_difference_identical(e2e: ModuleType) -> None:
    out = e2e.frame_difference(_frame(), _frame())
    assert out["equal"]
    assert out["equal_within_tolerance"]
    assert out["differing_cells"] == 0


def test_frame_difference_last_bit_float_is_within_tolerance(e2e: ModuleType) -> None:
    right = _frame()
    right.loc[0, "x"] = np.nextafter(0.1, 1.0)
    out = e2e.frame_difference(_frame(), right)
    assert not out["equal"]
    assert out["equal_within_tolerance"]
    assert out["differing_columns"]["x"]["cells"] == 1


def test_frame_difference_string_or_dtype_change_fails(e2e: ModuleType) -> None:
    right = _frame()
    right.loc[2, "s"] = "z"
    assert not e2e.frame_difference(_frame(), right)["equal_within_tolerance"]
    retyped = _frame().astype({"i": "float64"})
    out = e2e.frame_difference(_frame(), retyped)
    assert out["dtype_mismatches"] == {"i": ["Int64", "float64"]}
    assert not out["equal_within_tolerance"]
    assert not e2e.frame_difference(_frame(), _frame().iloc[:2])["equal"]


def test_trip_request_maps_missing_optionals_to_none(e2e: ModuleType) -> None:
    record = {
        "pickup_datetime": pd.Timestamp("2024-01-05 08:30:00"),
        "PULocationID": np.int32(74),
        "DOLocationID": 236,
        "trip_distance": np.float64(2.5),
        "VendorID": 2,
        "passenger_count": pd.NA,
        "RatecodeID": float("nan"),
        "trip_type": 1,
    }
    out = e2e.trip_request(record)
    assert out == {
        "pickup_datetime": "2024-01-05T08:30:00",
        "PULocationID": 74,
        "DOLocationID": 236,
        "trip_distance": 2.5,
        "VendorID": 2,
        "passenger_count": None,
        "RatecodeID": None,
        "trip_type": 1,
    }
    assert type(out["PULocationID"]) is int
    with pytest.raises(ValueError, match="VendorID"):
        e2e.trip_request({**record, "VendorID": None})


def test_batches(e2e: ModuleType) -> None:
    assert [list(b) for b in e2e.batches(list(range(5)), 2)] == [[0, 1], [2, 3], [4]]


def test_report_round_trip_and_overall(e2e: ModuleType, tmp_path: Path) -> None:
    report = e2e.Report.new(tmp_path, {"git": {"commit": "abc"}})
    ok = e2e.StepResult("stack")
    ok.check("fine", True)
    ok.status = "passed"
    report.save(ok)
    bad = e2e.StepResult("pipeline")
    bad.check("broken", False, "why")
    bad.status = "failed"
    report.save(bad)
    loaded = e2e.Report.load(report.path)
    assert loaded.content["overall"] == "failed"
    assert loaded.passed_steps() == ["stack"]
    assert loaded.content["steps"]["pipeline"]["checks"][0]["detail"] == "why"
    assert report.path.name.startswith("e2e-")


def test_first_json_document_skips_mlflow_view_lines(e2e: ModuleType) -> None:
    text = 'View run x at: http://m/{a}\n{\n  "a": 1\n}\nView experiment at: http://m\n'
    assert e2e.first_json_document(text) == {"a": 1}
    with pytest.raises(ValueError, match="no JSON"):
        e2e.first_json_document("nothing here\n")


def test_first_state_at_finds_the_first_sample_with_a_status(e2e: ModuleType) -> None:
    trace = [
        {"at": "t1", "ready_body": {"status": "loading"}},
        {"at": "t2", "ready_body": "not json"},
        {"at": "t3", "ready_body": {"status": "retrying", "attempts": 5}},
        {"at": "t4", "ready_body": {"status": "retrying", "attempts": 6}},
        {"at": "t5", "ready_body": {"status": "ready"}},
    ]
    assert e2e.first_state_at(trace, "retrying") == "t3"
    assert e2e.first_state_at(trace, "ready") == "t5"
    assert e2e.first_state_at(trace, "failed") is None
    assert e2e.first_state_at([], "ready") is None


def test_ready_sample_helpers_and_attempt_growth(e2e: ModuleType) -> None:
    retrying = {"ready": (503, {"status": "retrying", "attempts": 6})}
    assert e2e.ready_status(retrying) == "retrying"
    assert e2e.ready_attempts(retrying) == 6
    unreachable = {"ready": (None, "ConnectionError")}
    assert e2e.ready_status(unreachable) is None
    assert e2e.ready_attempts(unreachable) is None
    assert e2e.attempts_grew(6, 7)
    assert not e2e.attempts_grew(6, 6)  # the loader stopped
    assert not e2e.attempts_grew(None, 7)
    assert not e2e.attempts_grew(6, None)


def test_health_ok_once_up_ignores_the_restart_gap(e2e: ModuleType) -> None:
    assert e2e.health_ok_once_up([{"health": None}, {"health": 200}, {"health": 200}])
    assert not e2e.health_ok_once_up([{"health": 200}, {"health": None}])
    assert not e2e.health_ok_once_up([{"health": None}])


def test_reference_keys_follow_the_brief(e2e: ModuleType) -> None:
    assert e2e.reference_keys("nyc-green-duration", "1") == (
        "nyc-green-duration/v1/reference.parquet",
        "nyc-green-duration/v1/reference_meta.json",
    )


def test_s3_store_maps_every_configured_stage(e2e: ModuleType) -> None:
    from types import SimpleNamespace

    from mlops_framework.common.config import STAGES, load_base_config

    ctx = SimpleNamespace(
        s3_url="http://127.0.0.1:8333",
        env={"S3_ACCESS_KEY_ID": "key", "S3_SECRET_ACCESS_KEY": "secret"},
    )
    store = e2e.s3_store(ctx)
    buckets = load_base_config(apply_env=False).storage.s3.buckets
    assert set(store.stage_roots) == set(STAGES)
    assert store.stage_roots["reference"].endswith(buckets.for_stage("reference"))


def test_resume_writes_into_the_folder_of_the_resumed_report(e2e: ModuleType) -> None:
    report = Path("reports") / "e2e-x" / "e2e-1.json"
    assert e2e.resolve_out_dir(None, report) == Path("reports") / "e2e-x"
    assert e2e.resolve_out_dir(Path("elsewhere"), report) == Path("elsewhere")
    assert e2e.resolve_out_dir(None, None) == e2e.REPO / "reports" / "e2e"


def test_one_shot_exit_codes(e2e: ModuleType) -> None:
    lines = [
        '{"Service": "check-config", "ExitCode": 0}',
        "not json",
        '{"Service": "create-buckets", "ExitCode": 1}',
        '{"Service": "mlflow", "ExitCode": 0}',
    ]
    assert e2e.one_shot_exit_codes(lines) == {
        "check-config": 0,
        "create-buckets": 1,
        "mlflow-init-users": None,
    }


def test_code_mismatch_kind(e2e: ModuleType) -> None:
    assert e2e.code_mismatch_kind("git_commit", True) == "reused_version_from_other_commit"
    assert e2e.code_mismatch_kind("source_sha256", False) == "unexpected"
    assert e2e.code_mismatch_kind("data_chain", True) == "unexpected"
