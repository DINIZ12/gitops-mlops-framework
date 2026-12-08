"""Pure functions of the pipeline DAGs (``dags/pipeline_logic.py``) without Airflow.

The documents fed to the branch functions have the shapes of the real command outputs
(field names from the framework's own tests and modules: ``mlops validation run --json``,
``training decide/split/register``, ``monitoring plan/drift/performance``, ``promotion
open/wait-merge/wait-rollout``).
"""

from __future__ import annotations

import importlib
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

DAGS = Path(__file__).resolve().parents[2] / "dags"


def _load() -> ModuleType:
    if str(DAGS) not in sys.path:
        sys.path.insert(0, str(DAGS))
    return importlib.import_module("pipeline_logic")


pl = _load()
RUN_ID = "0123456789abcdef0123456789abcdef"


# --------------------------------------------------------------------------- value checks
@pytest.mark.parametrize("good", ["2024-01", "1999-12", " 2026-08 "])
def test_month_ok(good: str) -> None:
    assert pl.check_month(good) == good.strip()


@pytest.mark.parametrize("bad", ["", None, "2024-13", "2024-1", "24-01", "2024-01-01", "2024-00"])
def test_month_refused(bad: Any) -> None:
    with pytest.raises(pl.ParameterError, match="month"):
        pl.check_month(bad)


def test_dates() -> None:
    assert pl.check_date("2024-01-08") == "2024-01-08"
    for bad in ("2024-02-30", "2024-1-8", "", "2024-01-08T00:00"):
        with pytest.raises(pl.ParameterError):
            pl.check_date(bad)
    assert pl.optional_date("", "as_of") is None
    assert pl.optional_date(None, "as_of") is None


@pytest.mark.parametrize(("value", "out"), [(3, 3), ("12", 12), (" 7 ", 7)])
def test_int_ok(value: Any, out: int) -> None:
    assert pl.check_int(value, "version") == out


@pytest.mark.parametrize("bad", [0, -1, "1.5", "x", True, None, "", "٣"])
def test_int_refused(bad: Any) -> None:
    with pytest.raises(pl.ParameterError):
        pl.check_int(bad, "version")


def test_seed_may_be_zero() -> None:
    assert pl.check_int(0, "seed", minimum=0) == 0


@pytest.mark.parametrize(
    ("value", "out"),
    [
        ("", "https://d37ci6vzurychx.cloudfront.net"),
        (None, "https://d37ci6vzurychx.cloudfront.net"),
        (
            "http://seaweedfs.mlops-core.svc.cluster.local:8333/tlc-mirror/",
            "http://seaweedfs.mlops-core.svc.cluster.local:8333/tlc-mirror",
        ),
        ("https://example.org", "https://example.org"),
    ],
)
def test_source_ok(value: Any, out: str) -> None:
    assert pl.check_source(value) == out


@pytest.mark.parametrize(
    "bad",
    [
        "file:///data/mirror",
        "/data/mirror",
        "ftp://x",
        "http://",
        "http://u:p@host/x",
        "http://host/x?y=1",
        "http://host/x#f",
        "http://host/a b",
    ],
)
def test_source_refused(bad: str) -> None:
    with pytest.raises(pl.ParameterError, match="source"):
        pl.check_source(bad)


def test_choice_and_text_and_run_id() -> None:
    assert pl.check_choice("", "pointer", ("publish", "skip"), "publish") == "publish"
    assert pl.check_choice("skip", "pointer", ("publish", "skip"), "publish") == "skip"
    with pytest.raises(pl.ParameterError, match=r"publish|skip"):
        pl.check_choice("maybe", "pointer", ("publish", "skip"), "publish")
    with pytest.raises(pl.ParameterError):
        pl.check_choice("", "mode", ("auto",), None)
    assert pl.check_run_id(RUN_ID) == RUN_ID
    with pytest.raises(pl.ParameterError):
        pl.check_run_id("not-a-run")
    assert pl.check_free_text(" drift ", "reason") == "drift"
    with pytest.raises(pl.ParameterError):
        pl.check_free_text("a\nb", "reason")
    with pytest.raises(pl.ParameterError):
        pl.check_free_text("x" * 201, "reason")


def test_source_file_url_and_day_month() -> None:
    assert pl.source_file_url("http://m:8333/tlc-mirror/", "2024-01") == (
        "http://m:8333/tlc-mirror/trip-data/green_tripdata_2024-01.parquet"
    )
    moment = datetime(2024, 2, 1, 0, 0, tzinfo=UTC)
    assert (pl.month_of(moment), pl.day_of(moment)) == ("2024-02", "2024-02-01")


def test_document() -> None:
    with pytest.raises(pl.DocumentError, match="plan: no result document"):
        pl.document(None, "plan")
    with pytest.raises(pl.DocumentError, match="not a JSON object: list"):
        pl.document([1], "plan")
    with pytest.raises(pl.DocumentError, match="lacks date, newest_batch"):
        pl.document({}, "plan", ("date", "newest_batch"))
    assert pl.document({"a": 1}, "x", ("a",)) == {"a": 1}


# --------------------------------------------------------------------------- ingestion
FEB_1 = datetime(2024, 2, 1, tzinfo=UTC)
JAN_1 = datetime(2024, 1, 1, tzinfo=UTC)


def test_resolve_ingestion_scheduled_waits_for_the_interval_month() -> None:
    out = pl.resolve_ingestion(
        {"month": "", "source": "", "as_of": "", "pointer": "publish"},
        interval_start=JAN_1,
        scheduled=True,
        run_day="2024-02-01",
    )
    assert out == {
        "month": "2024-01",
        "source": "https://d37ci6vzurychx.cloudfront.net",
        "as_of": None,
        "pointer": "publish",
        "wait": True,
        "run_day": "2024-02-01",
    }


def test_resolve_ingestion_named_month_does_not_wait() -> None:
    params = {
        "month": "2024-01",
        "source": "http://seaweedfs.mlops-core.svc.cluster.local:8333/tlc-mirror",
        "as_of": "2024-02-03",
        "pointer": "skip",
    }
    for scheduled in (True, False):
        out = pl.resolve_ingestion(
            params, interval_start=None, scheduled=scheduled, run_day="2026-12-08"
        )
        assert (out["month"], out["wait"], out["pointer"], out["as_of"]) == (
            "2024-01",
            False,
            "skip",
            "2024-02-03",
        )
    manual = pl.resolve_ingestion({}, interval_start=FEB_1, scheduled=False, run_day="2026-12-08")
    assert (manual["month"], manual["wait"], manual["pointer"]) == ("2024-02", False, "publish")
    with pytest.raises(pl.ParameterError, match="name the month"):
        pl.resolve_ingestion({}, interval_start=None, scheduled=False, run_day="2026-12-08")
    with pytest.raises(pl.ParameterError, match="pointer"):
        pl.resolve_ingestion(
            {"month": "2024-01", "pointer": "later"},
            interval_start=None,
            scheduled=False,
            run_day="2026-12-08",
        )


def test_source_check() -> None:
    url = "http://m/trip-data/green_tripdata_2024-01.parquet"
    assert pl.source_check(200, wait=False, url=url) is True
    assert pl.source_check(404, wait=True, url=url) is False
    assert pl.source_check(None, wait=True, url=url) is False
    with pytest.raises(pl.ParameterError, match="HTTP 404"):
        pl.source_check(404, wait=False, url=url)
    with pytest.raises(pl.ParameterError, match="no answer"):
        pl.source_check(None, wait=False, url=url)


def _validation(status: str, route: str, month: str = "2024-01") -> dict[str, Any]:
    reasons = (
        [
            {
                "check": "joint_missing",
                "kind": "share",
                "count": 1500,
                "share": 0.3,
                "limit_on": "share",
                "fail_limit": 0.08,
                "detail": "",
            },
            {
                "check": "row_count",
                "kind": "structure",
                "count": 3,
                "share": None,
                "limit_on": "count",
                "fail_limit": 1000.0,
                "detail": "too few rows",
            },
        ]
        if status == "fail"
        else []
    )
    return {
        "months": [
            {
                "month": month,
                "status": status,
                "contract_failed": status == "fail",
                "routed_to": route,
                "contract_version": "1.1.0",
                "row_count": 5000,
                "evaluated": True,
                "failures": [r["check"] for r in reasons],
                "warnings": [],
                "reasons": reasons,
                "schema_problems": [
                    {"column": "fare_amount", "kind": "missing", "detail": "required column"}
                ]
                if status == "fail"
                else [],
                "source_sha256": "ab" * 32,
                "output_keys": [],
            }
        ],
        "contract_failed": status == "fail",
        "error": False,
        "exit_zero_on_fail": True,
    }


@pytest.mark.parametrize(
    ("status", "route", "branch"),
    [
        ("pass", "validated", "build_features"),
        ("warn", "validated", "build_features"),
        ("fail", "quarantine", "quarantine_and_alert"),
    ],
)
def test_validation_route(status: str, route: str, branch: str) -> None:
    assert pl.validation_route(_validation(status, route), "2024-01")[0] == branch


def test_validation_route_refuses_odd_documents() -> None:
    with pytest.raises(pl.DocumentError, match="no single result for 2024-01"):
        pl.validation_route(_validation("pass", "validated", month="2024-02"), "2024-01")
    with pytest.raises(pl.DocumentError, match="unexpected status"):
        pl.validation_route(_validation("fail", "validated"), "2024-01")
    with pytest.raises(pl.DocumentError, match="lacks"):
        pl.validation_route({"months": []}, "2024-01")


def test_quarantine_message() -> None:
    _, row = pl.validation_route(_validation("fail", "quarantine"), "2024-01")
    text = pl.quarantine_message(row)
    assert text.startswith("batch 2024-01 failed data contract 1.1.0 and is quarantined: ")
    assert "joint_missing (share 0.3 > limit 0.08)" in text
    assert "row_count (count 3 > limit 1000.0; too few rows)" in text
    assert "schema fare_amount: required column" in text
    assert "no reason recorded" in pl.quarantine_message({"month": "2024-01"})


def test_asset_extra() -> None:
    assert pl.asset_extra("2024-01", None) == {"month": "2024-01", "as_of": None}
    assert pl.asset_extra("2024-01", "2024-02-03") == {"month": "2024-01", "as_of": "2024-02-03"}
    with pytest.raises(pl.ParameterError):
        pl.asset_extra("2024-1", None)


# --------------------------------------------------------------------------- training
def test_resolve_training_from_asset_event() -> None:
    events = [{"month": "2023-12", "as_of": None}, {"month": "2024-01", "as_of": "2024-02-03"}]
    out = pl.resolve_training({}, events, run_day="2026-12-08")
    assert out == {
        "batch": "2024-01",
        "as_of": "2024-02-03",
        "trigger": "asset:validated-batch",
        "seed": 42,
    }
    no_as_of = pl.resolve_training({}, [{"month": "2024-01", "as_of": None}], run_day="2026-12-08")
    assert no_as_of["as_of"] == "2026-12-08"


def test_resolve_training_from_monitoring_conf_and_by_hand() -> None:
    conf = {"batch": "2024-02", "reason": "drift+performance", "as_of": "2024-03-02", "seed": None}
    out = pl.resolve_training(conf, [], run_day="2026-12-08")
    assert out == {
        "batch": "2024-02",
        "as_of": "2024-03-02",
        "trigger": "drift+performance",
        "seed": 42,
    }
    manual = pl.resolve_training({"batch": "2023-12", "seed": "7"}, [], run_day="2026-12-08")
    assert (manual["trigger"], manual["seed"], manual["as_of"]) == ("manual", 7, "2026-12-08")
    with pytest.raises(pl.ParameterError, match="batch is empty"):
        pl.resolve_training({}, [], run_day="2026-12-08")
    with pytest.raises(pl.ParameterError, match="seed"):
        pl.resolve_training({"batch": "2023-12", "seed": "x"}, [], run_day="2026-12-08")


def _decision(decision: str, reasons: list[str]) -> dict[str, Any]:
    return {
        "batch": "2024-01",
        "decision": decision,
        "reasons": reasons,
        "champion_version": "1",
        "as_of": "2024-02-03",
        "trigger": "asset:validated-batch",
        "drift": {"met": False, "reason": "missing"},
        "performance": {"met": False, "reason": "not_degraded"},
        "cooldown": {"met": False, "run_id": None},
        "warnings": [],
        "record_key": "decisions/2024-01/20261208T120000Z.json",
    }


@pytest.mark.parametrize(
    ("decision", "reasons", "branch"),
    [
        ("skip", ["no_condition"], "skip_and_log"),
        ("skip", ["cooldown"], "skip_and_log"),
        ("retrain", ["drift"], "temporal_split"),
        ("retrain", ["no_champion"], "temporal_split"),
    ],
)
def test_decision_branch(decision: str, reasons: list[str], branch: str) -> None:
    assert pl.decision_branch(_decision(decision, reasons))[0] == branch


def test_decision_branch_refuses_unknown() -> None:
    with pytest.raises(pl.DocumentError, match="unknown decision 'maybe'"):
        pl.decision_branch(_decision("maybe", []))
    with pytest.raises(pl.DocumentError, match="decide_retrain: no result"):
        pl.decision_branch(None)


def test_split_run_id() -> None:
    plan = {"batch": "2023-12", "run_id": RUN_ID, "months": {}, "champion_version": None}
    assert pl.split_run_id(plan) == RUN_ID
    with pytest.raises(pl.DocumentError, match="temporal_split: run id"):
        pl.split_run_id({"run_id": "abc"})


def _register(version: str | None, passed: bool) -> dict[str, Any]:
    return {
        "batch": "2024-02",
        "run_id": RUN_ID,
        "registered_version": version,
        "champion_version": "1",
        "gate": {"passed": passed, "verdict": "pass" if passed else "reject", "reasons": []},
    }


def test_promotion_branch_and_payload() -> None:
    assert pl.promotion_branch(_register("3", True)) == ("trigger_promotion", 3)
    assert pl.promotion_branch(_register(None, False)) == ("no_promotion", None)
    with pytest.raises(pl.DocumentError, match="register_challenger"):
        pl.promotion_branch(_register("v3", True))
    assert pl.promotion_payload(3) == {"version": 3}


def test_abort_target() -> None:
    split = {"run_id": RUN_ID}
    assert (
        pl.abort_target({"train_lightgbm": "failed", "quality_gate": "upstream_failed"}, split)
        == RUN_ID
    )
    assert pl.abort_target({"check_split": "upstream_failed"}, None) is None  # no run opened
    assert pl.abort_target({"train_lightgbm": "success", "x": "skipped"}, split) is None
    assert pl.abort_target({}, None) is None


# --------------------------------------------------------------------------- monitoring
def test_resolve_monitoring() -> None:
    assert pl.resolve_monitoring({}, [], run_day="2026-12-08") == {
        "date": "2026-12-08",
        "as_of": "2026-12-08",
    }
    event = [{"month": "2024-01", "as_of": "2024-02-03"}]
    assert pl.resolve_monitoring({}, event, run_day="2026-12-08") == {
        "date": "2024-02-03",
        "as_of": "2024-02-03",
    }
    explicit = pl.resolve_monitoring({"date": "2024-01-08", "as_of": ""}, [], run_day="2026-12-08")
    assert explicit == {"date": "2024-01-08", "as_of": "2026-12-08"}
    with pytest.raises(pl.ParameterError, match="date"):
        pl.resolve_monitoring({"date": "2024-01-32"}, [], run_day="2026-12-08")


def _plan(performance_month: str | None, newest: str | None = "2024-01") -> dict[str, Any]:
    return {
        "date": "2024-01-08",
        "champion_version": "1",
        "newest_batch": newest,
        "performance_month": performance_month,
        "drift_report_exists": False,
    }


def test_plan_branches() -> None:
    assert pl.plan_branches(_plan("2024-01"))[0] == ["drift", "service_health", "performance"]
    assert pl.plan_branches(_plan(None))[0] == ["drift", "service_health"]
    with pytest.raises(pl.ParameterError, match="performance_month"):
        pl.plan_branches(_plan("2024/01"))
    with pytest.raises(pl.DocumentError, match="plan: result document lacks"):
        pl.plan_branches({"date": "2024-01-08"})


def _drift(status: str, significant: bool) -> dict[str, Any]:
    return {
        "date": "2024-01-08",
        "status": status,
        "significant_drift": significant,
        "champion_version": "1",
        "window": {"rows": 0},
        "features": [],
        "persistent_features": ["trip_distance"] if significant else [],
    }


def _performance(status: str, condition: bool) -> dict[str, Any]:
    return {
        "month": "2024-01",
        "status": status,
        "champion_version": "1",
        "champion_mae": 3.1,
        "reference_mae": 2.67,
        "ratio": 3.1 / 2.67,
        "performance_condition": condition,
        "online": {"mae": None, "matched": 0},
    }


@pytest.mark.parametrize(
    ("drift", "performance", "branch", "reason"),
    [
        (_drift("insufficient_data", False), None, "no_trigger", None),
        (_drift("ok", False), _performance("no_predictions", False), "no_trigger", None),
        (_drift("ok", True), None, "trigger_training", "drift"),
        (_drift("insufficient_data", True), None, "no_trigger", None),
        (
            _drift("no_reference", False),
            _performance("ok", True),
            "trigger_training",
            "performance",
        ),
        (
            _drift("ok", True),
            _performance("no_predictions", True),
            "trigger_training",
            "drift+performance",
        ),
        (_drift("ok", False), _performance("no_labels", True), "no_trigger", None),
        (_drift("no_champion", False), _performance("no_champion", False), "no_trigger", None),
    ],
)
def test_trigger_decision(
    drift: dict[str, Any], performance: dict[str, Any] | None, branch: str, reason: str | None
) -> None:
    plan = _plan("2024-01" if performance else None)
    got, payload = pl.trigger_decision(plan, drift, performance, as_of="2024-02-03")
    assert got == branch
    if branch == "trigger_training":
        assert payload == {"batch": "2024-01", "reason": reason, "as_of": "2024-02-03"}
    else:
        assert "reason" in payload


def test_trigger_decision_without_batch_and_with_bad_documents() -> None:
    got, payload = pl.trigger_decision(
        _plan(None, newest=None), _drift("ok", True), None, as_of="2024-02-03"
    )
    assert got == "no_trigger"
    assert "no batch" in payload["reason"]
    with pytest.raises(pl.DocumentError, match="drift: no result"):
        pl.trigger_decision(_plan(None), None, None, as_of="2024-02-03")
    with pytest.raises(pl.DocumentError, match="performance: result document lacks"):
        pl.trigger_decision(_plan("2024-01"), _drift("ok", False), {}, as_of="2024-02-03")


# --------------------------------------------------------------------------- promotion
def test_resolve_promotion() -> None:
    assert pl.resolve_promotion({"version": "3", "mode": ""}) == {"version": 3, "mode": "auto"}
    assert pl.resolve_promotion({"version": 2, "mode": "manual"}) == {
        "version": 2,
        "mode": "manual",
    }
    with pytest.raises(pl.ParameterError, match="version"):
        pl.resolve_promotion({"version": None})
    with pytest.raises(pl.ParameterError, match="mode"):
        pl.resolve_promotion({"version": 1, "mode": "fast"})


def test_open_branch() -> None:
    deployed = {"status": "already_deployed", "version": 1, "previous_version": 1}
    assert pl.open_branch(deployed, 1) == ("already_deployed", None)
    opened = {"status": "opened", "version": 3, "pr": 41, "branch": "promote/model-v3"}
    assert pl.open_branch(opened, 3) == ("wait_merge", 41)
    with pytest.raises(pl.DocumentError, match="for version 3"):
        pl.open_branch(opened, 4)
    with pytest.raises(pl.DocumentError, match="pr"):
        pl.open_branch({**opened, "pr": None}, 3)
    with pytest.raises(pl.DocumentError, match="unexpected status 'error'"):
        pl.open_branch({"status": "error", "version": 3}, 3)


def test_merge_branch_and_not_merged() -> None:
    merged = {"merged": True, "merged_at": "2026-12-08T12:00:00Z", "merged_by": "app[bot]"}
    assert pl.merge_branch(merged) == ("wait_rollout", {"merged_at": "2026-12-08T12:00:00Z"})
    assert pl.merge_branch({"merged": False, "reason": "closed"}) == (
        "not_merged",
        {"reason": "closed"},
    )
    with pytest.raises(pl.DocumentError, match="merged_at"):
        pl.merge_branch({"merged": True, "merged_at": None})
    with pytest.raises(pl.DocumentError, match="true or false"):
        pl.merge_branch({"merged": "yes"})
    assert pl.not_merged_fails("checks_failed") is True
    assert pl.not_merged_fails("closed") is False
    assert pl.not_merged_fails(None) is True


@pytest.mark.parametrize(
    ("state", "doc", "branch"),
    [
        ("success", {"result": "healthy", "steps": []}, "finalize"),
        ("success", {"result": "aborted", "message": "AnalysisRunFailed"}, "revert"),
        ("failed", None, "revert"),
        ("skipped", None, None),
        ("upstream_failed", None, None),
    ],
)
def test_rollout_branch(state: str, doc: dict[str, Any] | None, branch: str | None) -> None:
    assert pl.rollout_branch(state, doc) == branch


def test_rollout_branch_bad_document() -> None:
    with pytest.raises(pl.DocumentError, match="unexpected result 'timeout'"):
        pl.rollout_branch("success", {"result": "timeout"})
    with pytest.raises(pl.DocumentError, match="wait_rollout: no result"):
        pl.rollout_branch("success", None)


# --------------------------------------------------------------------------- D44 switch
@pytest.mark.parametrize(
    ("environ", "enabled"),
    [
        ({}, True),
        ({"MLOPS_DAG_TIME_SCHEDULES": ""}, True),
        ({"MLOPS_DAG_TIME_SCHEDULES": "on"}, True),
        ({"MLOPS_DAG_TIME_SCHEDULES": " OFF "}, False),
        ({"MLOPS_DAG_TIME_SCHEDULES": "off"}, False),
    ],
)
def test_time_schedules_enabled(environ: dict[str, str], enabled: bool) -> None:
    assert pl.time_schedules_enabled(environ) is enabled


def test_time_schedules_refuses_other_values() -> None:
    with pytest.raises(pl.ParameterError, match="MLOPS_DAG_TIME_SCHEDULES must be one of on, off"):
        pl.time_schedules_enabled({"MLOPS_DAG_TIME_SCHEDULES": "no"})
