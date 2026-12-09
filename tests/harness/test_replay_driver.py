"""The replay driver against fakes of the model API, Airflow and the object store (offline)."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pandas as pd
import pytest

from harness.__main__ import main as harness_main
from harness.replay import trips as tripmod
from harness.replay.clients import (
    AirflowClient,
    ModelApiClient,
    ObjectStoreClient,
    Redactor,
    ReplayError,
)
from harness.replay.driver import ReplayDriver, ReplayOptions, dag_run, plan_steps
from harness.replay.watch import Runtime, RunWatcher
from mlops_framework.common.config import DataContract, ServingConfig
from mlops_framework.promotion.http import HttpResponse, TransportError
from synth import make_raw_batch

PASSWORD = "Air-flow-s3cr3t-pw"
ACCESS = "replay-access-key-id"
SECRET = "replay-secret-key-value"
TOKEN = "jwt-token-abcdef"


# --------------------------------------------------------------------------- fakes
class FakeApi:
    """``POST /v1/predict``: refuses trips without a positive distance (as the API does)."""

    def __init__(self, events: list[tuple[str, Any]]) -> None:
        self.events = events
        self.calls: list[tuple[str, list[dict[str, Any]]]] = []
        self.accepted: list[tuple[str, dict[str, Any], str]] = []
        self.version: Callable[[], str] = lambda: "1"
        self.fail_on_live_call: int | None = None
        self.live_calls = 0
        self.lock = threading.Lock()

    def request(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str],
        json_body: Any = None,
        params: Any = None,
        timeout: float,
    ) -> HttpResponse:
        assert method == "POST"
        assert urlsplit(url).path == "/v1/predict"
        assert timeout > 0
        tc = headers["X-Traffic-Class"]
        trips = json_body["trips"]
        with self.lock:
            self.calls.append((tc, trips))
            if tc == "live":
                self.live_calls += 1
                self.events.append(("predict", trips[0]["pickup_datetime"][:10]))
                if self.fail_on_live_call == self.live_calls:
                    return HttpResponse(500, {}, {"detail": "internal server error"})
            errors = [
                {"loc": ["body", "trips", i, "trip_distance"], "msg": "x", "type": "greater_than"}
                for i, t in enumerate(trips)
                if t["trip_distance"] is None or t["trip_distance"] <= 0
            ]
            if errors:
                return HttpResponse(422, {}, {"detail": errors})
            version = self.version()
            self.accepted += [(tc, t, version) for t in trips]
        body = {
            "predictions": [{"duration_min": 10.0, "clipped": False} for _ in trips],
            "model": {"name": "nyc-green-duration", "version": version},
            "request_id": "r",
        }
        return HttpResponse(200, {}, body)

    def live_by_date(self) -> Counter[str]:
        return Counter(t["pickup_datetime"][:10] for tc, t, _ in self.accepted if tc == "live")


@dataclass
class Plan:
    """What a fake run does: polls until final, final state, tasks, results, triggered runs."""

    polls: int = 2
    state: str = "success"
    tasks: dict[str, str] = field(default_factory=dict)
    results: dict[str, Any] = field(default_factory=dict)
    triggers: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    rollout: bool = False


class FakeAirflow:
    """Airflow REST API with runs that finish after some polls and trigger other runs."""

    def __init__(self, api: FakeApi, events: list[tuple[str, Any]]) -> None:
        self.api, self.events = api, events
        self.runs: dict[str, dict[str, Any]] = {}
        self.plans: dict[str, Plan] = {}
        self.tick = 0
        self.retrain_dates: set[str] = set()
        self.training_state = "success"
        self.promotion: Callable[[dict[str, Any]], Plan] = lambda conf: Plan(
            polls=4,
            tasks={
                "open_pull_request": "success",
                "wait_merge": "success",
                "wait_rollout": "success",
                "finalize": "success",
            },
            rollout=True,
        )
        self.drift_offset = 0
        self.paused: set[str] = set()
        self.logins = 0

    # -- behaviour of the DAGs
    def plan(self, dag: str, conf: dict[str, Any]) -> Plan:
        if dag == "monitoring":
            day = date.fromisoformat(conf["date"])
            live = self.api.live_by_date()
            rows = sum(live[(day - timedelta(days=k)).isoformat()] for k in range(1, 8))
            drift = {
                "date": conf["date"],
                "status": "ok",
                "significant_drift": False,
                "window": {"rows": rows + self.drift_offset},
                "features": [{"name": "trip_distance", "score": 0.01}],
                "drifted_features": [],
            }
            trigger = conf["date"] in self.retrain_dates
            tasks = {
                "resolve_date": "success",
                "plan": "success",
                "drift": "success",
                "decide_trigger": "success",
                "trigger_training" if trigger else "no_trigger": "success",
            }
            triggers = (
                [("training", {"batch": "2024-01", "reason": "drift", "as_of": conf["date"]})]
                if trigger
                else []
            )
            return Plan(tasks=tasks, results={"drift": drift}, triggers=triggers)
        if dag == "training":
            if conf.get("reason") != "drift":
                return Plan(tasks={"decide_retrain": "success", "skip_and_log": "success"})
            state = self.training_state
            tasks = {
                "decide_retrain": "success",
                "temporal_split": "success",
                "quality_gate": "success",
                "register_challenger": state,
                "trigger_promotion": "success" if state == "success" else "upstream_failed",
            }
            return Plan(
                polls=3,
                state=state,
                tasks=tasks,
                results={
                    "quality_gate": {"passed": True},
                    **(
                        {"register_challenger": {"registered_version": "2"}}
                        if state == "success"
                        else {}
                    ),
                },
                triggers=[("promotion", {"version": "2"})] if state == "success" else [],
            )
        if dag == "promotion":
            return self.promotion(conf)
        if dag == "ingestion":
            return Plan(
                tasks={"ingest_raw": "success", "publish_asset": "success"},
                triggers=[
                    ("training", {"batch": conf["month"]}),
                    ("monitoring", {"date": conf["as_of"], "as_of": conf["as_of"]}),
                ],
            )
        raise AssertionError(dag)

    def create(self, dag: str, run_id: str, conf: dict[str, Any], run_type: str) -> dict:
        run = {
            "dag_run_id": run_id,
            "dag_id": dag,
            "conf": conf,
            "state": "queued",
            "run_type": run_type,
            "run_after": datetime.now(UTC).isoformat(),
            "start_date": None,
            "end_date": None,
            "created": self.tick,
        }
        self.runs[run_id] = run
        self.plans[run_id] = self.plan(dag, conf)
        self.events.append(("trigger", dag, conf))
        return run

    def advance(self) -> None:
        self.tick += 1
        for run_id, run in list(self.runs.items()):
            if run["state"] in ("success", "failed"):
                continue
            plan = self.plans[run_id]
            if run["state"] == "queued":
                run["state"], run["start_date"] = "running", datetime.now(UTC).isoformat()
            elif self.tick >= run["created"] + plan.polls:
                run["state"], run["end_date"] = plan.state, datetime.now(UTC).isoformat()
                for i, (dag, conf) in enumerate(plan.triggers):
                    self.create(dag, f"{run_id}__child{i}_{dag}", conf, "manual")

    def tasks(self, run_id: str) -> list[dict[str, Any]]:
        run, plan = self.runs[run_id], self.plans[run_id]
        if run["state"] in ("success", "failed"):
            return [
                {"task_id": t, "state": s, "duration": 1.0, "start_date": run["start_date"]}
                for t, s in plan.tasks.items()
            ]
        if run["state"] == "running" and plan.rollout:
            return [{"task_id": "wait_rollout", "state": "running"}]
        return []

    # -- transport
    def request(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str],
        json_body: Any = None,
        params: Mapping[str, Any] | None = None,
        timeout: float,
    ) -> HttpResponse:
        path = urlsplit(url).path
        if path == "/auth/token":
            self.logins += 1
            if json_body != {"username": "admin", "password": PASSWORD}:
                return HttpResponse(401, {}, {"detail": "bad login"})
            return HttpResponse(201, {}, {"access_token": TOKEN})
        assert headers["Authorization"] == f"Bearer {TOKEN}"
        self.advance()
        parts = path.split("/")[4:]  # after /api/v2/dags
        dag = parts[0]
        if len(parts) == 1:
            return HttpResponse(200, {}, {"dag_id": dag, "is_paused": dag in self.paused})
        if len(parts) == 2 and method == "POST":
            run_id = json_body["dag_run_id"]
            assert json_body["logical_date"] is None
            if run_id in self.runs:
                return HttpResponse(409, {}, {"detail": "exists"})
            return HttpResponse(
                200, {}, self.public(self.create(dag, run_id, json_body["conf"], "manual"))
            )
        if len(parts) == 2:
            runs = [r for r in self.runs.values() if r["dag_id"] == dag]
            if params and params.get("state"):
                runs = [r for r in runs if r["state"] in params["state"]]
            if params and params.get("run_after_gte"):
                border = datetime.fromisoformat(params["run_after_gte"])
                runs = [r for r in runs if datetime.fromisoformat(r["run_after"]) >= border]
            return HttpResponse(200, {}, {"dag_runs": [self.public(r) for r in runs]})
        run_id = parts[2]
        if run_id not in self.runs:
            return HttpResponse(404, {}, {"detail": "not found"})
        if len(parts) == 3:
            return HttpResponse(200, {}, self.public(self.runs[run_id]))
        if len(parts) == 4:
            return HttpResponse(200, {}, {"task_instances": self.tasks(run_id)})
        task = parts[4]
        value = self.plans[run_id].results.get(task)
        if value is None or self.runs[run_id]["state"] not in ("success", "failed"):
            return HttpResponse(404, {}, {"detail": "no xcom"})
        return HttpResponse(200, {}, {"key": "return_value", "value": value})

    @staticmethod
    def public(run: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in run.items() if k != "created"}

    def triggered(self, dag: str) -> list[dict[str, Any]]:
        return [r["conf"] for r in self.runs.values() if r["dag_id"] == dag]


class FakeS3:
    def __init__(self, events: list[tuple[str, Any]]) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}
        self.events = events

    def head_object(self, **kwargs: Any) -> dict[str, Any]:
        key = (kwargs["Bucket"], kwargs["Key"])
        if key not in self.objects:
            error = Exception("Not Found")
            error.response = {"Error": {"Code": "404"}}  # type: ignore[attr-defined]
            raise error
        return {"ContentLength": len(self.objects[key]), "Metadata": {}}

    def upload_file(self, Filename: str, Bucket: str, Key: str, ExtraArgs: dict) -> None:
        self.objects[(Bucket, Key)] = Path(Filename).read_bytes()
        self.events.append(("upload", Key))


@dataclass
class World:
    events: list[tuple[str, Any]]
    api: FakeApi
    airflow: FakeAirflow
    s3: FakeS3
    mirror: Path


@pytest.fixture
def world(tmp_path: Path) -> World:
    mirror = tmp_path / "mirror"
    for i, month in enumerate(("2023-12", "2024-01", "2024-02")):
        raw = make_raw_batch(month, n=400, seed=30 + i, outside_month_share=0.02)
        path = mirror / tripmod.trip_key(month)
        path.parent.mkdir(parents=True, exist_ok=True)
        raw.to_parquet(path, index=False)
    events: list[tuple[str, Any]] = []
    api = FakeApi(events)
    return World(events, api, FakeAirflow(api, events), FakeS3(events), mirror)


def _sleep(seconds: float) -> None:
    time.sleep(min(seconds, 0.002))


def make_driver(
    world: World,
    tmp_path: Path,
    contract: DataContract,
    serving_config: ServingConfig,
    **overrides: Any,
) -> ReplayDriver:
    options = ReplayOptions(
        months=overrides.pop("months", ["2024-01", "2024-02"]),
        mirror=world.mirror,
        out=overrides.pop("out", tmp_path / "out"),
        days=overrides.pop("days", (1, 2)),
        trips_per_request=overrides.pop("trips_per_request", 4),
        poll_s=0.001,
        settle_s=0.001,
        asset_wait_s=5,
        run_limit_s=30,
        wait_limit_s=30,
        background_rate=overrides.pop("background_rate", 400.0),
        **overrides,
    )
    redact = Redactor()
    return ReplayDriver(
        options,
        api=ModelApiClient("http://api", transport=world.api, sleep=_sleep),
        airflow=AirflowClient(
            "http://airflow",
            "admin",
            PASSWORD,
            transport=world.airflow,
            sleep=_sleep,
            redact=redact,
        ),
        store=ObjectStoreClient("http://s3", ACCESS, SECRET, client=world.s3, redact=redact),
        contract=contract,
        limits=serving_config.request,
        runtime=Runtime(sleep=_sleep),
        redact=redact,
        lineage={"framework_version": "test", "git_commit": "abc"},
    )


def _read(out: Path, name: str) -> Any:
    return json.loads((out / name).read_text(encoding="utf-8"))


def _live_trips(world: World) -> list[str]:
    return [json.dumps(t, sort_keys=True) for tc, t, _ in world.api.accepted if tc == "live"]


# --------------------------------------------------------------------------- tests
def test_plan_order_for_two_months(tmp_path: Path) -> None:
    options = ReplayOptions(
        months=["2024-01", "2024-02"], mirror=tmp_path, out=tmp_path, days=(28, 31)
    )
    ids = [s.id for s in plan_steps(options)]
    assert ids[:10] == [
        "2024-01/28/send",
        "2024-01/28/monitor",
        "2024-01/29/send",
        "2024-01/29/monitor",
        "2024-01/30/send",
        "2024-01/30/monitor",
        "2024-01/31/send",
        "2024-01/31/monitor",
        "2024-01/publish",
        "2024-01/ingest",
    ]
    assert ids[10:] == [  # February 2024 has 29 days
        "2024-02/28/send",
        "2024-02/28/monitor",
        "2024-02/29/send",
        "2024-02/29/monitor",
        "2024-02/publish",
        "2024-02/ingest",
    ]


def test_two_months_in_order(world: World, tmp_path: Path, contract, serving_config) -> None:
    driver = make_driver(world, tmp_path, contract, serving_config)
    summary = driver.run()
    kinds = []
    for event in world.events:
        if event[0] == "predict":
            kind = f"send {event[1]}"
        elif event[0] == "trigger" and event[1] in ("monitoring", "ingestion"):
            kind = f"{event[1]} {event[2].get('date') or event[2].get('month')}"
        elif event[0] == "upload":
            kind = f"upload {event[1]}"
        else:
            continue
        if not kinds or kinds[-1] != kind:
            kinds.append(kind)
    assert kinds == [
        "send 2024-01-01",
        "monitoring 2024-01-02",
        "send 2024-01-02",
        "monitoring 2024-01-03",
        "upload trip-data/green_tripdata_2024-01.parquet",
        "ingestion 2024-01",
        "monitoring 2024-02-01",  # started by the asset event
        "send 2024-02-01",
        "monitoring 2024-02-02",
        "send 2024-02-02",
        "monitoring 2024-02-03",
        "upload trip-data/green_tripdata_2024-02.parquet",
        "ingestion 2024-02",
        "monitoring 2024-03-01",
    ]
    ingestion = world.airflow.triggered("ingestion")
    assert ingestion[0] == {
        "month": "2024-01",
        "source": "http://seaweedfs.mlops-core.svc.cluster.local:8333/tlc-mirror",
        "as_of": "2024-02-01",
        "pointer": "publish",
    }
    assert ingestion[1]["as_of"] == "2024-03-01"
    own = [
        c
        for c in world.airflow.triggered("monitoring")
        if c["date"] in ("2024-01-02", "2024-01-03")
    ]
    assert own == [
        {"date": "2024-01-02", "as_of": "2024-01-02"},
        {"date": "2024-01-03", "as_of": "2024-01-03"},
    ]
    uploaded = world.s3.objects[("tlc-mirror", "trip-data/green_tripdata_2024-01.parquet")]
    assert uploaded == (world.mirror / tripmod.trip_key("2024-01")).read_bytes()
    assert summary["finished"] is True
    assert summary["steps_done"] == 12
    assert summary["dag_runs"]["monitoring:success"] == 6
    assert summary["dag_runs"]["training:success"] == 2  # asset runs, decision skip
    assert summary["retraining_decisions"] == {"skip": 2}
    out = tmp_path / "out"
    for name in ("timeline", "days", "dag_runs"):
        assert (out / f"{name}.json").is_file()
        assert (out / f"{name}.csv").is_file()
    days = _read(out, "days.json")
    assert days["options"]["months"] == ["2024-01", "2024-02"]
    assert days["git_commit"] == "abc"
    assert [d["date"] for d in days["days"]] == [
        "2024-01-01",
        "2024-01-02",
        "2024-02-01",
        "2024-02-02",
    ]
    assert all(d["counts_match"] for d in days["days"])
    assert summary["serving_version_by_day"]["2024-01-01"] == "1"


def test_day_filter_and_refused_trips(
    world: World, tmp_path: Path, contract, serving_config
) -> None:
    driver = make_driver(world, tmp_path, contract, serving_config, months=["2024-01"])
    driver.run()
    raw = pd.read_parquet(world.mirror / tripmod.trip_key("2024-01"))
    pickup = raw["lpep_pickup_datetime"]
    expected = raw.loc[pickup.dt.date == date(2024, 1, 1)].sort_values(
        "lpep_pickup_datetime", kind="mergesort"
    )
    sent = [
        t
        for tc, trips in world.api.calls
        if tc == "live"
        for t in trips
        if t["pickup_datetime"].startswith("2024-01-01")
    ]
    first_tries = []  # every trip once, in pick-up order (refused requests are re-sent)
    seen: set[str] = set()
    for trip in sent:
        key = json.dumps(trip, sort_keys=True)
        if key not in seen:
            seen.add(key)
            first_tries.append(trip)
    assert [t["pickup_datetime"] for t in first_tries] == [
        ts.isoformat() for ts in expected["lpep_pickup_datetime"]
    ]
    row = _read(tmp_path / "out", "days.json")["days"][0]
    refused = int((expected["trip_distance"] <= 0).sum())
    assert refused > 0
    assert row["trips"] == len(expected)
    assert row["refused"] == refused
    assert row["accepted"] == len(expected) - refused
    assert row["refused_reasons"] == {"trip_distance:greater_than": refused}
    assert (
        row["outside_month_in_file"]
        == int(((pickup < "2024-01-01") | (pickup >= "2024-02-01")).sum())
        > 0
    )


def test_scenario_month_uses_shifted_file(
    world: World, tmp_path: Path, contract, serving_config
) -> None:
    driver = make_driver(
        world, tmp_path, contract, serving_config, scenario="S1", scenario_month="2024-02"
    )
    summary = driver.run()
    original = pd.read_parquet(world.mirror / tripmod.trip_key("2024-02"))
    key = ("tlc-mirror", tripmod.trip_key("2024-02"))
    shifted_path = tmp_path / "out" / "files" / "green_tripdata_2024-02.parquet"
    assert world.s3.objects[key] == shifted_path.read_bytes()
    shifted = pd.read_parquet(shifted_path)
    assert shifted["trip_distance"].tolist() == pytest.approx(
        (original["trip_distance"] * 1.2).tolist()
    )
    feb = [
        t
        for tc, t, _ in world.api.accepted
        if tc == "live" and t["pickup_datetime"].startswith("2024-02-01")
    ]
    jan = original.loc[original["lpep_pickup_datetime"].dt.date == date(2024, 2, 1)]
    assert sorted(t["trip_distance"] for t in feb) == pytest.approx(
        sorted(d * 1.2 for d in jan["trip_distance"] if d > 0)
    )
    pointers = [c["pointer"] for c in world.airflow.triggered("ingestion")]
    assert pointers == ["publish", "skip"]
    assert summary["scenario"]["id"] == "S1_covariate_distance_x1.2"
    assert summary["scenario"]["applied"]["level"] == "raw records"


def test_resampling_scenario_is_refused(
    world: World, tmp_path: Path, contract, serving_config
) -> None:
    driver = make_driver(
        world, tmp_path, contract, serving_config, scenario="S2", scenario_month="2024-01"
    )
    with pytest.raises(ReplayError, match="exact duplicate records"):
        driver.run()
    assert world.api.calls == []


def test_concept_scenario_moves_dropoff_only(world: World, contract) -> None:
    raw = pd.read_parquet(world.mirror / tripmod.trip_key("2024-01"))
    spec = tripmod.resolve_scenario("S4")
    shifted, info = tripmod.apply_scenario(raw, "2024-01", spec, contract)
    changed = shifted["lpep_dropoff_datetime"] != raw["lpep_dropoff_datetime"]
    assert info["shifted_trips"] >= changed.sum() > 0
    before = raw.loc[changed, "lpep_dropoff_datetime"] - raw.loc[changed, "lpep_pickup_datetime"]
    after = (
        shifted.loc[changed, "lpep_dropoff_datetime"] - shifted.loc[changed, "lpep_pickup_datetime"]
    )
    ratio = after.dt.total_seconds() / before.dt.total_seconds()
    assert ratio.to_numpy() == pytest.approx(1.25, rel=1e-4)
    rest = [c for c in raw.columns if c != "lpep_dropoff_datetime"]
    pd.testing.assert_frame_equal(shifted[rest], raw[rest])


def test_waits_for_triggered_runs(world: World, tmp_path: Path, contract, serving_config) -> None:
    world.airflow.retrain_dates = {"2024-01-02"}
    driver = make_driver(world, tmp_path, contract, serving_config, months=["2024-01"])
    summary = driver.run()
    day = _read(tmp_path / "out", "days.json")["days"][0]
    assert day["trigger"] == "training"
    dags = sorted(r.split("/")[0] for r in day["runs_in_period"])
    assert dags == ["promotion", "training"]
    assert summary["promotions_done"] == 1
    assert summary["retraining_decisions"]["retrain"] == 1
    # the next day's requests came only after the promotion had ended
    order = [e for e in world.events if e[0] in ("predict", "trigger")]
    promo = next(i for i, e in enumerate(order) if e[0] == "trigger" and e[1] == "promotion")
    day2 = next(i for i, e in enumerate(order) if e == ("predict", "2024-01-02"))
    assert promo < day2
    runs = _read(tmp_path / "out", "dag_runs.json")["dag_runs"]
    training = next(
        r for r in runs if r["dag_id"] == "training" and r["conf"].get("reason") == "drift"
    )
    assert training["results"]["quality_gate"] == {"passed": True}
    assert training["tasks"]["register_challenger"]["state"] == "success"
    drift_runs = [t for t in summary["trainings"] if (t["conf"] or {}).get("reason") == "drift"]
    assert [t["registered"] for t in drift_runs] == [True]


def test_failed_training_stops_and_resume_never_resends(
    world: World, tmp_path: Path, contract, serving_config
) -> None:
    world.airflow.retrain_dates = {"2024-01-02"}
    world.airflow.training_state = "failed"
    driver = make_driver(world, tmp_path, contract, serving_config, months=["2024-01"])
    with pytest.raises(ReplayError, match="of training failed"):
        driver.run()
    state = _read(tmp_path / "out", "state.json")
    assert state["done"] == ["2024-01/01/send"]
    assert state["pending"] is None
    summary = _read(tmp_path / "out", "summary.json")
    assert summary["finished"] is False
    assert "training failed" in summary["stopped"]
    sent_before = len(_live_trips(world))

    world.airflow.training_state = "success"
    resumed = make_driver(
        world, tmp_path, contract, serving_config, months=["2024-01"], resume=True
    )
    summary = resumed.run()
    assert summary["finished"] is True
    live = _live_trips(world)
    assert len(live) == len(set(live))  # no trip of a day was sent twice
    day1 = [t for t in live if '"2024-01-01' in t]
    assert len(day1) == sent_before
    assert len(world.airflow.triggered("monitoring")) >= 3  # 01-02 again after the resume


def test_server_error_stops_and_resume_continues(
    world: World, tmp_path: Path, contract, serving_config
) -> None:
    world.api.fail_on_live_call = 3
    driver = make_driver(world, tmp_path, contract, serving_config, months=["2024-01"])
    with pytest.raises(ReplayError, match="HTTP 500"):
        driver.run()
    state = _read(tmp_path / "out", "state.json")
    assert state["done"] == []
    assert state["current"]["next"] > 0
    world.api.fail_on_live_call = None
    resumed = make_driver(
        world, tmp_path, contract, serving_config, months=["2024-01"], resume=True
    )
    resumed.run()
    live = _live_trips(world)
    assert len(live) == len(set(live))
    row = _read(tmp_path / "out", "days.json")["days"][0]
    assert row["accepted"] + row["refused"] == row["trips"]
    assert row["accepted"] == len([t for t in live if '"2024-01-01' in t])


def test_resume_refuses_other_options_and_new_run_refuses_existing_folder(
    world: World, tmp_path: Path, contract, serving_config
) -> None:
    make_driver(world, tmp_path, contract, serving_config, months=["2024-01"], days=(1, 1)).run()
    with pytest.raises(ReplayError, match="output folder exists"):
        make_driver(
            world, tmp_path, contract, serving_config, months=["2024-01"], days=(1, 1)
        ).run()
    with pytest.raises(ReplayError, match="other replay options"):
        make_driver(
            world, tmp_path, contract, serving_config, months=["2024-01"], days=(1, 2), resume=True
        ).run()


def test_expected_rollback_goes_on(world: World, tmp_path: Path, contract, serving_config) -> None:
    world.airflow.retrain_dates = {"2024-01-02"}
    world.airflow.promotion = lambda conf: Plan(
        polls=4,
        state="failed",
        rollout=True,
        tasks={
            "open_pull_request": "success",
            "wait_merge": "success",
            "wait_rollout": "failed",
            "revert": "success",
            "release_failed": "failed",
        },
    )
    driver = make_driver(world, tmp_path, contract, serving_config, months=["2024-01"])
    summary = driver.run()
    assert summary["finished"] is True
    assert summary["rollbacks"] == 1
    runs = _read(tmp_path / "out", "dag_runs.json")["dag_runs"]
    promotion = next(r for r in runs if r["dag_id"] == "promotion")
    assert promotion["expected_rollback"] is True


def test_failed_promotion_without_revert_stops(
    world: World, tmp_path: Path, contract, serving_config
) -> None:
    world.airflow.retrain_dates = {"2024-01-02"}
    world.airflow.promotion = lambda conf: Plan(
        state="failed",
        tasks={"open_pull_request": "success", "wait_merge": "success", "not_merged": "failed"},
    )
    driver = make_driver(world, tmp_path, contract, serving_config, months=["2024-01"])
    with pytest.raises(ReplayError, match="of promotion failed"):
        driver.run()


def test_failed_monitoring_and_ingestion_stop(
    world: World, tmp_path: Path, contract, serving_config
) -> None:
    original = world.airflow.plan

    def broken(dag: str, conf: dict[str, Any]) -> Plan:
        plan = original(dag, conf)
        if dag == "monitoring":
            plan.state = "failed"
        return plan

    world.airflow.plan = broken  # type: ignore[method-assign]
    driver = make_driver(world, tmp_path, contract, serving_config, months=["2024-01"])
    with pytest.raises(ReplayError, match="of monitoring failed"):
        driver.run()


def test_background_load_follows_wait_rollout(
    world: World, tmp_path: Path, contract, serving_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The polls of the rollout last about 80 ms in all. Whether the background thread sends in
    # that time depends on the scheduler, so while it runs the sleep waits (bounded) for its
    # first request.
    def sleep_until_background_sent(seconds: float) -> None:
        time.sleep(min(seconds, 0.002))
        deadline = time.monotonic() + 30
        while (
            any(t.name == "replay-background" for t in threading.enumerate())
            and not any(tc == "warmup" for tc, _ in list(world.api.calls))
            and time.monotonic() < deadline
        ):
            time.sleep(0.001)

    monkeypatch.setitem(globals(), "_sleep", sleep_until_background_sent)
    world.airflow.retrain_dates = {"2024-01-02"}
    world.airflow.promotion = lambda conf: Plan(
        polls=40,
        rollout=True,
        tasks={
            "open_pull_request": "success",
            "wait_merge": "success",
            "wait_rollout": "success",
            "finalize": "success",
        },
    )
    driver = make_driver(world, tmp_path, contract, serving_config, months=["2024-01"])
    summary = driver.run()
    load = summary["background_load"]
    assert len(load) == 1
    assert load[0]["requests_sent"] > 0
    assert load[0]["requests_failed"] == 0
    warmup = [t for tc, t in world.api.calls if tc == "warmup"]
    assert len(warmup) == load[0]["requests_sent"]
    assert {t[0]["pickup_datetime"][:7] for t in warmup} == {"2023-12"}
    sent = load[0]["requests_sent"]
    time.sleep(0.05)
    assert len([1 for tc, _ in world.api.calls if tc == "warmup"]) == sent  # stopped
    assert not any(t.name == "replay-background" for t in threading.enumerate())


def test_two_versions_in_one_day_outside_rollout(
    world: World, tmp_path: Path, contract, serving_config
) -> None:
    versions = iter(["1", "2"] * 1000)
    world.api.version = lambda: next(versions)
    driver = make_driver(world, tmp_path, contract, serving_config, months=["2024-01"])
    with pytest.raises(ReplayError, match="outside a rollout"):
        driver.run()
    row = _read(tmp_path / "out", "days.json")["days"][0]
    assert set(row["versions"]) == {"1", "2"}
    assert row["versions_error"]


def test_count_mismatch_warns_or_stops(
    world: World, tmp_path: Path, contract, serving_config, caplog: pytest.LogCaptureFixture
) -> None:
    world.airflow.drift_offset = -3
    driver = make_driver(world, tmp_path, contract, serving_config, months=["2024-01"], days=(1, 1))
    with caplog.at_level(logging.WARNING, logger="harness.replay"):
        summary = driver.run()
    assert summary["count_mismatches"] == ["2024-01-01"]
    row = _read(tmp_path / "out", "days.json")["days"][0]
    assert row["window_rows_reported"] == row["window_rows_expected"] - 3
    assert "drift window" in caplog.text

    strict = make_driver(
        world,
        tmp_path,
        contract,
        serving_config,
        months=["2024-01"],
        days=(1, 1),
        out=tmp_path / "strict",
        strict_counts=True,
    )
    with pytest.raises(ReplayError, match="strict-counts"):
        strict.run()
    assert _read(tmp_path / "strict", "state.json")["done"] == ["2024-01/01/send"]


def test_window_count_reaches_into_the_previous_month(
    world: World, tmp_path: Path, contract, serving_config
) -> None:
    driver = make_driver(world, tmp_path, contract, serving_config, days=(1, 31))
    driver.run()
    days = {d["date"]: d for d in _read(tmp_path / "out", "days.json")["days"]}
    feb1 = days["2024-02-01"]
    assert feb1["window_dates_replayed"] == [
        "2024-01-26",
        "2024-01-27",
        "2024-01-28",
        "2024-01-29",
        "2024-01-30",
        "2024-01-31",
        "2024-02-01",
    ]
    assert feb1["window_rows_expected"] == sum(
        days[d]["accepted"] for d in feb1["window_dates_replayed"]
    )
    assert feb1["counts_match"] is True


def test_paused_dag_stops(world: World, tmp_path: Path, contract, serving_config) -> None:
    world.airflow.paused = {"monitoring"}
    driver = make_driver(world, tmp_path, contract, serving_config, months=["2024-01"])
    with pytest.raises(ReplayError, match="paused"):
        driver.run()


def test_no_secret_in_results_or_logs(
    world: World, tmp_path: Path, contract, serving_config, caplog: pytest.LogCaptureFixture
) -> None:
    world.airflow.retrain_dates = {"2024-01-02"}
    world.api.fail_on_live_call = 5
    driver = make_driver(world, tmp_path, contract, serving_config, months=["2024-01"])
    with caplog.at_level(logging.DEBUG), pytest.raises(ReplayError):
        driver.run()
    world.api.fail_on_live_call = None
    with caplog.at_level(logging.DEBUG):
        make_driver(
            world, tmp_path, contract, serving_config, months=["2024-01"], resume=True
        ).run()
    texts = [
        p.read_text(encoding="utf-8")
        for p in (tmp_path / "out").rglob("*")
        if p.is_file() and p.suffix in (".json", ".csv")
    ]
    texts.append(caplog.text)
    for secret in (PASSWORD, ACCESS, SECRET, TOKEN):
        assert all(secret not in text for text in texts)


def test_dag_run_waits_for_triggered_runs(world: World) -> None:
    world.airflow.retrain_dates = {"2024-01-05"}
    airflow = AirflowClient(
        "http://airflow", "admin", PASSWORD, transport=world.airflow, sleep=_sleep
    )
    watcher = RunWatcher(airflow, Runtime(sleep=_sleep), 0.001)
    result = dag_run(
        airflow,
        watcher,
        "monitoring",
        {"date": "2024-01-05"},
        wait=True,
        run_limit_s=30,
        wait_limit_s=30,
    )
    assert [r["dag_id"] for r in result["runs"]] == ["monitoring", "training", "promotion"]
    assert result["failures"] == []
    quick = dag_run(
        airflow,
        watcher,
        "monitoring",
        {"date": "2024-01-06"},
        wait=False,
        run_limit_s=30,
        wait_limit_s=30,
    )
    assert len(quick["runs"]) == 1
    assert quick["runs"][0]["state"] in ("queued", "running")


def test_cli_dag_run(
    world: World,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from mlops_framework.promotion import http

    env = tmp_path / ".env"
    env.write_text(f"AIRFLOW_ADMIN_USER=admin\nAIRFLOW_ADMIN_PASSWORD={PASSWORD}\n", "utf-8")
    monkeypatch.setattr(http, "RequestsTransport", lambda: world.airflow)
    monkeypatch.setattr("harness.replay.clients.RequestsTransport", lambda: world.airflow)
    code = harness_main(
        [
            "replay",
            "dag-run",
            "--dag",
            "promotion",
            "--conf",
            '{"version": 2}',
            "--wait",
            "--poll",
            "0.001",
            "--env-file",
            str(env),
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert json.loads(out)["runs"][0]["conf"] == {"version": 2}
    assert PASSWORD not in out
    assert (
        harness_main(
            ["replay", "dag-run", "--dag", "promotion", "--conf", "[1]", "--env-file", str(env)]
        )
        == 2
    )
    empty = tmp_path / "empty.env"
    empty.write_text("", "utf-8")
    assert harness_main(["replay", "dag-run", "--dag", "training", "--env-file", str(empty)]) == 1


def test_cli_run_options(tmp_path: Path) -> None:
    assert (
        harness_main(
            [
                "replay",
                "run",
                "--months",
                "2024-02",
                "2024-01",
                "--mirror",
                str(tmp_path),
                "--out",
                str(tmp_path / "o"),
            ]
        )
        == 2
    )
    assert (
        harness_main(
            ["replay", "run", "--months", "2024-01", "--mirror", str(tmp_path), "--resume"]
        )
        == 2
    )
    assert (
        harness_main(
            [
                "replay",
                "run",
                "--months",
                "2024-01",
                "--mirror",
                str(tmp_path),
                "--scenario",
                "S1",
                "--out",
                str(tmp_path / "o"),
            ]
        )
        == 2
    )


def test_airflow_client_renews_token_and_reports_without_secret() -> None:
    class Expiring:
        def __init__(self) -> None:
            self.calls = 0

        def request(self, method: str, url: str, **kwargs: Any) -> HttpResponse:
            self.calls += 1
            if url.endswith("/auth/token"):
                return HttpResponse(201, {}, {"access_token": TOKEN})
            if self.calls == 2:
                return HttpResponse(401, {}, {"detail": "expired"})
            if url.endswith("/broken"):
                return HttpResponse(400, {}, {"detail": f"bad {PASSWORD}"})
            raise TransportError("connection refused")

    client = AirflowClient("http://a", "admin", PASSWORD, transport=Expiring(), sleep=_sleep)
    with pytest.raises(ReplayError) as info:
        client.call("GET", "/x")
    assert "connection refused" in str(info.value)
    with pytest.raises(ReplayError) as info:
        client.call("GET", "/broken")
    assert PASSWORD not in str(info.value)
    assert "***" in str(info.value)
    assert repr(client) == "AirflowClient('http://a')"
