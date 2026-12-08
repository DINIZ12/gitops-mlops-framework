"""The replay of months against the running cluster (brief 3.9).

Steps, in order, for every month ``t`` and every replayed day ``d``:

``<t>/<dd>/send``      the trips picked up on ``d`` go to ``/v1/predict`` (class ``live``);
``<t>/<dd>/monitor``   wait ``settle_s``; a ``monitoring`` run with ``date`` = ``as_of`` =
                       ``d + 1``; wait for it, then until ``training`` and ``promotion`` are quiet;
                       record every run of the period; compare the drift window's row count
                       with the trips the API accepted for those dates;

and after the last day of ``t``:

``<t>/publish``        the month's file (the shifted one for a scenario month) to the bucket
                       ``tlc-mirror`` at the TLC path;
``<t>/ingest``         an ``ingestion`` run; wait for it, for the runs its asset event starts
                       and for whatever they trigger (``training``, ``monitoring``,
                       ``promotion`` quiet).

After every finished step the state file is replaced atomically. A send step also saves its
progress after every request, so ``--resume`` never sends a request of a day again that the
API answered.
"""

from __future__ import annotations

import calendar
import json
import logging
import uuid
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from harness.replay import trips as tripmod
from harness.replay.clients import (
    ACTIVE_STATES,
    AirflowClient,
    ModelApiClient,
    ObjectStoreClient,
    Redactor,
    ReplayError,
)
from harness.replay.fileops import replace_file
from harness.replay.output import write_outputs
from harness.replay.watch import (
    ROLLOUT_TASK,
    Runtime,
    RunWatcher,
    failure_of,
    iso,
    task_state,
)

log = logging.getLogger("harness.replay")

STATE_FILE = "state.json"
RECORDS_FILE = "records.json"
MIRROR_BUCKET = "tlc-mirror"
DEFAULT_SOURCE = "http://seaweedfs.mlops-core.svc.cluster.local:8333/tlc-mirror"
DAY_QUIET_DAGS = ("training", "promotion")
MONTH_QUIET_DAGS = ("training", "promotion", "monitoring")
ASSET_DAGS = ("training", "monitoring")
#: Options that define what is replayed; a resume must use the same values.
PLAN_OPTIONS = ("months", "scenario", "scenario_month", "days", "trips_per_request")


@dataclass
class ReplayOptions:
    """Options of ``replay run`` (no secret is ever stored here)."""

    months: list[str]
    mirror: Path
    out: Path
    scenario: str | None = None
    scenario_month: str | None = None
    api: str = "http://127.0.0.1:18000"
    airflow: str = "http://127.0.0.1:18081"
    object_store: str = "http://127.0.0.1:18333"
    source_in_cluster: str = DEFAULT_SOURCE
    env_file: Path = Path("deploy/.env")
    resume: bool = False
    days: tuple[int, int] | None = None
    trips_per_request: int = 100
    background_month: str = "2023-12"
    background_rate: float = 5.0
    run_limit_s: float = 3600.0
    wait_limit_s: float = 10800.0
    poll_s: float = 10.0
    settle_s: float = 12.0
    asset_wait_s: float = 180.0
    strict_counts: bool = False

    def public(self) -> dict[str, Any]:
        """JSON-able options for the result files."""
        out = asdict(self)
        for key in ("mirror", "out", "env_file"):
            out[key] = Path(out[key]).as_posix()
        out["days"] = list(self.days) if self.days else None
        return out


@dataclass(frozen=True)
class Step:
    """One resumable step."""

    id: str
    kind: str
    month: str
    day: date | None = None


def month_days(month: str, days: tuple[int, int] | None = None) -> list[date]:
    """The calendar days of ``month`` (optionally only ``days[0]..days[1]``)."""
    year, mon = (int(p) for p in month.split("-"))
    last = calendar.monthrange(year, mon)[1]
    first, final = (1, last) if days is None else (max(1, days[0]), min(last, days[1]))
    if first > final:
        raise ReplayError(f"no day of {month} in {days}")
    return [date(year, mon, d) for d in range(first, final + 1)]


def next_month_start(month: str) -> date:
    year, mon = (int(p) for p in month.split("-"))
    return date(year + 1, 1, 1) if mon == 12 else date(year, mon + 1, 1)


def plan_steps(options: ReplayOptions) -> list[Step]:
    """Every step of the replay, in order."""
    steps = []
    for month in options.months:
        for d in month_days(month, options.days):
            steps.append(Step(f"{month}/{d.day:02d}/send", "send", month, d))
            steps.append(Step(f"{month}/{d.day:02d}/monitor", "monitor", month, d))
        steps.append(Step(f"{month}/publish", "publish", month))
        steps.append(Step(f"{month}/ingest", "ingest", month))
    return steps


def write_atomic(obj: Any, path: Path) -> None:
    """Write JSON to a temporary file and replace ``path`` with it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")
    replace_file(tmp, path)


def drift_window_rows(doc: Any) -> int | None:
    """``window.rows`` of the drift result document (also under ``report``)."""
    if not isinstance(doc, Mapping):
        return None
    for candidate in (doc, doc.get("report")):
        if isinstance(candidate, Mapping) and isinstance(candidate.get("window"), Mapping):
            rows = candidate["window"].get("rows")
            if isinstance(rows, int):
                return rows
    return None


def drift_facts(doc: Any) -> dict[str, Any]:
    """Status, flags and scores of a drift result document (``None`` where absent)."""
    report = doc.get("report") if isinstance(doc, Mapping) and "report" in doc else doc
    if not isinstance(report, Mapping):
        return {"drift_status": None}
    features = report.get("features") if isinstance(report.get("features"), list) else []
    return {
        "drift_status": report.get("status"),
        "significant_drift": report.get("significant_drift"),
        "drifted_features": report.get("drifted_features"),
        "drift_scores": {f.get("name"): f.get("score") for f in features if isinstance(f, Mapping)},
    }


class ReplayDriver:
    """Runs the steps of :func:`plan_steps` against injected clients."""

    def __init__(
        self,
        options: ReplayOptions,
        *,
        api: ModelApiClient,
        airflow: AirflowClient,
        store: ObjectStoreClient,
        contract: Any,
        limits: Any,
        runtime: Runtime | None = None,
        background_api: ModelApiClient | None = None,
        redact: Redactor | None = None,
        lineage: Mapping[str, Any] | None = None,
    ) -> None:
        self.options = options
        self.api, self.airflow, self.store = api, airflow, store
        self.contract, self.limits = contract, limits
        self.runtime = runtime or Runtime()
        self.redact = redact or Redactor()
        self.lineage = dict(lineage or {})
        self.out = Path(options.out)
        self.steps = plan_steps(options)
        self.watcher = RunWatcher(
            airflow,
            self.runtime,
            options.poll_s,
            background_api=background_api or api,
            background_trips=self._background_trips,
            background_rate=options.background_rate,
        )
        self._months: dict[str, tripmod.MonthTrips] = {}
        self._frames: dict[str, pd.DataFrame] = {}
        self._background: list[dict[str, Any]] | None = None
        self.state: dict[str, Any] = {}
        self.records: dict[str, Any] = {}
        self.scenario = tripmod.resolve_scenario(options.scenario) if options.scenario else None
        if self.scenario and options.scenario_month not in options.months:
            raise ReplayError(f"scenario month {options.scenario_month} is not a replayed month")

    # ------------------------------------------------------------------ state
    def _open(self) -> None:
        state_path, records_path = self.out / STATE_FILE, self.out / RECORDS_FILE
        plan = {k: self.options.public()[k] for k in PLAN_OPTIONS}
        if self.options.resume:
            if not state_path.is_file():
                raise ReplayError(f"--resume: no {STATE_FILE} in {self.out}")
            self.state = json.loads(state_path.read_text(encoding="utf-8"))
            if self.state.get("plan") != plan:
                raise ReplayError(
                    f"--resume with other replay options: stored {self.state.get('plan')}, "
                    f"given {plan}"
                )
            self.records = json.loads(records_path.read_text(encoding="utf-8"))
            self.state["resumed"] = [*self.state.get("resumed", []), iso(self.runtime.now())]
            return
        if self.out.exists():
            raise ReplayError(f"output folder exists: {self.out} (use --resume to continue)")
        self.out.mkdir(parents=True)
        self.state = {
            "format": 1,
            "plan": plan,
            "started_utc": iso(self.runtime.now()),
            "done": [],
            "current": None,
            "pending": None,
            "final_runs": [],
            "resumed": [],
        }
        self.records = {
            "timeline": [],
            "days": {},
            "runs": {},
            "files": {},
            "background": [],
            "warnings": [],
        }

    def _save_state(self) -> None:
        write_atomic(self.state, self.out / STATE_FILE)

    def _save(self, *, finished: bool = False, stopped: str | None = None) -> None:
        """Records and result files first, then the state file."""
        self.records["background"].extend(self.watcher.background_stats)
        self.watcher.background_stats.clear()
        write_atomic(self.records, self.out / RECORDS_FILE)
        write_outputs(
            self.out,
            self.records,
            options=self.options.public(),
            lineage=self.lineage,
            steps_total=len(self.steps),
            steps_done=len(self.state["done"]),
            started_utc=self.state["started_utc"],
            now_utc=iso(self.runtime.now()),
            finished=finished,
            stopped=stopped,
            scenario=self._scenario_info(),
        )
        self._save_state()

    def _scenario_info(self) -> dict[str, Any] | None:
        if not self.scenario:
            return None
        info = self.records["files"].get(self.options.scenario_month, {}).get("scenario")
        return {
            "id": self.scenario.name,
            "month": self.options.scenario_month,
            "parameters": self.scenario.parameters,
            "applied": info,
        }

    def _warn(self, message: str) -> None:
        log.warning("%s", message)
        self.records["warnings"].append({"utc": iso(self.runtime.now()), "message": message})

    # ------------------------------------------------------------------ data
    def _frame(self, month: str) -> pd.DataFrame:
        """The month's raw records as published (shifted for the scenario month)."""
        if month not in self._frames:
            raw = pd.read_parquet(tripmod.mirror_file(self.options.mirror, month))
            if self.scenario and month == self.options.scenario_month:
                raw, info = tripmod.apply_scenario(raw, month, self.scenario, self.contract)
                info["duplicate_share"] = tripmod.check_contract_duplicates(raw, self.contract)
                path = self.out / "files" / f"green_tripdata_{month}.parquet"
                sha = tripmod.write_parquet(raw, path)
                stored = self.records["files"].get(month, {}).get("sha256")
                if stored and stored != sha:
                    raise ReplayError(f"the shifted file of {month} differs from the first run")
                self.records["files"][month] = {
                    "path": path.relative_to(self.out).as_posix(),
                    "sha256": sha,
                    "scenario": info,
                    **{
                        k: v
                        for k, v in self.records["files"].get(month, {}).items()
                        if k == "upload"
                    },
                }
            self._frames[month] = raw
        return self._frames[month]

    def _month(self, month: str) -> tripmod.MonthTrips:
        if month not in self._months:
            self._months[month] = tripmod.month_trips(self._frame(month), month, self.contract)
        return self._months[month]

    def _published_file(self, month: str) -> Path:
        self._frame(month)
        if self.scenario and month == self.options.scenario_month:
            return self.out / self.records["files"][month]["path"]
        return tripmod.mirror_file(self.options.mirror, month)

    def _background_trips(self) -> list[dict[str, Any]]:
        if self._background is None:
            month = self.options.background_month
            raw = pd.read_parquet(tripmod.mirror_file(self.options.mirror, month))
            self._background = tripmod.background_trips(raw, month, self.contract, self.limits)
        return self._background

    # ------------------------------------------------------------------ run
    def prepare(self) -> None:
        """Open the output folder and check the scenario before anything is sent."""
        self._open()
        if self.scenario:
            self._frame(self.options.scenario_month or "")
        self._save()

    def run(self) -> dict[str, Any]:
        """Run every step not done yet; return the summary."""
        self.prepare()
        done = set(self.state["done"])
        for step in self.steps:
            if step.id in done:
                continue
            started, t0 = self.runtime.now(), self.runtime.monotonic()
            entry: dict[str, Any] = {
                "step": step.id,
                "kind": step.kind,
                "month": step.month,
                "day": step.day.isoformat() if step.day else None,
                "started_utc": iso(started),
            }
            log.info("step %s", step.id)
            try:
                detail = getattr(self, f"_step_{step.kind}")(step)
            except ReplayError as exc:
                message = self.redact(exc)
                entry.update(status="stopped", detail={"error": message})
                self._finish_entry(entry, t0)
                self.watcher.stop_background()
                self._save(stopped=message)
                raise ReplayError(message) from None
            except KeyboardInterrupt:
                entry.update(status="interrupted", detail={})
                self._finish_entry(entry, t0)
                self.watcher.stop_background()
                self._save(stopped="interrupted (Ctrl-C)")
                raise
            entry.update(status="done", detail=detail)
            self._finish_entry(entry, t0)
            self.state["done"].append(step.id)
            self.state["current"] = None
            self.state["pending"] = None
            self._save()
            if detail.get("error"):
                raise ReplayError(detail["error"])
        self.state["finished_utc"] = iso(self.runtime.now())
        self._save(finished=True)
        return json.loads((self.out / "summary.json").read_text(encoding="utf-8"))

    def _finish_entry(self, entry: dict[str, Any], t0: float) -> None:
        entry["finished_utc"] = iso(self.runtime.now())
        entry["seconds"] = round(self.runtime.monotonic() - t0, 2)
        self.records["timeline"] = [
            e
            for e in self.records["timeline"]
            if e["step"] != entry["step"] or e["status"] != "running"
        ]
        self.records["timeline"].append(entry)

    # ------------------------------------------------------------------ day step (i)
    def _step_send(self, step: Step) -> dict[str, Any]:
        assert step.day is not None
        month = self._month(step.month)
        requests = tripmod.to_requests(month.day(step.day))
        current = self.state.get("current")
        if not current or current.get("step") != step.id:
            current = {
                "step": step.id,
                "next": 0,
                "requests": 0,
                "refused_requests": 0,
                "accepted": 0,
                "refused": 0,
                "refused_reasons": {},
                "versions": {},
                "seconds": 0.0,
                "started_utc": iso(self.runtime.now()),
            }
        size = self.options.trips_per_request
        while current["next"] < len(requests):
            chunk = requests[current["next"] : current["next"] + size]
            progress = self._send_chunk(chunk, json.loads(json.dumps(current)))
            progress["next"] = current["next"] + len(chunk)
            current = progress
            self.state["current"] = current
            self._save_state()
        versions = current["versions"]
        row = self.records["days"].setdefault(step.day.isoformat(), {})
        row.update(
            {
                "date": step.day.isoformat(),
                "month": step.month,
                "trips": len(requests),
                "requests": current["requests"],
                "refused_requests": current["refused_requests"],
                "accepted": current["accepted"],
                "refused": current["refused"],
                "refused_reasons": current["refused_reasons"],
                "send_seconds": round(current["seconds"], 3),
                "versions": versions,
                "serving_version": ",".join(sorted(versions)) or None,
                "outside_month_in_file": month.outside_month,
            }
        )
        detail = {k: row[k] for k in ("trips", "requests", "accepted", "refused", "versions")}
        if len(versions) > 1 and not self._promotion_active():
            row["versions_error"] = "more than one model version answered outside a rollout"
            detail["error"] = (
                f"{step.day}: model versions {sorted(versions)} answered within one day "
                "outside a rollout"
            )
        return detail

    def _send_chunk(self, chunk: Sequence[dict[str, Any]], progress: dict[str, Any]) -> dict:
        pending = list(range(len(chunk)))
        while pending:
            result = self.api.predict([chunk[i] for i in pending], traffic_class="live")
            progress["requests"] += 1
            progress["seconds"] += result.seconds
            if result.status == "accepted":
                progress["accepted"] += len(pending)
                key = str(result.version)
                progress["versions"][key] = progress["versions"].get(key, 0) + len(pending)
                break
            progress["refused_requests"] += 1
            if result.other or not result.refused:
                raise ReplayError(
                    f"request refused without a trip-level reason: {result.other or 'none'}"
                )
            for index, reason in result.refused.items():
                if index >= len(pending):
                    raise ReplayError(f"refusal names trip {index} of {len(pending)}")
                progress["refused"] += 1
                reasons = progress["refused_reasons"]
                reasons[reason] = reasons.get(reason, 0) + 1
            pending = [p for i, p in enumerate(pending) if i not in result.refused]
        return progress

    def _promotion_active(self) -> bool:
        return any(
            r.get("state") in ACTIVE_STATES
            for r in self.airflow.runs("promotion", states=ACTIVE_STATES)
        )

    # ------------------------------------------------------------------ DAG runs
    def _start(self, step: Step, dag_id: str, conf: dict[str, Any]) -> tuple[str, datetime, bool]:
        """Start (or, after a resume, find again) the run of a step; (run id, since, new)."""
        pending = self.state.get("pending")
        if pending and pending.get("step") == step.id and pending.get("dag_id") == dag_id:
            since = datetime.fromisoformat(pending["since"])
            if self.airflow.find_run(dag_id, pending["run_id"]) is not None:
                return pending["run_id"], since, False
            run_id = pending["run_id"]
        else:
            stamp = self.runtime.now().strftime("%Y%m%dT%H%M%SZ")
            run_id = (
                f"replay__{dag_id}__{step.id.replace('/', '-')}__{stamp}_{uuid.uuid4().hex[:6]}"
            )
            since = self.runtime.now()
            self.state["pending"] = {
                "step": step.id,
                "dag_id": dag_id,
                "run_id": run_id,
                "since": since.isoformat(),
                "conf": conf,
            }
            self._save_state()
        self.airflow.trigger(dag_id, run_id, conf)
        log.info("started %s run %s with %s", dag_id, run_id, conf)
        return run_id, since, True

    def _stop_on_failed(self, record: Mapping[str, Any]) -> None:
        reason = failure_of(record)
        if reason:
            # The step is not done; a resume starts a new run for it.
            self.state["pending"] = None
            raise ReplayError(reason)

    def _record_period(self, step: Step, since: datetime) -> list[dict[str, Any]]:
        """Record every run of the period; stop on a failed one (expected rollbacks go on)."""
        records = self.watcher.collect(since, set(self.state["final_runs"]))
        for record in records:
            record["step"] = step.id
            self.records["runs"][record["run_id"]] = record
            if record["state"] in ("success", "failed"):
                self.state["final_runs"].append(record["run_id"])
        for record in records:
            if record.get("expected_rollback"):
                log.info("promotion %s rolled back as designed", record["run_id"])
            self._stop_on_failed(record)
        return records

    def _check_dags(self) -> None:
        for dag_id in ("ingestion", "monitoring", "training", "promotion"):
            dag = self.airflow.dag(dag_id)
            if dag.get("is_paused"):
                raise ReplayError(f"DAG {dag_id} is paused: a started run would stay queued")

    # ------------------------------------------------------------------ day step (ii)
    def _step_monitor(self, step: Step) -> dict[str, Any]:
        assert step.day is not None
        self._check_dags()
        day = step.day + timedelta(days=1)
        conf = {"date": day.isoformat(), "as_of": day.isoformat()}
        pending = self.state.get("pending")
        if not (pending and pending.get("step") == step.id):
            self.runtime.sleep(self.options.settle_s)
        run_id, since, _ = self._start(step, "monitoring", conf)
        run = self.watcher.wait_run("monitoring", run_id, self.options.run_limit_s)
        own = self.watcher.record("monitoring", run)
        own["step"] = step.id
        self.records["runs"][run_id] = own
        self._stop_on_failed(own)
        self.state["final_runs"].append(run_id)
        self.watcher.wait_quiet(DAY_QUIET_DAGS, self.options.wait_limit_s)
        period = self._record_period(step, since)

        row = self.records["days"].setdefault(step.day.isoformat(), {"date": step.day.isoformat()})
        drift_doc = own["results"].get("drift")
        reported = drift_window_rows(drift_doc)
        expected, replayed = self._expected_window_rows(day)
        row.update(
            {
                "monitoring_date": day.isoformat(),
                "monitoring_run_id": run_id,
                "monitoring_state": own["state"],
                **drift_facts(drift_doc),
                "trigger": self._trigger(own),
                "window_rows_reported": reported,
                "window_rows_expected": expected,
                "window_dates_replayed": replayed,
                "counts_match": reported == expected if reported is not None else None,
                "runs_in_period": [f"{r['dag_id']}/{r['run_id']}/{r['state']}" for r in period],
            }
        )
        detail: dict[str, Any] = {
            "monitoring_run_id": run_id,
            "runs": len(period),
            "trigger": row["trigger"],
        }
        if reported != expected:
            message = (
                f"drift window of {day}: {reported} live rows in the report, {expected} "
                f"trips accepted by the API for the replayed dates {replayed}"
            )
            row["counts_warning"] = message
            if self.options.strict_counts:
                self.state["pending"] = None
                raise ReplayError(message + " (--strict-counts)")
            self._warn(message)
        return detail

    def _expected_window_rows(self, day: date) -> tuple[int, list[str]]:
        """Accepted live trips of the replayed dates in ``[day - 7, day)`` (all months)."""
        total, dates = 0, []
        for offset in range(7, 0, -1):
            key = (day - timedelta(days=offset)).isoformat()
            row = self.records["days"].get(key)
            if row and "accepted" in row:
                total += int(row["accepted"])
                dates.append(key)
        return total, dates

    @staticmethod
    def _trigger(record: Mapping[str, Any]) -> str | None:
        if task_state(record, "trigger_training") == "success":
            return "training"
        if task_state(record, "no_trigger") == "success":
            return "none"
        return None

    # ------------------------------------------------------------------ month end
    def _step_publish(self, step: Step) -> dict[str, Any]:
        path = self._published_file(step.month)
        result = self.store.upload(MIRROR_BUCKET, tripmod.trip_key(step.month), path)
        entry = self.records["files"].setdefault(step.month, {})
        entry["upload"] = {**result, "file": path.name, "utc": iso(self.runtime.now())}
        return result

    def _step_ingest(self, step: Step) -> dict[str, Any]:
        self._check_dags()
        scenario_month = bool(self.scenario and step.month == self.options.scenario_month)
        conf = {
            "month": step.month,
            "source": self.options.source_in_cluster,
            "as_of": next_month_start(step.month).isoformat(),
            "pointer": "skip" if scenario_month else "publish",
        }
        run_id, since, _ = self._start(step, "ingestion", conf)
        run = self.watcher.wait_run("ingestion", run_id, self.options.run_limit_s)
        own = self.watcher.record("ingestion", run)
        own["step"] = step.id
        self.records["runs"][run_id] = own
        self._stop_on_failed(own)
        self.state["final_runs"].append(run_id)
        missing: list[str] = []
        if task_state(own, "publish_asset") == "success":
            missing = self.watcher.wait_for_runs(ASSET_DAGS, since, self.options.asset_wait_s)
            if missing:
                self._warn(
                    f"{step.month}: no run of {', '.join(missing)} appeared within "
                    f"{self.options.asset_wait_s:.0f} s of the asset event"
                )
        self.watcher.wait_quiet(MONTH_QUIET_DAGS, self.options.wait_limit_s)
        period = self._record_period(step, since)
        return {
            "ingestion_run_id": run_id,
            "conf": conf,
            "state": own["state"],
            "asset_runs_missing": missing,
            "runs": [f"{r['dag_id']}/{r['run_id']}/{r['state']}" for r in period],
        }


# --------------------------------------------------------------------------- dag-run
def dag_run(
    airflow: AirflowClient,
    watcher: RunWatcher,
    dag_id: str,
    conf: Mapping[str, Any],
    *,
    wait: bool,
    run_limit_s: float,
    wait_limit_s: float,
) -> dict[str, Any]:
    """Start one run; with ``wait`` wait for it and for what it triggers; the run records."""
    now = watcher.runtime.now()
    run_id = f"replay__{dag_id}__{now.strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
    airflow.trigger(dag_id, run_id, conf)
    out: dict[str, Any] = {
        "dag_id": dag_id,
        "run_id": run_id,
        "conf": dict(conf),
        "started_utc": iso(now),
        "waited": wait,
    }
    if not wait:
        out["runs"] = [watcher.record(dag_id, airflow.run(dag_id, run_id))]
        return out
    try:
        watcher.wait_run(dag_id, run_id, run_limit_s)
        watcher.wait_quiet(MONTH_QUIET_DAGS, wait_limit_s)
    finally:
        watcher.stop_background()
    runs = watcher.collect(now, set())
    out["runs"] = runs
    out["background"] = watcher.background_stats
    out["finished_utc"] = iso(watcher.runtime.now())
    out["failures"] = [f for f in (failure_of(r) for r in runs) if f]
    out["counts"] = dict(Counter(f"{r['dag_id']}:{r['state']}" for r in runs))
    out["rollout_task"] = ROLLOUT_TASK
    return out


def default_lineage() -> dict[str, Any]:
    """Versions of harness and framework and the git commit."""
    import mlops_framework
    from harness.env import framework_hash, harness_hash
    from mlops_framework.common.lineage import git_info

    git = git_info()
    return {
        "framework_version": mlops_framework.__version__,
        "framework_source_sha256": framework_hash(),
        "harness_source_sha256": harness_hash(),
        "git_commit": git.commit,
        "git_dirty": git.dirty,
    }


__all__ = [
    "ReplayDriver",
    "ReplayOptions",
    "Step",
    "dag_run",
    "default_lineage",
    "month_days",
    "plan_steps",
]
