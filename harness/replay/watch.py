"""Waiting for DAG runs, recording them, and the background load during a rollout.

:class:`RunWatcher` is shared by ``replay run`` and ``replay dag-run``: it waits for one run,
waits until a set of DAGs is quiet (no run queued or running in two polls in a row), records
every run that started in a period (state, parameters, seconds, task states and the JSON
result document of every task that returned one), and keeps a warm-up load running while a
``promotion`` run has its task ``wait_rollout`` running.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from harness.replay.clients import (
    ACTIVE_STATES,
    FINAL_STATES,
    AirflowClient,
    ModelApiClient,
    ReplayError,
)

log = logging.getLogger("harness.replay")

PIPELINE_DAGS: tuple[str, ...] = ("ingestion", "monitoring", "training", "promotion")
ROLLOUT_TASK = "wait_rollout"
REVERT_TASK = "revert"
#: Runs whose ``run_after`` is at most this much before a period's start still count.
CLOCK_SLACK = timedelta(seconds=30)


@dataclass
class Runtime:
    """Clocks and sleep (injected in the tests)."""

    sleep: Callable[[float], None] = time.sleep
    monotonic: Callable[[], float] = time.monotonic
    now: Callable[[], datetime] = lambda: datetime.now(UTC)


def parse_time(value: Any) -> datetime | None:
    """An ISO time of the API (``Z`` or offset); ``None`` when absent or unreadable."""
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def iso(moment: datetime) -> str:
    """UTC ISO time with seconds."""
    return moment.astimezone(UTC).isoformat(timespec="seconds")


def run_seconds(run: Mapping[str, Any]) -> float | None:
    """Start to end of a run (``None`` while it has not ended)."""
    start, end = parse_time(run.get("start_date")), parse_time(run.get("end_date"))
    return round((end - start).total_seconds(), 1) if start and end else None


def task_summary(items: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Task instances by task id: state, try number, times and seconds."""
    out: dict[str, dict[str, Any]] = {}
    for ti in sorted(items, key=lambda t: str(t.get("start_date") or "")):
        duration = ti.get("duration")
        out[str(ti["task_id"])] = {
            "state": ti.get("state"),
            "try_number": ti.get("try_number"),
            "start_date": ti.get("start_date"),
            "end_date": ti.get("end_date"),
            "seconds": round(float(duration), 2) if duration is not None else None,
        }
    return out


def task_state(record: Mapping[str, Any], task_id: str) -> str | None:
    """State of one task of a run record."""
    return (record.get("tasks") or {}).get(task_id, {}).get("state")


# --------------------------------------------------------------------------- background load
class BackgroundLoad:
    """Warm-up requests (``X-Traffic-Class: warmup``, one trip each) at a constant rate.

    Runs in a daemon thread beside the waiting loop. A refused or failed request is counted
    and never stops the load; :meth:`stop` ends it and returns the counts.
    """

    def __init__(
        self,
        api: ModelApiClient,
        trips: Sequence[Mapping[str, Any]],
        rate: float,
        run_id: str,
        clock: Callable[[], float] = time.monotonic,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        if rate <= 0:
            raise ValueError("background rate must be > 0")
        self.api, self.trips, self.rate, self.run_id = api, list(trips), rate, run_id
        self.clock, self.now = clock, now
        self.sent = 0
        self.failed = 0
        self.versions: Counter[str] = Counter()
        self.last_error: str | None = None
        self.started_utc = iso(now())
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="replay-background", daemon=True)

    def start(self) -> BackgroundLoad:
        self._thread.start()
        log.info("background load started for %s at %.2f requests/s", self.run_id, self.rate)
        return self

    def _loop(self) -> None:
        interval = 1.0 / self.rate
        next_at = self.clock()
        i = 0
        while not self._stop.is_set():
            trip = self.trips[i % len(self.trips)]
            i += 1
            try:
                result = self.api.predict([trip], traffic_class="warmup")
                if result.status == "accepted":
                    self.versions[str(result.version)] += 1
                else:
                    self.failed += 1
            except Exception as exc:  # counted; the load goes on until it is stopped
                self.failed += 1
                self.last_error = str(exc)[:200]
            self.sent += 1
            next_at += interval
            wait = next_at - self.clock()
            if wait > 0:
                self._stop.wait(wait)
            else:
                next_at = self.clock()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        self._thread.join(timeout=60)
        stats = {
            "promotion_run_id": self.run_id,
            "started_utc": self.started_utc,
            "stopped_utc": iso(self.now()),
            "rate_per_s": self.rate,
            "requests_sent": self.sent,
            "requests_failed": self.failed,
            "versions": dict(self.versions),
            "last_error": self.last_error,
        }
        log.info("background load stopped: %d sent, %d failed", self.sent, self.failed)
        return stats


# --------------------------------------------------------------------------- watcher
@dataclass
class RunWatcher:
    """Waits for runs and records them; owns the background load."""

    airflow: AirflowClient
    runtime: Runtime = field(default_factory=Runtime)
    poll_s: float = 10.0
    background_api: ModelApiClient | None = None
    background_trips: Callable[[], Sequence[Mapping[str, Any]]] | None = None
    background_rate: float = 0.0
    background_stats: list[dict[str, Any]] = field(default_factory=list)
    _load: BackgroundLoad | None = None

    # -- background
    def manage_background(self) -> None:
        """Start the load when a promotion run has ``wait_rollout`` running; stop it after."""
        if self.background_api is None or self.background_trips is None:
            return
        if self.background_rate <= 0:
            return
        rolling: str | None = None
        for run in self.airflow.runs("promotion", states=ACTIVE_STATES):
            if run.get("state") not in ACTIVE_STATES:
                continue
            tasks = self.airflow.task_instances("promotion", run["dag_run_id"])
            if any(t.get("task_id") == ROLLOUT_TASK and t.get("state") == "running" for t in tasks):
                rolling = str(run["dag_run_id"])
                break
        if rolling and self._load is None:
            self._load = BackgroundLoad(
                self.background_api,
                self.background_trips(),
                self.background_rate,
                rolling,
                self.runtime.monotonic,
                self.runtime.now,
            ).start()
        elif not rolling and self._load is not None:
            self.stop_background()

    def stop_background(self) -> None:
        if self._load is not None:
            self.background_stats.append(self._load.stop())
            self._load = None

    # -- waiting
    def wait_run(self, dag_id: str, run_id: str, limit_s: float) -> dict[str, Any]:
        """Poll one run until it is final; :class:`ReplayError` after ``limit_s``."""
        started = self.runtime.monotonic()
        while True:
            run = self.airflow.run(dag_id, run_id)
            if run.get("state") in FINAL_STATES:
                return run
            self.manage_background()
            if self.runtime.monotonic() - started > limit_s:
                raise ReplayError(
                    f"run {run_id} of {dag_id} still {run.get('state')} after {limit_s:.0f} s"
                )
            self.runtime.sleep(self.poll_s)

    def wait_quiet(self, dags: Sequence[str], limit_s: float) -> float:
        """Wait until no run of ``dags`` is queued or running in two polls in a row."""
        started = self.runtime.monotonic()
        quiet = 0
        try:
            while True:
                active = [
                    (dag, r["dag_run_id"])
                    for dag in dags
                    for r in self.airflow.runs(dag, states=ACTIVE_STATES)
                    if r.get("state") in ACTIVE_STATES
                ]
                self.manage_background()
                quiet = 0 if active else quiet + 1
                if quiet >= 2:
                    return self.runtime.monotonic() - started
                if self.runtime.monotonic() - started > limit_s:
                    raise ReplayError(
                        f"still active after {limit_s:.0f} s: "
                        + ", ".join(f"{d}/{r}" for d, r in active)
                    )
                self.runtime.sleep(self.poll_s)
        finally:
            self.stop_background()

    def wait_for_runs(self, dags: Sequence[str], since: datetime, limit_s: float) -> list[str]:
        """Wait until every DAG of ``dags`` has a run after ``since``; the DAGs still missing."""
        started = self.runtime.monotonic()
        while True:
            missing = [d for d in dags if not self.runs_since(d, since)]
            if not missing or self.runtime.monotonic() - started > limit_s:
                return missing
            self.runtime.sleep(self.poll_s)

    # -- recording
    def runs_since(self, dag_id: str, since: datetime) -> list[dict[str, Any]]:
        """Runs of ``dag_id`` whose ``run_after`` is not before ``since`` (minus a slack)."""
        border = since - CLOCK_SLACK
        out = []
        for run in self.airflow.runs(dag_id, run_after_gte=iso(border)):
            moment = parse_time(run.get("run_after") or run.get("queued_at"))
            if moment is None or moment >= border:
                out.append(run)
        return out

    def record(self, dag_id: str, run: Mapping[str, Any]) -> dict[str, Any]:
        """The record of one run: parameters, state, seconds, tasks and their results."""
        run_id = str(run["dag_run_id"])
        tasks = task_summary(self.airflow.task_instances(dag_id, run_id))
        results = {}
        for task_id, info in tasks.items():
            if info["state"] in ("success", "failed"):
                value = self.airflow.result(dag_id, run_id, task_id)
                if value is not None:
                    results[task_id] = value
        record = {
            "dag_id": dag_id,
            "run_id": run_id,
            "conf": run.get("conf") or {},
            "state": run.get("state"),
            "run_type": run.get("run_type"),
            "triggered_by": run.get("triggered_by"),
            "run_after": run.get("run_after"),
            "start_date": run.get("start_date"),
            "end_date": run.get("end_date"),
            "seconds": run_seconds(run),
            "tasks": tasks,
            "results": results,
        }
        if dag_id == "promotion" and record["state"] == "failed":
            record["expected_rollback"] = task_state(record, REVERT_TASK) == "success"
        return record

    def collect(
        self, since: datetime, skip: set[str], dags: Sequence[str] = PIPELINE_DAGS
    ) -> list[dict[str, Any]]:
        """Records of every run of ``dags`` that started after ``since`` (except ``skip``)."""
        records = []
        for dag_id in dags:
            for run in self.runs_since(dag_id, since):
                if str(run["dag_run_id"]) not in skip:
                    records.append(self.record(dag_id, run))
        return records


def failure_of(record: Mapping[str, Any]) -> str | None:
    """Why a final run stops the replay, or ``None`` (success, or an expected rollback)."""
    if record.get("state") != "failed":
        return None
    if record["dag_id"] == "promotion" and record.get("expected_rollback"):
        return None
    failed = [t for t, info in (record.get("tasks") or {}).items() if info["state"] == "failed"]
    return f"run {record['run_id']} of {record['dag_id']} failed" + (
        f" (failed tasks: {', '.join(failed)})" if failed else ""
    )
