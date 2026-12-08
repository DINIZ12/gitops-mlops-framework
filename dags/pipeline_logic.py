"""Pure functions of the pipeline DAGs: parameter checks, branch decisions, trigger payloads.

Standard library only, no Airflow: the DAG files call these functions inside their Airflow
tasks, and ``tests/dags/test_pipeline_logic.py`` tests them in the project environment.

Every value that comes from a DAG parameter, an asset event or an XCom passes one of the
``check_*`` functions before it reaches a pod (as an argument or an environment variable of
``mlops_pod.mlops_task``). A branch reads the JSON document that the previous pod printed (its
XCom ``return_value``); a missing or malformed document raises :class:`DocumentError` with the
task id and what is wrong, so that the task fails with a clear message.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import date, datetime
from typing import Any
from urllib.parse import urlsplit

from pipeline_constants import (
    DATE_RE,
    DECISIONS,
    DEFAULT_PROMOTION_MODE,
    DEFAULT_SEED,
    MONTH_RE,
    POINTER_MODES,
    PROMOTION_MODES,
    RUN_ID_RE,
    TIME_SCHEDULES_ENV,
    TIME_SCHEDULES_VALUES,
    TLC_BASE_URL,
    TRIP_DATA_PATH,
)


class ParameterError(ValueError):
    """A DAG parameter, asset-event field or XCom value is not valid."""


class DocumentError(ValueError):
    """The JSON document of a pod task is missing or not shaped as expected."""


# --------------------------------------------------------------------------- value checks
def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def check_month(value: Any, name: str = "month") -> str:
    """``YYYY-MM`` (month 01-12)."""
    text = _text(value)
    if not MONTH_RE.fullmatch(text):
        raise ParameterError(f"{name} must be a month YYYY-MM, got {value!r}")
    return text


def check_date(value: Any, name: str = "date") -> str:
    """``YYYY-MM-DD``, a real calendar day."""
    text = _text(value)
    if not DATE_RE.fullmatch(text):
        raise ParameterError(f"{name} must be a date YYYY-MM-DD, got {value!r}")
    try:
        date.fromisoformat(text)
    except ValueError as exc:
        raise ParameterError(f"{name} is not a calendar day: {value!r}") from exc
    return text


def optional_date(value: Any, name: str) -> str | None:
    """A date, or ``None`` for an empty value."""
    return None if _text(value) == "" else check_date(value, name)


def check_int(value: Any, name: str, *, minimum: int = 1) -> int:
    """A whole number >= ``minimum`` (an int, or a string of digits as a trigger sends it)."""
    if isinstance(value, bool):
        raise ParameterError(f"{name} must be an integer, got {value!r}")
    if isinstance(value, int):
        number = value
    else:
        text = _text(value)
        if not text.isascii() or not text.isdigit():
            raise ParameterError(f"{name} must be an integer, got {value!r}")
        number = int(text)
    if number < minimum:
        raise ParameterError(f"{name} must be >= {minimum}, got {number}")
    return number


def check_source(value: Any) -> str:
    """Base address of the TLC files: ``http://`` or ``https://`` with a host, no query,
    fragment, credentials or white space; empty means the TLC portal. Trailing ``/`` dropped."""
    text = _text(value)
    if not text:
        return TLC_BASE_URL
    parts = urlsplit(text)
    if (
        parts.scheme not in ("http", "https")
        or not parts.hostname
        or parts.query
        or parts.fragment
        or parts.username
        or parts.password
        or any(c.isspace() for c in text)
    ):
        raise ParameterError(f"source must be an http:// or https:// base address, got {value!r}")
    return text.rstrip("/")


def check_choice(value: Any, name: str, choices: Iterable[str], default: str | None) -> str:
    """One of ``choices``; empty gives ``default`` (``None``: a value is required)."""
    text = _text(value)
    if not text and default is not None:
        return default
    allowed = tuple(choices)
    if text not in allowed:
        raise ParameterError(f"{name} must be one of {'|'.join(allowed)}, got {value!r}")
    return text


def check_run_id(value: Any) -> str:
    """An MLflow run id (32 hex characters)."""
    text = _text(value)
    if not RUN_ID_RE.fullmatch(text):
        raise ParameterError(f"run id must be 32 hex characters, got {value!r}")
    return text


def check_free_text(value: Any, name: str, *, limit: int = 200) -> str:
    """Printable text of at most ``limit`` characters (recorded as given, e.g. a trigger)."""
    text = _text(value)
    if len(text) > limit or not text.isprintable():
        raise ParameterError(f"{name} must be printable text of at most {limit} characters")
    return text


def month_of(moment: datetime | date) -> str:
    """``YYYY-MM`` of a date or time."""
    return f"{moment.year:04d}-{moment.month:02d}"


def day_of(moment: datetime | date) -> str:
    """``YYYY-MM-DD`` of a date or time."""
    return f"{moment.year:04d}-{moment.month:02d}-{moment.day:02d}"


def source_file_url(source: str, month: str) -> str:
    """Address of the month's green trip file under a source base address."""
    return f"{check_source(source)}/{TRIP_DATA_PATH.format(month=check_month(month))}"


# --------------------------------------------------------------------------- documents
def document(value: Any, task_id: str, required: Iterable[str] = ()) -> dict[str, Any]:
    """The JSON document (XCom) of pod task ``task_id``; it must be an object with the
    ``required`` keys."""
    if value is None:
        raise DocumentError(f"{task_id}: no result document (XCom return_value is missing)")
    if not isinstance(value, Mapping):
        raise DocumentError(
            f"{task_id}: result document is not a JSON object: {type(value).__name__}"
        )
    missing = [key for key in required if key not in value]
    if missing:
        raise DocumentError(f"{task_id}: result document lacks {', '.join(missing)}")
    return dict(value)


# --------------------------------------------------------------------------- ingestion
def resolve_ingestion(
    params: Mapping[str, Any], *, interval_start: datetime | None, scheduled: bool, run_day: str
) -> dict[str, Any]:
    """Checked inputs of an ``ingestion`` run.

    ``month``: the parameter, else the month of the data interval's start (a scheduled run on
    the 1st covers the previous calendar month). ``wait``: only a scheduled run without a
    named month waits for the source (brief D29). ``as_of`` stays ``None`` when not given
    (the asset event then carries ``null``).
    """
    if _text(params.get("month")):
        month = check_month(params.get("month"))
    elif interval_start is not None:
        month = month_of(interval_start)
    else:
        raise ParameterError("month is empty and the run has no data interval: name the month")
    return {
        "month": month,
        "source": check_source(params.get("source")),
        "as_of": optional_date(params.get("as_of"), "as_of"),
        "pointer": check_choice(params.get("pointer"), "pointer", POINTER_MODES, "publish"),
        "wait": scheduled and not _text(params.get("month")),
        "run_day": check_date(run_day, "run day"),
    }


def source_check(http_status: int | None, *, wait: bool, url: str) -> bool:
    """Outcome of one check of the source file: ``True`` = available.

    ``http_status`` is the status of a HEAD request (``None``: no answer). 200 = available.
    A run that waits answers ``False`` (check again later) to anything else; a run that names
    its month fails at once.
    """
    if http_status == 200:
        return True
    if wait:
        return False
    what = "no answer" if http_status is None else f"HTTP {http_status}"
    raise ParameterError(f"source file not available: {url} ({what})")


VALIDATION_FIELDS = ("months", "contract_failed")


def validation_route(value: Any, month: str) -> tuple[str, dict[str, Any]]:
    """``build_features`` or ``quarantine_and_alert`` from ``mlops validation run --json``."""
    doc = document(value, "validate_contract", VALIDATION_FIELDS)
    rows = [r for r in doc["months"] if isinstance(r, Mapping) and r.get("month") == month]
    if len(rows) != 1:
        raise DocumentError(f"validate_contract: no single result for {month}")
    row = dict(rows[0])
    route = row.get("routed_to")
    if route == "quarantine" and row.get("status") == "fail":
        return "quarantine_and_alert", row
    if route == "validated" and row.get("status") in ("pass", "warn"):
        return "build_features", row
    raise DocumentError(
        f"validate_contract: unexpected status {row.get('status')!r} / route {route!r}"
    )


def quarantine_message(row: Mapping[str, Any]) -> str:
    """The failure text of a quarantined batch: month, failed checks with values and limits."""
    parts = []
    for reason in row.get("reasons") or []:
        observed = reason.get("share") if reason.get("limit_on") == "share" else reason["count"]
        parts.append(
            f"{reason.get('check')} ({reason.get('limit_on')} {observed} > limit "
            f"{reason.get('fail_limit')}{'; ' + reason['detail'] if reason.get('detail') else ''})"
        )
    for problem in row.get("schema_problems") or []:
        parts.append(f"schema {problem.get('column')}: {problem.get('detail')}")
    reasons = "; ".join(parts) or ", ".join(row.get("failures") or []) or "no reason recorded"
    return (
        f"batch {row.get('month')} failed data contract {row.get('contract_version')} and is "
        f"quarantined: {reasons}"
    )


def asset_extra(month: str, as_of: str | None) -> dict[str, Any]:
    """``extra`` of the asset event ``validated-batch`` (brief 3.8)."""
    return {"month": check_month(month), "as_of": optional_date(as_of, "as_of")}


def time_schedules_enabled(environ: Mapping[str, str]) -> bool:
    """D44: whether the DAG files get their time schedules (``TIME_SCHEDULES_ENV``).

    Unset, empty or ``on`` -> True; ``off`` -> False; any other value is refused, so a typing
    error shows as an import error of the DAG file instead of a silent schedule.
    """
    value = str(environ.get(TIME_SCHEDULES_ENV, "") or "on").strip().lower()
    if value not in TIME_SCHEDULES_VALUES:
        raise ParameterError(
            f"{TIME_SCHEDULES_ENV} must be one of {', '.join(TIME_SCHEDULES_VALUES)}, got {value!r}"
        )
    return value == "on"


# --------------------------------------------------------------------------- training
def latest_event(extras: Iterable[Mapping[str, Any]]) -> dict[str, Any] | None:
    """The last of the triggering asset events' ``extra`` (newest month wins on a tie)."""
    items = [dict(e) for e in extras if isinstance(e, Mapping) and _text(e.get("month"))]
    if not items:
        return None
    return max(items, key=lambda e: check_month(e.get("month"), "asset event month"))


def resolve_training(
    params: Mapping[str, Any], events: Iterable[Mapping[str, Any]], *, run_day: str
) -> dict[str, Any]:
    """Checked inputs of a ``training`` run.

    ``batch``: the parameter, else the month of the triggering asset event. ``as_of``: the
    parameter, else the event's ``as_of``, else the day of the run. ``trigger`` (recorded by
    ``mlops training decide``): the ``reason`` parameter (a run started by ``monitoring``),
    else ``asset:validated-batch`` or ``manual``.
    """
    event = latest_event(events)
    if _text(params.get("batch")):
        batch = check_month(params.get("batch"), "batch")
    elif event is not None:
        batch = check_month(event["month"], "asset event month")
    else:
        raise ParameterError("batch is empty and no asset event names a month")
    as_of = optional_date(params.get("as_of"), "as_of")
    if as_of is None and event is not None:
        as_of = optional_date(event.get("as_of"), "asset event as_of")
    reason = check_free_text(params.get("reason"), "reason")
    trigger = reason or ("asset:validated-batch" if event is not None else "manual")
    seed_value = params.get("seed")
    seed = DEFAULT_SEED if _text(seed_value) == "" else check_int(seed_value, "seed", minimum=0)
    return {
        "batch": batch,
        "as_of": as_of or check_date(run_day, "run day"),
        "trigger": trigger,
        "seed": seed,
    }


def decision_branch(value: Any) -> tuple[str, dict[str, Any]]:
    """``temporal_split`` or ``skip_and_log`` from ``mlops training decide``."""
    doc = document(value, "decide_retrain", ("batch", "decision", "reasons"))
    decision = doc["decision"]
    if decision not in DECISIONS:
        raise DocumentError(f"decide_retrain: unknown decision {decision!r}")
    return ("temporal_split" if decision == "retrain" else "skip_and_log"), doc


def split_run_id(value: Any) -> str:
    """The run id printed by ``mlops training split``."""
    doc = document(value, "temporal_split", ("run_id",))
    try:
        return check_run_id(doc["run_id"])
    except ParameterError as exc:
        raise DocumentError(f"temporal_split: {exc}") from None


def promotion_branch(value: Any) -> tuple[str, int | None]:
    """``trigger_promotion`` with the registered version, or ``no_promotion``."""
    doc = document(value, "register_challenger", ("registered_version", "gate"))
    version = doc["registered_version"]
    if version is None:
        return "no_promotion", None
    try:
        return "trigger_promotion", check_int(version, "registered_version")
    except ParameterError as exc:
        raise DocumentError(f"register_challenger: {exc}") from None


def promotion_payload(version: int) -> dict[str, Any]:
    """``conf`` of the ``promotion`` run started by ``training`` (mode: the configured one)."""
    return {"version": check_int(version, "version")}


FAILED_STATES = frozenset({"failed", "upstream_failed"})


def abort_target(states: Mapping[str, Any], run_id_doc: Any) -> str | None:
    """Run id to abort, or ``None``: abort only when a stage after ``temporal_split`` failed
    for good and ``temporal_split`` opened a run (it marks its own run FAILED itself)."""
    failed = any(str(state) in FAILED_STATES for state in states.values())
    if not failed or run_id_doc is None:
        return None
    return split_run_id(run_id_doc)


# --------------------------------------------------------------------------- monitoring
def resolve_monitoring(
    params: Mapping[str, Any], events: Iterable[Mapping[str, Any]], *, run_day: str
) -> dict[str, Any]:
    """Checked inputs of a ``monitoring`` run.

    ``as_of``: the parameter, else the triggering asset event's ``as_of``, else the day of the
    run. ``date`` (day d): the parameter, else ``as_of`` (the run's day, or the replayed day).
    """
    event = latest_event(events)
    as_of = optional_date(params.get("as_of"), "as_of")
    if as_of is None and event is not None:
        as_of = optional_date(event.get("as_of"), "asset event as_of")
    as_of = as_of or check_date(run_day, "run day")
    day = optional_date(params.get("date"), "date") or as_of
    return {"date": day, "as_of": as_of}


def plan_branches(value: Any) -> tuple[list[str], dict[str, Any]]:
    """Tasks after ``plan``: ``drift`` and ``service_health`` always, ``performance`` when the
    plan names a month (whose value is checked)."""
    doc = document(value, "plan", ("date", "newest_batch", "performance_month"))
    tasks = ["drift", "service_health"]
    if doc["performance_month"] is not None:
        doc["performance_month"] = check_month(doc["performance_month"], "performance_month")
        tasks.append("performance")
    if doc["newest_batch"] is not None:
        doc["newest_batch"] = check_month(doc["newest_batch"], "newest_batch")
    return tasks, doc


def drift_met(value: Any) -> bool:
    """Significant drift in this run's report (status ``ok`` only)."""
    doc = document(value, "drift", ("status", "significant_drift"))
    return doc["status"] == "ok" and doc["significant_drift"] is True


def performance_met(value: Any) -> bool:
    """Performance condition in this run's report (status ``ok`` or ``no_predictions``)."""
    doc = document(value, "performance", ("status", "performance_condition"))
    return doc["status"] in ("ok", "no_predictions") and doc["performance_condition"] is True


def trigger_decision(
    plan: Mapping[str, Any], drift: Any, performance: Any, *, as_of: str
) -> tuple[str, dict[str, Any]]:
    """``trigger_training`` with ``{batch, reason, as_of}`` or ``no_trigger`` with the reason.

    ``performance`` is ``None`` when the plan named no month (no performance run). The batch is
    the plan's newest month with a feature table; without one nothing is triggered.
    """
    reasons = []
    if drift_met(drift):
        reasons.append("drift")
    if performance is not None and performance_met(performance):
        reasons.append("performance")
    if not reasons:
        return "no_trigger", {"reason": "no condition met"}
    batch = plan.get("newest_batch")
    if batch is None:
        return "no_trigger", {"reason": f"{'+'.join(reasons)} met, but no batch has features"}
    return "trigger_training", {
        "batch": check_month(batch, "newest_batch"),
        "reason": "+".join(reasons),
        "as_of": check_date(as_of, "as_of"),
    }


# --------------------------------------------------------------------------- promotion
def resolve_promotion(params: Mapping[str, Any]) -> dict[str, Any]:
    """Checked inputs of a ``promotion`` run (empty mode = the configured default)."""
    return {
        "version": check_int(params.get("version"), "version"),
        "mode": check_choice(params.get("mode"), "mode", PROMOTION_MODES, DEFAULT_PROMOTION_MODE),
    }


def open_branch(value: Any, version: int) -> tuple[str, int | None]:
    """``already_deployed`` or ``wait_merge`` with the pull-request number."""
    doc = document(value, "open_pull_request", ("status", "version"))
    if check_int(doc["version"], "version") != version:
        raise DocumentError(f"open_pull_request: document is for version {doc['version']}")
    if doc["status"] == "already_deployed":
        return "already_deployed", None
    if doc["status"] == "opened":
        try:
            return "wait_merge", check_int(doc.get("pr"), "pr")
        except ParameterError as exc:
            raise DocumentError(f"open_pull_request: {exc}") from None
    raise DocumentError(f"open_pull_request: unexpected status {doc['status']!r}")


def merge_branch(value: Any) -> tuple[str, dict[str, Any]]:
    """``wait_rollout`` (merged, with ``merged_at``) or ``not_merged`` (with ``reason``)."""
    doc = document(value, "wait_merge", ("merged",))
    if doc["merged"] is True:
        merged_at = _text(doc.get("merged_at"))
        try:
            datetime.fromisoformat(merged_at.replace("Z", "+00:00"))
        except ValueError:
            raise DocumentError(f"wait_merge: merged_at is not a time: {merged_at!r}") from None
        return "wait_rollout", {"merged_at": merged_at}
    if doc["merged"] is False:
        return "not_merged", {"reason": doc.get("reason")}
    raise DocumentError(f"wait_merge: merged must be true or false, got {doc['merged']!r}")


def not_merged_fails(reason: Any) -> bool:
    """``True``: the run ends as failed (``checks_failed`` or an unknown reason); ``closed``
    (the owner rejected the pull request) ends it as success."""
    return reason != "closed"


def rollout_branch(state: Any, value: Any) -> str | None:
    """``finalize``, ``revert`` or ``None`` (nothing to do) after ``wait_rollout``.

    ``state`` is the task state of ``wait_rollout``. Failed for good (time-out or error):
    ``revert``. Not run (skipped, or upstream failed because the merge was not proven): ``None``.
    Success: ``finalize`` when healthy, ``revert`` when aborted.
    """
    state = str(state)
    if state == "failed":
        return "revert"
    if state != "success":
        return None
    doc = document(value, "wait_rollout", ("result",))
    if doc["result"] == "healthy":
        return "finalize"
    if doc["result"] == "aborted":
        return "revert"
    raise DocumentError(f"wait_rollout: unexpected result {doc['result']!r}")
