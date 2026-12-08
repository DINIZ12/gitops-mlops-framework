"""Ingestion DAG ``ingestion`` (brief 3.8, D15, D17, D29; docs/dags.md).

One monthly batch from the source to a validated batch with a feature table:

``resolve_month`` -> ``check_new_data`` -> ``ingest_raw`` -> [``validate_contract`` ->
``route_batch`` -> (``quarantine_and_alert`` | ``build_features`` -> ``publish_asset``)] in
parallel with [``pointer_mode`` -> ``publish_pointer``].

* Schedule: monthly (00:00 UTC on the 1st); the run covers the previous calendar month (the
  month of its data interval). ``check_new_data`` then asks the source every 6 h for up to
  75 days without holding a worker slot (reschedule mode). A run that names ``month`` checks
  once and fails at once when the file is missing.
* A batch that fails the data contract is an expected result of ``validate_contract``;
  ``quarantine_and_alert`` ends the run as failed with the reasons (alert
  ``AirflowDagRunFailed``, e-mail), and no asset event is sent.
* ``publish_asset`` sends the asset event ``validated-batch`` with
  ``extra = {"month", "as_of"}``; ``training`` and ``monitoring`` are scheduled on it.
* ``publish_pointer`` brings the DVC pointer into Git through a pull request of the GitHub App
  (``pointer=publish``); ``pointer=skip`` only for a cluster without the App.
* D44: with ``MLOPS_DAG_TIME_SCHEDULES=off`` (test cluster) the DAG has no schedule and only
  manual runs start it.
"""

from __future__ import annotations

import os

import pendulum
from airflow.sdk import DAG, Asset, CronDataIntervalTimetable, Param, task
from mlops_pod import mlops_task
from pipeline_constants import (
    ASSET_NAME,
    DAG_INGESTION,
    DATE_PATTERN,
    INGESTION_CRON,
    MONTH_PATTERN,
    OWNER,
    POINTER_MODES,
    SOURCE_POKE_INTERVAL_S,
    SOURCE_REQUEST_TIMEOUT_S,
    SOURCE_WAIT_TIMEOUT_S,
    TLC_BASE_URL,
)
from pipeline_logic import time_schedules_enabled

VALIDATED_BATCH = Asset(ASSET_NAME)
RESOLVED = "ti.xcom_pull(task_ids='resolve_month')"

with DAG(
    dag_id=DAG_INGESTION,
    schedule=(
        CronDataIntervalTimetable(INGESTION_CRON, timezone="UTC")
        if time_schedules_enabled(os.environ)
        else None
    ),
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    default_args={"owner": OWNER, "retries": 0},
    params={
        "month": Param(
            "",
            type="string",
            pattern=f"^$|{MONTH_PATTERN}",
            description="YYYY-MM; empty = the month of the data interval",
        ),
        "source": Param(
            TLC_BASE_URL,
            type="string",
            description="Base address of the TLC files (http:// or https://)",
        ),
        "as_of": Param(
            "",
            type="string",
            pattern=f"^$|{DATE_PATTERN}",
            description="YYYY-MM-DD (replayed day) or empty",
        ),
        "pointer": Param(
            "publish", type="string", enum=list(POINTER_MODES), description="publish | skip"
        ),
    },
    tags=["pipeline", "ingestion"],
    doc_md=__doc__,
):

    @task
    def resolve_month(params=None, dag_run=None, data_interval_start=None) -> dict:  # type: ignore[no-untyped-def]
        """Check the parameters; the month of the run and whether it waits for the source."""
        from pipeline_logic import day_of, resolve_ingestion

        resolved = resolve_ingestion(
            params,
            interval_start=data_interval_start,
            scheduled=str(getattr(dag_run.run_type, "value", dag_run.run_type)) == "scheduled",
            run_day=day_of(dag_run.run_after),
        )
        print(f"ingestion inputs: {resolved}")
        return resolved

    @task.sensor(
        poke_interval=SOURCE_POKE_INTERVAL_S,
        timeout=SOURCE_WAIT_TIMEOUT_S,
        mode="reschedule",
    )
    def check_new_data(resolved: dict):  # type: ignore[no-untyped-def]
        """HEAD request for the month's file at the source (plain HTTP by Airflow, no pod)."""
        import urllib.error
        import urllib.request

        from airflow.sdk import PokeReturnValue
        from airflow.sdk.exceptions import AirflowFailException
        from pipeline_logic import ParameterError, source_check, source_file_url

        url = source_file_url(resolved["source"], resolved["month"])
        status: int | None
        try:
            request = urllib.request.Request(url, method="HEAD")
            with urllib.request.urlopen(request, timeout=SOURCE_REQUEST_TIMEOUT_S) as response:
                status = response.status
        except urllib.error.HTTPError as exc:
            status = exc.code
        except OSError as exc:
            print(f"no answer from {url}: {exc}")
            status = None
        print(f"HEAD {url}: {status}")
        try:
            available = source_check(status, wait=resolved["wait"], url=url)
        except ParameterError as exc:
            raise AirflowFailException(str(exc)) from None
        return PokeReturnValue(is_done=available, xcom_value=url if available else None)

    resolved = resolve_month()
    checked = check_new_data(resolved)

    ingest_raw = mlops_task(
        "ingest_raw",
        [
            "ingestion",
            "ingest",
            "--month",
            f"{{{{ {RESOLVED}['month'] }}}}",
            "--source",
            f"{{{{ {RESOLVED}['source'] }}}}",
            "--json",
        ],
    )
    validate_contract = mlops_task(
        "validate_contract",
        [
            "validation",
            "run",
            "--month",
            f"{{{{ {RESOLVED}['month'] }}}}",
            "--json",
            "--exit-zero-on-fail",
        ],
    )

    @task.branch
    def route_batch(validation: dict, resolved: dict) -> str:
        """``build_features`` for a validated batch, ``quarantine_and_alert`` for a failed one."""
        from pipeline_logic import validation_route

        branch, row = validation_route(validation, resolved["month"])
        print(f"{row['month']}: {row['status']} -> {row['routed_to']}; branch {branch}")
        return branch

    @task
    def quarantine_and_alert(validation: dict, resolved: dict) -> None:
        """End the run as failed with the reasons (alert AirflowDagRunFailed sends the e-mail)."""
        from airflow.sdk.exceptions import AirflowFailException
        from pipeline_logic import quarantine_message, validation_route

        _, row = validation_route(validation, resolved["month"])
        raise AirflowFailException(quarantine_message(row))

    build_features = mlops_task(
        "build_features",
        ["features", "build", "--month", f"{{{{ {RESOLVED}['month'] }}}}"],
    )

    @task(outlets=[VALIDATED_BATCH])
    def publish_asset(resolved: dict, outlet_events=None) -> dict:  # type: ignore[no-untyped-def]
        """Asset event ``validated-batch`` with ``extra = {month, as_of}``."""
        from pipeline_logic import asset_extra

        extra = asset_extra(resolved["month"], resolved["as_of"])
        outlet_events[VALIDATED_BATCH].extra = extra
        print(f"asset event {ASSET_NAME}: {extra}")
        return extra

    @task.short_circuit(ignore_downstream_trigger_rules=False)
    def pointer_mode(resolved: dict) -> bool:
        """``publish``: go on to ``publish_pointer``; ``skip``: skip it (no GitHub App)."""
        print(f"pointer mode: {resolved['pointer']}")
        return resolved["pointer"] == "publish"

    publish_pointer = mlops_task(
        "publish_pointer",
        ["ingestion", "publish-pointer", "--month", f"{{{{ {RESOLVED}['month'] }}}}"],
    )

    validation = validate_contract.output
    route = route_batch(validation, resolved)
    checked >> ingest_raw >> validate_contract >> route
    route >> [quarantine_and_alert(validation, resolved), build_features]
    build_features >> publish_asset(resolved)
    ingest_raw >> pointer_mode(resolved) >> publish_pointer
