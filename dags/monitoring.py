"""Monitoring DAG ``monitoring`` (brief 3.8, D18, D30 point 3; docs/dags.md).

``resolve_date`` -> ``plan`` -> ``read_plan`` -> ``drift``, ``service_health`` and (only when the
plan names a month) ``performance`` -> ``decide_trigger`` -> (``trigger_training`` |
``no_trigger``).

* Schedule: every day at 02:00 UTC, and after each asset event ``validated-batch``. D44: with
  ``MLOPS_DAG_TIME_SCHEDULES=off`` (test cluster) only the asset event.
* ``date`` is day d: drift on the 7 days before it. Empty: ``as_of`` (the run's day, or the
  replayed day of the asset event).
* ``plan`` (``mlops monitoring plan``) names the newest batch with a feature table and the
  month whose performance check is still to do; ``performance`` runs only for that month.
* ``decide_trigger`` starts ``training`` (I11, ``TriggerDagRunOperator``) with
  ``conf = {batch: newest batch with a feature table, reason: drift | performance |
  drift+performance, as_of}`` when this run's drift report shows significant drift or this run's
  performance report meets the performance condition; ``training`` then decides (cool-down).
* ``service_health`` (``mlops monitoring health``) records the model API's health; it does not
  affect the trigger.
"""

from __future__ import annotations

import os

import pendulum
from airflow.providers.standard.operators.empty import EmptyOperator
from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.sdk import (
    DAG,
    Asset,
    AssetOrTimeSchedule,
    CronTriggerTimetable,
    Param,
    TriggerRule,
    task,
)
from mlops_pod import mlops_task
from pipeline_constants import (
    ASSET_NAME,
    DAG_MONITORING,
    DAG_TRAINING,
    DATE_PATTERN,
    MONITORING_CRON,
    OWNER,
)
from pipeline_logic import time_schedules_enabled

VALIDATED_BATCH = Asset(ASSET_NAME)
DAY = "{{ ti.xcom_pull(task_ids='resolve_date')['date'] }}"

with DAG(
    dag_id=DAG_MONITORING,
    # D44: MLOPS_DAG_TIME_SCHEDULES=off (test cluster) keeps only the asset schedule.
    schedule=(
        AssetOrTimeSchedule(
            timetable=CronTriggerTimetable(MONITORING_CRON, timezone="UTC"),
            assets=[VALIDATED_BATCH],
        )
        if time_schedules_enabled(os.environ)
        else [VALIDATED_BATCH]
    ),
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    default_args={"owner": OWNER, "retries": 0},
    params={
        "date": Param(
            "",
            type="string",
            pattern=f"^$|{DATE_PATTERN}",
            description="Day d, YYYY-MM-DD; empty = as_of",
        ),
        "as_of": Param(
            "",
            type="string",
            pattern=f"^$|{DATE_PATTERN}",
            description="YYYY-MM-DD; empty = the asset event's as_of or the day of the run",
        ),
    },
    tags=["pipeline", "monitoring"],
    doc_md=__doc__,
):

    @task
    def resolve_date(params=None, dag_run=None, triggering_asset_events=None) -> dict:  # type: ignore[no-untyped-def]
        """Check the parameters; day d and as_of of the run."""
        from pipeline_logic import day_of, resolve_monitoring

        extras = [
            dict(event.extra or {})
            for events in (triggering_asset_events or {}).values()
            for event in events
        ]
        resolved = resolve_monitoring(params, extras, run_day=day_of(dag_run.run_after))
        print(f"monitoring inputs: {resolved} (asset events: {extras})")
        return resolved

    plan = mlops_task("plan", ["monitoring", "plan", "--date", DAY])

    @task.branch
    def read_plan(plan_doc: dict, ti=None) -> list[str]:  # type: ignore[no-untyped-def]
        """``drift`` and ``service_health``; ``performance`` too when the plan names a month."""
        from pipeline_logic import plan_branches

        tasks, doc = plan_branches(plan_doc)
        ti.xcom_push(key="performance_month", value=doc["performance_month"])
        print(f"plan: {doc} -> {tasks}")
        return tasks

    drift = mlops_task("drift", ["monitoring", "drift", "--date", DAY])
    performance = mlops_task(
        "performance",
        [
            "monitoring",
            "performance",
            "--month",
            "{{ ti.xcom_pull(task_ids='read_plan', key='performance_month') }}",
        ],
    )
    service_health = mlops_task("service_health", ["monitoring", "health"])

    @task.branch(trigger_rule=TriggerRule.NONE_FAILED)
    def decide_trigger(resolved: dict, ti=None) -> str:  # type: ignore[no-untyped-def]
        """``trigger_training`` when drift or performance is met in this run, else
        ``no_trigger``."""
        from pipeline_logic import plan_branches, trigger_decision

        _, plan_doc = plan_branches(ti.xcom_pull(task_ids="plan"))
        performance_doc = (
            ti.xcom_pull(task_ids="performance") if plan_doc["performance_month"] else None
        )
        branch, payload = trigger_decision(
            plan_doc, ti.xcom_pull(task_ids="drift"), performance_doc, as_of=resolved["as_of"]
        )
        ti.xcom_push(key="conf", value=payload)
        print(f"{branch}: {payload}")
        return branch

    trigger_training = TriggerDagRunOperator(
        task_id="trigger_training",
        trigger_dag_id=DAG_TRAINING,
        conf={
            "batch": "{{ ti.xcom_pull(task_ids='decide_trigger', key='conf')['batch'] }}",
            "reason": "{{ ti.xcom_pull(task_ids='decide_trigger', key='conf')['reason'] }}",
            "as_of": "{{ ti.xcom_pull(task_ids='decide_trigger', key='conf')['as_of'] }}",
        },
        wait_for_completion=False,
    )
    no_trigger = EmptyOperator(task_id="no_trigger")

    resolved = resolve_date()
    resolved >> plan
    branches = read_plan(plan.output)
    branches >> [drift, performance, service_health]
    decision = decide_trigger(resolved)
    [drift, performance, service_health] >> decision
    decision >> [trigger_training, no_trigger]
