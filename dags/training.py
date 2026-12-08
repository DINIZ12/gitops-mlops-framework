"""Training DAG ``training`` (brief 3.8, D11, D19, D30 points 4 and 5; docs/dags.md).

``resolve_batch`` -> ``decide_retrain`` -> ``choose_path`` -> (``skip_and_log`` |
``temporal_split`` -> ``check_split`` -> ``train_baseline`` and ``train_lightgbm`` in parallel
-> ``evaluate_vs_champion`` -> ``quality_gate`` -> ``register_challenger`` ->
``choose_promotion`` -> (``trigger_promotion`` | ``no_promotion``)); ``check_abort`` ->
``abort_run`` after the stages.

* Schedule: the asset ``validated-batch`` (the month of its event is the batch); also started
  by ``monitoring`` (``conf = {batch, reason, as_of}``) and through the REST API. One active
  run at a time.
* Every stage is one ``mlops training ...`` command in a pipeline pod on the MLflow run that
  ``temporal_split`` opens; its run id goes to every later stage. ``train_lightgbm`` uses the
  resource class ``training`` (4 CPUs), every other pod the class ``small``.
* When a stage after ``temporal_split`` fails for good (after its retries), ``abort_run``
  marks the MLflow run FAILED (``mlops training abort``) and the DAG run ends as failed. When
  no run was opened, ``check_abort`` skips ``abort_run``.
* A registered challenger starts ``promotion`` with ``conf = {version}``.
"""

from __future__ import annotations

import pendulum
from airflow.providers.standard.operators.empty import EmptyOperator
from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.sdk import DAG, Asset, Param, TriggerRule, task
from mlops_pod import mlops_task
from pipeline_constants import (
    ASSET_NAME,
    DAG_PROMOTION,
    DAG_TRAINING,
    DATE_PATTERN,
    MONTH_PATTERN,
    OWNER,
)

VALIDATED_BATCH = Asset(ASSET_NAME)
RESOLVED = "ti.xcom_pull(task_ids='resolve_batch')"
RUN_ID = "{{ ti.xcom_pull(task_ids='check_split') }}"
#: Stage tasks after temporal_split whose failure aborts the MLflow run.
STAGES = (
    "check_split",
    "train_baseline",
    "train_lightgbm",
    "evaluate_vs_champion",
    "quality_gate",
    "register_challenger",
)

with DAG(
    dag_id=DAG_TRAINING,
    schedule=[VALIDATED_BATCH],
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    default_args={"owner": OWNER, "retries": 0},
    params={
        "batch": Param(
            "",
            type="string",
            pattern=f"^$|{MONTH_PATTERN}",
            description="YYYY-MM; empty = the month of the asset event",
        ),
        "reason": Param("", type="string", description="Why the run was started (recorded)"),
        "as_of": Param(
            "",
            type="string",
            pattern=f"^$|{DATE_PATTERN}",
            description="YYYY-MM-DD; empty = the asset event's as_of or the day of the run",
        ),
        "seed": Param(
            None,
            type=["null", "integer", "string"],
            description="Search seed; empty = the seed of configs/training.yaml",
        ),
    },
    tags=["pipeline", "training"],
    doc_md=__doc__,
):

    @task
    def resolve_batch(params=None, dag_run=None, triggering_asset_events=None) -> dict:  # type: ignore[no-untyped-def]
        """Check the parameters; batch, as_of, trigger text and seed of the run."""
        from pipeline_logic import day_of, resolve_training

        extras = [
            dict(event.extra or {})
            for events in (triggering_asset_events or {}).values()
            for event in events
        ]
        resolved = resolve_training(params, extras, run_day=day_of(dag_run.run_after))
        print(f"training inputs: {resolved} (asset events: {extras})")
        return resolved

    decide_retrain = mlops_task(
        "decide_retrain",
        [
            "training",
            "decide",
            "--batch",
            f"{{{{ {RESOLVED}['batch'] }}}}",
            "--as-of",
            f"{{{{ {RESOLVED}['as_of'] }}}}",
            "--trigger",
            f"{{{{ {RESOLVED}['trigger'] }}}}",
        ],
    )

    @task.branch
    def choose_path(decision: dict) -> str:
        """``temporal_split`` for ``retrain``, ``skip_and_log`` for ``skip``."""
        from pipeline_logic import decision_branch

        branch, doc = decision_branch(decision)
        print(f"decision {doc['decision']} for {doc['batch']}: {doc['reasons']} -> {branch}")
        return branch

    @task
    def skip_and_log(decision: dict) -> dict:
        """No training: log the reasons (the decision record is stored by ``decide``)."""
        from pipeline_logic import decision_branch

        _, doc = decision_branch(decision)
        summary = {
            "batch": doc["batch"],
            "decision": doc["decision"],
            "reasons": doc["reasons"],
            "record_key": doc.get("record_key"),
            "drift": (doc.get("drift") or {}).get("reason"),
            "performance": (doc.get("performance") or {}).get("reason"),
            "cooldown": (doc.get("cooldown") or {}).get("met"),
        }
        print(f"training skipped: {summary}")
        return summary

    temporal_split = mlops_task(
        "temporal_split",
        [
            "training",
            "split",
            "--batch",
            f"{{{{ {RESOLVED}['batch'] }}}}",
            "--seed",
            f"{{{{ {RESOLVED}['seed'] }}}}",
        ],
    )

    @task
    def check_split(split: dict) -> str:
        """The run id of ``temporal_split`` (checked), for every later stage."""
        from pipeline_logic import split_run_id

        run_id = split_run_id(split)
        print(f"MLflow run {run_id}")
        return run_id

    train_baseline = mlops_task("train_baseline", ["training", "baseline", "--run-id", RUN_ID])
    train_lightgbm = mlops_task(
        "train_lightgbm", ["training", "fit", "--run-id", RUN_ID], resource_class="training"
    )
    evaluate_vs_champion = mlops_task(
        "evaluate_vs_champion", ["training", "evaluate-challenger", "--run-id", RUN_ID]
    )
    quality_gate = mlops_task("quality_gate", ["training", "gate", "--run-id", RUN_ID])
    register_challenger = mlops_task(
        "register_challenger", ["training", "register", "--run-id", RUN_ID]
    )

    @task.branch
    def choose_promotion(registered: dict, ti=None) -> str:  # type: ignore[no-untyped-def]
        """``trigger_promotion`` with the registered version, else ``no_promotion``."""
        from pipeline_logic import promotion_branch, promotion_payload

        branch, version = promotion_branch(registered)
        if version is not None:
            ti.xcom_push(key="conf", value=promotion_payload(version))
        print(f"registered version {version}, gate {registered.get('gate', {}).get('verdict')}")
        return branch

    trigger_promotion = TriggerDagRunOperator(
        task_id="trigger_promotion",
        trigger_dag_id=DAG_PROMOTION,
        conf={"version": "{{ ti.xcom_pull(task_ids='choose_promotion', key='conf')['version'] }}"},
        wait_for_completion=False,
    )
    no_promotion = EmptyOperator(task_id="no_promotion")

    @task(trigger_rule=TriggerRule.ALL_DONE)
    def check_abort(ti=None, dag_run=None) -> str:  # type: ignore[no-untyped-def]
        """Run id to abort when a stage failed for good and a run was opened; else skip."""
        from airflow.sdk.exceptions import AirflowSkipException
        from pipeline_logic import abort_target

        states = ti.get_task_states(
            dag_id=dag_run.dag_id, task_ids=list(STAGES), run_ids=[dag_run.run_id]
        ).get(dag_run.run_id, {})
        split = ti.xcom_pull(task_ids="temporal_split")
        run_id = abort_target(states, split)
        print(f"stage states: {states}; run to abort: {run_id}")
        if run_id is None:
            raise AirflowSkipException("nothing to abort")
        failed = sorted(t for t, s in states.items() if str(s) == "failed")
        ti.xcom_push(key="reason", value=f"airflow task failed: {','.join(failed) or 'upstream'}")
        return run_id

    abort_run = mlops_task(
        "abort_run",
        [
            "training",
            "abort",
            "--run-id",
            "{{ ti.xcom_pull(task_ids='check_abort') }}",
            "--reason",
            "{{ ti.xcom_pull(task_ids='check_abort', key='reason') }}",
        ],
    )

    resolved = resolve_batch()
    decision = decide_retrain.output
    resolved >> decide_retrain
    path = choose_path(decision)
    path >> [skip_and_log(decision), temporal_split]
    run_id = check_split(temporal_split.output)
    run_id >> [train_baseline, train_lightgbm] >> evaluate_vs_champion
    evaluate_vs_champion >> quality_gate >> register_challenger
    choose_promotion(register_challenger.output) >> [trigger_promotion, no_promotion]
    abort = check_abort()
    [run_id, train_baseline, train_lightgbm, evaluate_vs_champion] >> abort
    [quality_gate, register_challenger] >> abort
    abort >> abort_run
