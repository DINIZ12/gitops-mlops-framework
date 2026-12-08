"""Promotion DAG ``promotion`` (brief 3.8, D17, D23, D30 point 8; docs/dags.md).

``resolve_version`` -> ``open_pull_request`` -> ``after_open`` -> (``already_deployed`` |
``wait_merge`` -> ``after_merge`` -> (``not_merged`` | ``wait_rollout`` -> ``after_rollout`` ->
(``finalize`` | ``revert`` -> ``release_failed``))).

* No schedule: started by ``training`` (I13, ``conf = {version}``) or through the REST API.
  One active run at a time.
* ``open_pull_request`` (``mlops promotion open --check-deployed-first``): a version that the
  values file on ``main`` already serves ends the run at ``already_deployed``.
* ``wait_merge``: the GitHub App merges on a green ``CI result`` (mode ``auto``, up to 1 h) or
  the owner merges (mode ``manual``, up to 24 h). ``not_merged`` ends the run as failed for
  ``checks_failed`` and as success for ``closed`` (the owner rejected it).
* ``wait_rollout`` watches the Argo Rollouts canary; healthy -> ``finalize`` (``@champion``
  moves, approver = who merged); aborted, or ``wait_rollout`` failed for good (time-out) ->
  ``revert`` (revert pull request) -> ``release_failed`` ends the run as failed (e-mail).
"""

from __future__ import annotations

from datetime import timedelta

import pendulum
from airflow.providers.standard.operators.empty import EmptyOperator
from airflow.sdk import DAG, Param, TriggerRule, task
from mlops_pod import mlops_task
from pipeline_constants import (
    DAG_PROMOTION,
    MERGE_TIMEOUT_S,
    OWNER,
    PROMOTION_MODES,
    ROLLOUT_TIMEOUT_S,
    WAIT_MARGIN_S,
)

RESOLVED = "ti.xcom_pull(task_ids='resolve_version')"
PR = "{{ ti.xcom_pull(task_ids='after_open', key='pr') }}"

with DAG(
    dag_id=DAG_PROMOTION,
    schedule=None,
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    default_args={"owner": OWNER, "retries": 0},
    params={
        "version": Param(
            None,
            type=["null", "integer", "string"],
            description="Registered model version to release (required)",
        ),
        "mode": Param(
            "",
            type="string",
            enum=["", *PROMOTION_MODES],
            description="auto | manual; empty = the mode of configs/promotion.yaml",
        ),
    },
    tags=["pipeline", "promotion"],
    doc_md=__doc__,
):

    @task
    def resolve_version(params=None) -> dict:  # type: ignore[no-untyped-def]
        """Check the parameters: an integer version and the merge mode."""
        from pipeline_logic import resolve_promotion

        resolved = resolve_promotion(params)
        print(f"promotion inputs: {resolved}")
        return resolved

    open_pull_request = mlops_task(
        "open_pull_request",
        [
            "promotion",
            "open",
            "--version",
            f"{{{{ {RESOLVED}['version'] }}}}",
            "--check-deployed-first",
        ],
    )

    @task.branch
    def after_open(opened: dict, resolved: dict, ti=None) -> str:  # type: ignore[no-untyped-def]
        """``already_deployed`` or ``wait_merge`` (with the pull-request number)."""
        from pipeline_logic import open_branch

        branch, pr = open_branch(opened, resolved["version"])
        ti.xcom_push(key="pr", value=pr)
        print(f"open: {opened.get('status')} (pull request {pr}) -> {branch}")
        return branch

    already_deployed = EmptyOperator(task_id="already_deployed")

    wait_merge = mlops_task(
        "wait_merge",
        ["promotion", "wait-merge", "--pr", PR, "--mode", f"{{{{ {RESOLVED}['mode'] }}}}"],
        # the command waits up to merge_timeout_seconds (manual: 24 h); a retry would wait again
        retries=0,
        execution_timeout=timedelta(seconds=max(MERGE_TIMEOUT_S.values()) + WAIT_MARGIN_S),
    )

    @task.branch
    def after_merge(merged: dict, ti=None) -> str:  # type: ignore[no-untyped-def]
        """``wait_rollout`` when merged, else ``not_merged`` with the reason."""
        from pipeline_logic import merge_branch

        branch, info = merge_branch(merged)
        for key, value in info.items():
            ti.xcom_push(key=key, value=value)
        print(f"merge: {info} -> {branch}")
        return branch

    @task
    def not_merged(ti=None) -> str:  # type: ignore[no-untyped-def]
        """Fail for ``checks_failed`` (e-mail); success for ``closed`` (rejected by the owner)."""
        from airflow.sdk.exceptions import AirflowFailException
        from pipeline_logic import not_merged_fails

        reason = ti.xcom_pull(task_ids="after_merge", key="reason")
        if not_merged_fails(reason):
            raise AirflowFailException(f"promotion pull request not merged: {reason}")
        print(f"promotion pull request closed without merge ({reason})")
        return str(reason)

    wait_rollout = mlops_task(
        "wait_rollout",
        [
            "promotion",
            "wait-rollout",
            "--version",
            f"{{{{ {RESOLVED}['version'] }}}}",
            "--merged-at",
            "{{ ti.xcom_pull(task_ids='after_merge', key='merged_at') }}",
        ],
        # a time-out is final (revert); the command's own limit is rollout.timeout_seconds
        retries=0,
        execution_timeout=timedelta(seconds=ROLLOUT_TIMEOUT_S + WAIT_MARGIN_S),
    )

    @task.branch(trigger_rule=TriggerRule.ALL_DONE)
    def after_rollout(ti=None, dag_run=None) -> str | None:  # type: ignore[no-untyped-def]
        """``finalize`` (healthy) or ``revert`` (aborted, or ``wait_rollout`` failed for good);
        nothing when ``wait_rollout`` did not run."""
        from pipeline_logic import rollout_branch

        state = ti.get_task_states(
            dag_id=dag_run.dag_id, task_ids=["wait_rollout"], run_ids=[dag_run.run_id]
        )[dag_run.run_id]["wait_rollout"]
        doc = ti.xcom_pull(task_ids="wait_rollout") if str(state) == "success" else None
        branch = rollout_branch(state, doc)
        print(f"wait_rollout {state}: {doc and doc.get('result')} -> {branch}")
        return branch

    finalize = mlops_task(
        "finalize",
        ["promotion", "finalize", "--version", f"{{{{ {RESOLVED}['version'] }}}}", "--pr", PR],
    )
    revert = mlops_task("revert", ["promotion", "revert", "--pr", PR])

    @task(trigger_rule=TriggerRule.ALL_DONE)
    def release_failed(ti=None, dag_run=None) -> None:  # type: ignore[no-untyped-def]
        """End the run as failed after a revert (alert AirflowDagRunFailed sends the e-mail)."""
        from airflow.sdk.exceptions import AirflowFailException, AirflowSkipException

        state = ti.get_task_states(
            dag_id=dag_run.dag_id, task_ids=["revert"], run_ids=[dag_run.run_id]
        )[dag_run.run_id]["revert"]
        if str(state) == "skipped":
            raise AirflowSkipException("no revert in this run")
        raise AirflowFailException(f"release of the model version failed; revert task {state}")

    resolved = resolve_version()
    resolved >> open_pull_request
    after_open(open_pull_request.output, resolved) >> [already_deployed, wait_merge]
    after_merge(wait_merge.output) >> [not_merged(), wait_rollout]
    wait_rollout >> after_rollout() >> [finalize, revert]
    revert >> release_failed()
