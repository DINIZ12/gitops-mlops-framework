"""TEMPORARY test DAG of work package P2a: always fails (alert drill of AirflowDagRunFailed).

Exists only on the test branch m3-airflow-platform for one drill
(``scripts/cluster_smoke.py airflow-alert``) and is removed by the next commit; never on main.
"""

from __future__ import annotations

import pendulum
from airflow.sdk import dag, task


@dag(
    dag_id="alert_drill_fail",
    schedule=None,
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    catchup=False,
    default_args={"owner": "mlops", "retries": 0},
    tags=["test", "alert-drill"],
)
def alert_drill_fail() -> None:
    """One task that raises."""

    @task
    def fail_on_purpose() -> None:
        raise RuntimeError("alert drill: this task fails on purpose")

    fail_on_purpose()


alert_drill_fail()
