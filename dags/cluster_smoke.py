"""Smoke DAG of the kind cluster: pipeline pods built by ``mlops_pod`` (docs/airflow.md).

No schedule; started through the REST API by ``scripts/cluster_smoke.py airflow``. Tasks:

* ``mlops_info``: ``mlops info --json`` in a pipeline pod (the training image of
  ``pipeline_images.json``); its JSON is the task's XCom;
* ``check_info``: an Airflow task that checks that JSON: a framework version, and the storage
  and MLflow settings that the pod sees are those of ConfigMap ``pipeline-env``;
* ``list_raw_months``: ``mlops ingestion list --json``, a read-only listing of the raw stage
  through the framework with the object-store keys of the pod;
* ``mlflow_registry``: ``mlops registry show``, the registered model read from MLflow.

The pods need the cluster. Compose has no Airflow (decision D31); the Compose platform has
its own check, ``scripts/platform_smoke.py`` (docs/platform.md).
"""

from __future__ import annotations

import pendulum
from airflow.sdk import dag, task
from mlops_pod import mlops_task

#: What a pipeline pod must see (deploy/core/mlops-core/pipeline.yaml, ConfigMap pipeline-env).
CLUSTER_S3_ENDPOINT = "http://seaweedfs.mlops-core.svc.cluster.local:8333"
CLUSTER_MLFLOW_URI = "http://mlflow.mlops-core.svc.cluster.local:5000"


@dag(
    dag_id="cluster_smoke",
    schedule=None,
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    default_args={"owner": "mlops"},
    tags=["platform", "smoke", "kubernetes"],
    doc_md=__doc__,
)
def cluster_smoke() -> None:
    """Pipeline pods: framework info, object store and MLflow from inside the cluster."""
    info = mlops_task("mlops_info", ["info", "--json"])

    @task
    def check_info(result: dict[str, object]) -> dict[str, object]:
        """The pod's ``mlops info``: a framework version and the cluster's settings."""
        problems = []
        if not result.get("mlops_framework"):
            problems.append("no framework version")
        storage = result.get("storage") or {}
        if not isinstance(storage, dict) or storage.get("kind") != "s3":
            problems.append(f"storage is {storage!r}, expected kind s3")
        elif CLUSTER_S3_ENDPOINT not in str(storage.get("location")):
            problems.append(f"storage location {storage.get('location')!r}")
        if result.get("mlflow_tracking_uri") != CLUSTER_MLFLOW_URI:
            problems.append(f"MLflow URI {result.get('mlflow_tracking_uri')!r}")
        if problems:
            raise RuntimeError("; ".join(problems))
        summary = {
            "mlops_framework": result["mlops_framework"],
            "git_commit": result.get("git_commit"),
            "storage": storage,
            "mlflow_tracking_uri": result["mlflow_tracking_uri"],
        }
        print(f"pipeline pod sees: {summary}")
        return summary

    check_info(info.output)
    mlops_task("list_raw_months", ["ingestion", "list", "--json"])
    mlops_task("mlflow_registry", ["registry", "show"])


cluster_smoke()
