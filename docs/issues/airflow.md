# Issues: Airflow on the kind cluster and pipeline pods (work package P2a)

Format: Stage, Detected, Cause, Resolution, Verification. Only problems that were met.

### The DAG check could not import the pod helper next to the DAG file
- Stage: implementation / tests.dags.check_dags (CI stage dag-integrity)
- Detected: the first run of `tests/dags/check_dags.py` in `apache/airflow:3.3.2-python3.13` after `dags/mlops_pod.py` was added: `FAIL import error in platform_smoke.py: ModuleNotFoundError: No module named 'mlops_pod'` (the smoke DAG was then in that file).
- Cause: the checker used `DagBag`, which does not put the DAG folder on `sys.path`. Airflow 3's DAG processor parses a DAG bundle with `BundleDagBag`, which appends the bundle folder to `sys.path`; so the import works in Airflow but not in the check.
- Resolution: the checker parses with `BundleDagBag(dag_folder=..., bundle_path=<folder>)`, as the DAG processor does.
- Verification: the next run: `"dag_ids": ["cluster_smoke", "platform_smoke"], ... "problems": [], "status": "pass"`.

### The provider import was charged to the first DAG file and came close to the parse limit
- Stage: implementation / tests.dags.check_dags
- Detected: with the pod helper, the checker reported `"platform_smoke.py": 4.236` s against the 5 s limit per file, before 0.085 s; in the image, importing `airflow.providers.cncf.kubernetes.operators.pod` took about 1.8 s after 1.9 s for the Kubernetes client (one timing run).
- Cause: the first file that builds a KubernetesPodOperator pays the one-off import of the provider and the Kubernetes client; every later file finds them loaded. The scheduler's DAG processor imports them once per process as well.
- Resolution: the checker imports the provider modules once before it times the files and reports that time separately as `provider_import_seconds`; the 5 s limit per file stays.
- Verification: `"parse_seconds": {"cluster_smoke.py": 0.137, "mlops_pod.py": 0.009, "platform_smoke.py": 0.012}, ... "provider_import_seconds": 9.104, "status": "pass"` (timings on a shared machine).

### The Compose smoke DAG may not import the pod helper
- Stage: implementation / dags
- Detected: `uv run pytest -q` failed `tests/platform/test_platform_files.py::test_smoke_dag_is_valid_python_without_pipeline_imports` after the cluster smoke DAG was added to `dags/platform_smoke.py`: the test allows only `__future__`, `os`, `pendulum`, `airflow` and `requests` anywhere in that file, and the new DAG imported `mlops_pod`.
- Cause: `platform_smoke.py` is the Compose smoke DAG (docs/platform.md); the test keeps it free of anything outside the stock image.
- Resolution: the cluster smoke DAG is its own file, `dags/cluster_smoke.py`; `dags/platform_smoke.py` is unchanged, so the Compose smoke works as documented. The test is outside this work package and was not changed.
- Verification: the test passes again; the DAG check parses both DAGs (`"dag_ids": ["cluster_smoke", "platform_smoke"]`).

### Git would check out the new SQL file with CRLF line endings
- Stage: implementation / deploy.core
- Detected: `git add` warned `in the working copy of 'deploy/core/mlops-core/airflow-db.sql', LF will be replaced by CRLF the next time Git touches it`.
- Cause: `.gitattributes` forces LF only for listed file types; `*.sql` was not one. The file goes into a ConfigMap built by kustomize from the working copy and is run by `psql` in a Linux container, where a CR would end up in the variable names of `\getenv`.
- Resolution: `.gitattributes` forces LF for `*.sql` and for `dags/*.json`.
- Verification: `git add --renormalize .` changed no file; `grep -c $'\r'` finds no CR in `airflow-db.sql` or `dags/pipeline_images.json`.
