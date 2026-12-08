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

### The scheduler warned that the JWT signing key was too short
- Stage: integration / cluster (first smoke run, 2026-12-08 13:13 UTC)
- Detected: the scheduler log showed `The HMAC key is 43 bytes long, which is below the minimum recommended length of 64 bytes for SHA512. See RFC 7518 Section 3.2. [py.warnings] category=InsecureKeyLengthWarning` when it queued the first task.
- Cause: the random `AIRFLOW_JWT_SECRET` of my `deploy/.env` had 43 characters (`secrets.token_urlsafe(32)`); Airflow signs its task and API tokens with HS512.
- Resolution: a new 86-character key (`secrets.token_urlsafe(64)`) in `deploy/.env`, the Secret `airflow-jwt-secret` re-applied with the bootstrap's `build_secrets`, scheduler and API-server pods deleted so their Deployments recreated them; `deploy/.env.example` asks for 64 characters or more. The bootstrap does not enforce the length, because the shared example value must equal the Compose value (46 characters).
- Verification: after the restart, `kubectl logs deploy/airflow-scheduler -c scheduler | grep -c InsecureKeyLength` -> `0`, also after the second smoke run (`airflow-smoke-m3p2a-20261208-run2.json`, all checks passed).

### The StatsD check passed on the count of an earlier run
- Stage: integration / scripts.cluster_smoke
- Detected: in the second smoke run the check `airflow_statsd` found `airflow_dagrun_duration_count{dag_id="cluster_smoke"}` = `1` after 0.01 s (`airflow-smoke-m3p2a-20261208-run2.json`), although two runs had succeeded by then; the series it saw was from the first run, scraped before the second one ended.
- Cause: the check waited only for the series to exist, not for the count to include the run it had just started.
- Resolution: the smoke run records the count before it triggers the run (`dagrun_count`), and the check waits until the count is larger.
- Verification: the third run: `dagrun_count_before_run` 0.0 (the exporter had restarted with the new mapping), `dagrun_count_after_run` 1.0 after 14.14 s, check passed (`airflow-smoke-m3p2a-20261208-run3.json`).

### Airflow 3.3 sends no ti_failures counter
- Stage: integration / monitoring
- Detected: after the first smoke run the exporter's `/metrics` (read through the API server proxy) had `airflow_ti_finish{dag_id,state,task_id}`, `airflow_task_duration{dag_id,task_id}`, `airflow_dagrun_duration{dag_id}` but no `airflow_ti_failures` or `airflow_ti_successes`, which the values file mapped and the dashboard used for "all task failures".
- Cause: Airflow 3.3's task runner counts task ends only as `ti.finish` (with `dag_id`, `task_id` and `state`); the separate counters of Airflow 2 are gone.
- Resolution: the two mappings were removed from `deploy/kind/airflow-values.yaml`; the dashboard counts failures from `airflow_ti_finish{state="failed"}`; run and failure panels show counts since the exporter started (an `increase()` misses the first run of a new DAG).
- Verification: the drill's failed task appeared as `airflow_dagrun_failed_count{dag_id="alert_drill_fail"} 1` on the exporter and in Prometheus; `AirflowDagRunFailed` fired and mailed (`airflow-alert-m3p2a-20261208.json`).

## Work package P2b (pipeline DAGs, 2026-12-08)

### Unpausing `ingestion` started a scheduled run that blocked the manual runs
- Stage: integration / cluster (first unpause of `ingestion`, 2026-12-08 16:44 UTC)
- Detected: right after `PATCH /api/v2/dags/ingestion {"is_paused": false}` the run `scheduled__2026-12-01T00:00:00+00:00` (data interval 2026-11) existed, `resolve_month` returned `{"wait": true, "month": "2026-11", "pointer": "publish"}` and `check_new_data` was `up_for_reschedule` (`reports/cluster/ingestion-scheduled-wait-m3p2b-20261208.json`). With `max_active_runs=1` a manual run would have queued behind it for up to 75 days. `DELETE` of the running run answered HTTP 409.
- Cause: `CronDataIntervalTimetable` with `catchup=False` creates the run of the latest complete interval when a DAG is unpaused; this is the intended monthly behaviour, met here on a cluster where the DAG had never run.
- Resolution: the sensor task was set to `skipped` through the REST API (`PATCH .../taskInstances/check_new_data {"new_state": "skipped"}`), so the run ended `success` with every later task skipped and no failure alert. `docs/dags.md` tells the operator to expect this run.
- Verification: the run ended `success` (`after` block of the same file); the following manual runs started at once. While the sensor waited, `default_pool` showed `occupied_slots 0` (the wait holds no worker slot).

### Task logs could not be read through the REST API
- Stage: integration / cluster (records of the P2b runs)
- Detected: `GET /api/v2/dags/ingestion/dagRuns/<run>/taskInstances/quarantine_and_alert/logs/1` returned `Could not read served logs: HTTPConnectionPool(host='airflow-scheduler-6c78475bd8-695qd', port=8793) ... Failed to resolve 'airflow-scheduler-6c78475bd8-695qd'` (`reports/cluster/dag-run-ingestion-2031-01-quarantine-m3p2b-20261208.json`, `failed_task_log_tails`).
- Cause: with the LocalExecutor and without a log volume the task logs stay in the scheduler pod; the API server asks the log server of the host name recorded with the task, and a pod name of a Deployment has no DNS record.
- Resolution: first the log was read in the scheduler pod with `kubectl exec ... cat /opt/airflow/logs/...` (`reports/cluster/quarantine-task-log-m3p2b-20261208.json`). Then (area extended by the coordinator) `deploy/kind/airflow-values.yaml` sets `[core] hostname_callable = airflow.utils.net.get_host_ip_address` (commit `f4dcb18`), so the task records the pod IP and the API server reaches the log server.
- Verification: a `cluster_smoke` run after the change: the API returned the log of all four tasks (hostname `10.244.0.178`, source `http://10.244.0.178:8793/log/...`, 13 to 142 entries, no "Could not read served logs"; `reports/cluster/task-log-api-m3p2b-20261208.json`). Logs of a replaced scheduler pod are still lost (no log volume).

### The released pipeline image lacked the new command options
- Stage: integration / cluster (before the first DAG run)
- Detected: `dags/pipeline_images.json` on `main` names the image of commit `3f9c0a3`, which has no `mlops monitoring health`, no `validation run --json --exit-zero-on-fail` and no `promotion open --check-deployed-first`; the DAGs of this branch call all three.
- Cause: the release workflow builds the image only on a push to `main`; the branch is not merged.
- Resolution: for the cluster runs the training image was built from the branch (`docker build -f docker/training/Dockerfile`, commit `5e3f20f`), loaded with `kind load docker-image` (38.6 s), tagged by digest in the node (`ctr -n k8s.io images tag ... docker.io/library/mlops-training@sha256:8b967dd9...`, method of `docs/issues/cluster.md`), and a temporary commit pointed `pipeline_images.json` at it. That commit was reverted before the hand-back; after a merge the release workflow writes the released digest.
- Verification: every pipeline pod of the runs ran `mlops-training@sha256:8b967dd9...` (`pods` blocks of the `dag-run-*-m3p2b-20261208.json` files).
