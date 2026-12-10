# Airflow on the kind cluster and pipeline pods — operator notes

Milestone M3, work package P2a: Airflow runs in the kind cluster `mlops` and starts every
pipeline step as a pod of the released training image. This file says what is deployed, how a
DAG task becomes a pod, what is checked and what was measured. The cluster itself is described
in `docs/cluster.md`, the monitoring stack in `docs/monitoring-stack.md`. Airflow runs only in
the cluster: the Compose profile `airflow` and the Compose smoke DAG `dags/platform_smoke.py`
were removed in work package P3a (decision D31, `docs/platform.md`).

All timings below were taken on a shared machine: other agents worked on the same Docker
Desktop and the same cluster at the same time (another work package changed the namespaces
`serving` and `argo-rollouts`). Every number comes from a raw file in `reports/cluster/` named
in the text.

## What is deployed

| Object | Where | Source |
|---|---|---|
| Airflow 3.3.2: scheduler (LocalExecutor, with git-sync and log groomer), standalone DAG processor (git-sync, log groomer), API server with UI, StatsD exporter | `mlops-core` | Argo CD Application `airflow`: official chart `airflow` 1.22.0 from `https://airflow.apache.org` with `deploy/kind/airflow-values.yaml` (`deploy/argocd/apps/airflow.yaml`) |
| Database `airflow` and role `airflow` in the cluster's PostgreSQL | `mlops-core` | Job `airflow-db-init` (`deploy/core/mlops-core/airflow-db-init.yaml`, script `airflow-db.sql`), applied with `deploy/core` |
| Service account `pipeline`, ConfigMap `pipeline-env` | `mlops-core` | `deploy/core/mlops-core/pipeline.yaml` |
| Role and RoleBinding `pipeline-rollout-reader` | `serving` | `deploy/core/pipeline-serving-rbac.yaml` |
| Secrets `airflow-metadata`, `airflow-fernet-key`, `airflow-api-secret-key`, `airflow-jwt-secret`, `airflow-admin`, optional `github-app`; key `AIRFLOW_DB_PASSWORD` in `postgres-credentials` | `mlops-core` | `scripts/cluster_bootstrap.py` (step `secrets`) from `deploy/.env` |
| ServiceMonitor `airflow-statsd`, PrometheusRule `airflow`, dashboard "Airflow" (uid `mlops-airflow`) | `monitoring` | Application `monitoring-config` (`monitoring/targets/airflow.yaml`, `monitoring/rules/airflow.yaml`, `monitoring/dashboards/airflow.json`) |

Images, each pinned by tag and digest: `apache/airflow:3.3.2-python3.13@sha256:e9982ad3...`
(the stock image, the same as the CI stage `dag-integrity`; the framework is never installed in
it), `quay.io/prometheus/statsd-exporter:v0.30.0@sha256:378cb79c...`,
`registry.k8s.io/git-sync/git-sync:v4.4.2@sha256:3089d978...`, and for the XCom sidecar of the
pipeline pods `alpine:3.24.1@sha256:28bd5fe8...` (set in the Airflow connection
`mlops_kubernetes`, because the provider takes the sidecar image only from there).

Choices of the values file:

- **LocalExecutor**: tasks run as processes of the scheduler pod (`parallelism` 4). A pod task's
  process only waits for its pod, so the scheduler limit (1.5 CPU, 1.5 GiB) does not have to
  cover the pipeline work.
- **No persistent volume.** DAG files come from Git; task logs are written in the scheduler pod
  (an `emptyDir`) and are **lost when the scheduler pod restarts**, together with the logs of
  the DAG processor. The run history, task states and XComs stay in PostgreSQL. A pipeline pod's
  own output is in its task log; a failed pod is kept (`kubectl -n mlops-core logs <pod> -c
  base`).
- **Triggerer off.** No task defers: a pod task blocks its scheduler process until the pod ends,
  which is enough for steps of minutes; deferrable operators would need one more long-running
  pod (the triggerer) for no gain at this scale.
- **Login**: FAB auth manager, one user with role Admin created by the Job `airflow-create-user`
  from the Secret `airflow-admin`; no anonymous access. The API answers an unauthenticated call
  with 401.
- **No Helm hooks.** The migration Job is an Argo CD `Sync` hook and the user Job a `PostSync`
  hook (`hook-delete-policy: BeforeHookCreation`, no TTL, so Argo CD replaces them and never sees
  them vanish). Both run again on every sync that changes the rendered objects (seen on
  2026-12-08 13:18 when the StatsD mapping changed). The broker-URL Secret of the chart (a Helm
  pre-install hook) is not created: `data.brokerUrlSecretName` names `airflow-metadata`.
- **git-sync**: `https://github.com/DINIZ12/gitops-mlops-framework.git`, folder `dags/`, every
  60 s, depth 1. Its revision is the Application's: the Application sets the Helm parameters
  `dags.gitSync.ref` and `dags.gitSync.branch` (git-sync v4 takes the deprecated branch variable
  before `ref`, so both are set) to the same value as `targetRevision`; `main` in Git, and
  `cluster_bootstrap.py --revision <ref>` sets all three.
- **Requests and limits** on every container (scheduler 200m/512Mi to 1.5 CPU/1.5 GiB, DAG
  processor 100m/256Mi to 1 CPU/768Mi, API server 200m/512Mi to 1 CPU/1 GiB, StatsD 10m/32Mi to
  200m/128Mi, git-sync and log groomers small, both Jobs 200m/512Mi to 1 CPU/1 GiB).
- **API server on NodePort 30881**, host `http://127.0.0.1:18081`.

## Secrets (brief D25)

No password is written into a URI or a shell string in a manifest. `cluster_bootstrap.py`
builds the metadata connection
`postgresql://airflow:<password>@postgres.mlops-core.svc.cluster.local:5432/airflow?sslmode=disable`
in Python with every character of user and password percent-encoded
(`urllib.parse.quote(..., safe="")`) and stores it in the Secret `airflow-metadata` (key
`connection`). A unit test round-trips a password with `@ : / % # ? & = $`, both quotes, a space
and a non-ASCII letter through `urlsplit` and SQLAlchemy's `make_url`; the cluster's own
password contains `@ : / % # ' " ? $`, and the migration, the scheduler and the API server work
with it. The database Job passes the password to `psql` as an environment variable and quotes
it with `format('%L')`; it runs `psql` directly, without a shell. New keys of `deploy/.env`
(names only in `deploy/.env.example`): `AIRFLOW_DB_PASSWORD`, `AIRFLOW_ADMIN_USER`,
`AIRFLOW_ADMIN_PASSWORD`, `AIRFLOW_FERNET_KEY` (checked to be 32 bytes of URL-safe base64),
`AIRFLOW_API_SECRET_KEY`, `AIRFLOW_JWT_SECRET` (64 characters or more, see the issue log), and
the optional `GITHUB_APP_CLIENT_ID` and `GITHUB_APP_PRIVATE_KEY_FILE`. A missing required key
stops the bootstrap with the names of all missing keys.

**GitHub App (promotion pull requests).** With both optional keys set, the bootstrap reads the
PEM file (checked to be a private key; its content is never logged) and creates the Secret
`mlops-core/github-app` with `client-id`, `private-key-file`
(`/var/run/secrets/mlops/github-app/private-key.pem`) and `private-key.pem`. A pipeline pod gets
`MLOPS_GITHUB_APP_CLIENT_ID` and `MLOPS_GITHUB_APP_PRIVATE_KEY_FILE` from it and the key as a
read-only file at that path (all `optional`, so pods start without it). With neither key the
bootstrap goes on, deletes an old Secret and reports "disabled"; one key without the other is an
error. On the cluster today no App key is configured: the smoke check reports `promotion
disabled`. The tests use a key generated in the test.

## Pipeline pods

`dags/mlops_pod.py::mlops_task(task_id, [<mlops arguments>], resource_class="small"|"training")`
returns a KubernetesPodOperator that runs one `mlops` command:

- image: `training` of `dags/pipeline_images.json` (git-sync delivers it with the DAGs; read
  when the DAG file is parsed), refused unless it is `<repository>@sha256:<digest>`;
- namespace `mlops-core`, service account `pipeline`, in-cluster configuration through the
  connection `mlops_kubernetes` (environment variable in the values file, no secret in it);
- environment: ConfigMap `pipeline-env` (`MLOPS_STORAGE_KIND=s3`, `MLOPS_S3_ENDPOINT_URL`,
  `MLOPS_MLFLOW_TRACKING_URI`, `MLOPS_PUSHGATEWAY_URL`, `MLOPS_LOG_LEVEL`,
  `MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD=false`, `AWS_ENDPOINT_URL`), keys from the Secret
  `s3-credentials` (`MLOPS_S3_*` and `AWS_*` names), and the optional GitHub App above;
- the shell text is a constant: `mlops "$@" > /airflow/xcom/return.json; ...; exit "$rc"`. The
  command and every templated value arrive as separate arguments (`"$@"`) or environment
  variables, never inside the shell text. The command's stdout (its JSON result) becomes the
  XCom `return_value`; the exit code of `mlops` is the pod's;
- resource classes: `small` requests 250m/256Mi, limits 1 CPU/1 GiB; `training` requests 1
  CPU/1 GiB, limits 4 CPU/1.5 GiB. Training memory comes from the measured peak RSS of the
  container trainings, 811-855 MB (`docs/e2e.md`, "Cost, batch 2023-12 in the container"), and
  the 1.5 GiB limit of the Compose trainer (`docs/platform.md`). The `small` request covers the
  measured peak RSS of the three smoke commands (below: 152.1, 165.2 and 181.4 MiB); the 1 GiB
  limit is head room for the monthly steps. The footprint of a pipeline run on 9 December 2026
  (`reports/cluster/footprint-pipeline-final-20261209T092741Z.json`, working set sampled every
  5 s, container `base` of each task pod) has no memory sample of `ingest_raw` and
  `validate_contract` (`samples: 0`) and one of `build_features` (37.2 MiB), so the
  peak memory of the validation and feature steps in a pod is still not measured. Highest samples
  of other `small` steps: `drift` 305.7 MiB, `performance` 471.3 MiB, `evaluate_vs_champion`
  416.5 MiB, `publish_pointer` 118.9 MiB; `train_lightgbm` (class `training`) 640.5 MiB;
- two retries, one minute apart; startup timeout 600 s (first image pull);
- non-root: user and group 10001 (user `mlops` of `docker/training/Dockerfile`),
  `runAsNonRoot`, seccomp `RuntimeDefault`; the base container and the XCom sidecar drop every
  capability and forbid privilege escalation;
- the pod is deleted after success and kept after a failure (`delete_succeeded_pod`).

Only the standard library is imported at module level; Airflow and the Kubernetes client are
imported inside `mlops_task`. The plain-data functions are unit-tested without Airflow
(`tests/dags/test_mlops_pod.py`); the DAG check (`tests/dags/check_dags.py`, CI stage
`dag-integrity`) builds the operators in the pinned Airflow image.

**RBAC.** `pipeline` may only `get` the Rollout `model-api` and `list` ReplicaSets in `serving`
(the Role applies before the Argo Rollouts CRD exists); it reads no Secret and creates no pod.
The scheduler's account (chart Role `airflow-pod-launcher-role`, `mlops-core` only) may create,
list, get, watch, patch and delete pods, read pod logs, exec into pods and list events; it
cannot create pods in other namespaces or read Secrets. `patch`, `list` and `events` are more
than "create, watch, logs, exec, delete": the operator patches a label on a finished pod and
lists pods and events to find and report them.

**Smoke DAG** `dags/cluster_smoke.py` (`cluster_smoke`, no schedule): `mlops_info` (`mlops info
--json` in a pod), `check_info` (an Airflow task: a framework version, storage kind `s3` at the
in-cluster endpoint, the in-cluster MLflow URI), `list_raw_months` (`mlops ingestion list
--json`, read-only listing of the raw stage with the pod's keys) and `mlflow_registry` (`mlops
registry show`). Its pods need the cluster. (When this was measured, `dags/platform_smoke.py`
was still the Compose smoke DAG; it was removed with the Compose Airflow in P3a.) The cluster's `raw` bucket holds no month (the stored data is in the host's `data/`
folder), so `list_raw_months` returns `[]`. (Since work package P2b the seed step of
`scripts/cluster_bootstrap.py` stores 2023-09..2023-12 in the cluster's buckets.)

**Pipeline DAGs** `ingestion`, `training`, `monitoring` and `promotion` (work package P2b): see
`docs/dags.md`, with the cluster runs of 2026-12-08.

**Test-cluster settings of P2b** (`deploy/kind/airflow-values.yaml`):
- `MLOPS_DAG_TIME_SCHEDULES=off` (decision D44): the pipeline DAGs have no time schedule here;
  asset events and manual runs start them (`docs/dags.md`).
- `[core] dags_are_paused_at_creation = False`: new DAGs start unpaused after a rebuild.
- `[core] hostname_callable = airflow.utils.net.get_host_ip_address`: a task records the
  scheduler pod's IP as its host, so the API server can fetch the log from the scheduler's log
  server (port 8793). Before, it recorded the pod name, which has no DNS record, and the API
  answered "Could not read served logs". Logs are still lost when the scheduler pod is
  replaced (no log volume). The same file can also be read directly: `kubectl -n mlops-core
  exec deploy/airflow-scheduler -c scheduler -- cat
  /opt/airflow/logs/dag_id=<dag>/run_id=<run>/task_id=<task>/attempt=<n>.log`.

## Checks

`uv run python scripts/cluster_smoke.py airflow --out <file>` runs only the Airflow checks; the
full `smoke` runs them after its other checks.

| Check | What it asserts |
|---|---|
| `airflow_application` | Application `airflow` Synced and Healthy at the head of its own `targetRevision` on GitHub; the git-sync parameters and the git-sync variables of scheduler and DAG processor equal that revision |
| `airflow_login` | `GET /api/v2/dags` without a token is refused (401), a wrong password gets no token (401), the admin login gets a JWT (201); `/api/v2/version`, `/api/v2/monitor/health` |
| `airflow_dags` | the DAG list holds `cluster_smoke`; `/api/v2/importErrors` is empty |
| `airflow_smoke_run` | unpause, start a run through the REST API, wait for the final state (pods polled every second); state `success`; the XCom of `mlops_info` is the expected JSON; every pod ran `training` of `pipeline_images.json` at the synced commit and its image ID has that digest; one pod per pod task |
| `airflow_pipeline_rbac` | 14 `kubectl auth can-i` answers for `pipeline` and `airflow-scheduler` (for example `pipeline` cannot list or get Secrets or create pods; the scheduler cannot create pods in `serving`) |
| `airflow_statsd` | the Prometheus target of the StatsD exporter is up; the DAG-run count of `cluster_smoke` grows by the run just made |
| `airflow_promotion` | Secret `github-app` present: "enabled" (key names only), else "promotion disabled" |

`airflow-alert --dag-id <dag>` runs a DAG that always fails and measures until
`AirflowDagRunFailed` fires and its e-mail is in Mailpit (below). `footprint` reports the Airflow
pods separately (`airflow` in the report).

## Metrics, alerts and dashboard

The StatsD exporter (port `statsd-scrape`, 9102) is scraped every 30 s through the ServiceMonitor
`airflow-statsd` (job label `statsd`). Names used here, as Airflow 3.3.2 sends them (checked on
the exporter's `/metrics` on 2026-12-08): `airflow_dagrun_duration{dag_id}` (successful runs,
summary with `_count`), `airflow_dagrun_failed{dag_id}` (failed runs),
`airflow_ti_finish{dag_id,task_id,state}` (mapping added in the values file),
`airflow_task_duration{dag_id,task_id}`, `airflow_scheduler_heartbeat`,
`airflow_dag_processor_heartbeat`. Airflow 3.3 sends no `ti_failures` counter.

- `AirflowDagRunFailed` (warning, label `dag_id`): a run of the DAG failed in the last 15 minutes.
  The expression also catches the first failure of a DAG, whose series has no earlier sample
  (`(increase(...[15m]) > 0) or (series unless series offset 15m)`).
- `AirflowSchedulerDown` (critical): no scheduler heartbeat for 3 minutes (`rate == 0` or no
  series), for 2 minutes.

promtool tests: `monitoring/tests/airflow.test.yaml` (first failure fires at once and stops after
15 minutes, a later failure of a known DAG fires again, heartbeat stop, running scheduler, no
series). Dashboard "Airflow": scheduler and DAG-processor heartbeats per minute, DAG runs by
state per DAG, median DAG-run duration, task failures per DAG and task, median task duration.
Run and failure counts are counted since the exporter pod started (a change of the StatsD
mapping restarts it).

## Measurements of 2026-12-08 (shared machine)

Done by hand on the shared cluster (the bootstrap was not run); what was created is listed in
"How it was set up" below.

**Application healthy** (`application-airflow-m3p2a-20261208.json`, bootstrap function
`step_platform_apps` limited to `airflow`, `--revision m3-airflow-platform`, commit `d4792b6`):
101.08 s from apply to Synced and Healthy at the head commit, a first install that pulled the
Airflow image (661,017,994 bytes; about 50 s "including waiting" per pod in the events). The
sync operation ran from 13:11:24 to 13:13:19 UTC; the migration Job took 67 s (13:11:27 to
13:12:34), the user Job 13 s and ended 13:13:14, after the Application was already Healthy
(`airflow-first-sync-jobs-m3p2a-20261208.json`). The database Job ran in 3 s (13:10:56 to
13:10:59), 4.69 s from `kubectl apply` to `complete`; run again it printed `ALTER ROLE`,
`REVOKE`, `GRANT` and no `CREATE` (idempotent). Pointing `monitoring-config` at the branch took
4.68 s (`application-monitoring-config-m3p2a-20261208.json`).

**Smoke checks**: all seven passed in three runs (`airflow-smoke-m3p2a-20261208.json`,
`-run2.json`, `-run3.json`): unauthenticated 401, wrong password 401, login 201, Airflow
`3.3.2`, metadatabase, scheduler and DAG processor `healthy`, DAG list `cluster_smoke`,
`platform_smoke` (removed later in P3a), no import error, every pod on
`ghcr.io/diniz12/mlops-training@sha256:fd7e99f8...` with the same image ID, all 14 permission
answers as expected, StatsD target up, `promotion disabled`. The XCom of `mlops_info` held
`mlops_framework` `0.2.0`, storage `DataStore(s3:http://seaweedfs.mlops-core.svc.cluster.local:8333)`,
MLflow `http://mlflow.mlops-core.svc.cluster.local:5000`, image commit `a1328275`.

**Smoke DAG run** (seconds; pod times have one-second resolution):

| | run 1 | run 2 | run 3 |
|---|---:|---:|---:|
| situation | first pull of the training image by the node | image cached; first run after a scheduler restart | image cached, warm scheduler |
| trigger to final state (script) | 59.89 | 25.23 | 12.13 |
| DAG run duration (Airflow) | 57.13 | 22.63 | 9.60 |
| pod task duration (3 tasks, in parallel) | 54.13-54.25 | 19.38-19.49 | 7.67-7.79 |
| task start to pod created | about 12 | about 12 | about 1 |
| pod created to `mlops` started | 32-33 | 1 | 1 |
| `mlops` command | 2-3 | 2-3 | 2 |
| `mlops` ended to task ended | about 6-8 | about 3-4 | about 4 |
| `check_info` (Airflow task) | 0.96 | 1.16 | 0.67 |

So a pod task costs about 5-6 s on top of its command once image and scheduler are warm (about
1 s from task start to pod, about 1 s pod start, about 4 s from the end of the command to the end
of the task, which covers reading the XCom from the sidecar and deleting the pod; not broken down
further). In the first run after a scheduler (re)start the time from task start to pod creation
was about 12 s instead of about 1 s (not broken down further), and the first pull of the training
image by the node added about 31 s. The DAG-run count of `cluster_smoke` reached
Prometheus 14.14 s after the check started polling in run 3 (count 0 before, 1 after; the
exporter had restarted with the new mapping before).

**Memory of the smoke commands** (`pipeline-command-memory-m3p2a-20261208.json`; the training
image run with `docker run` in the network namespace of the kind node, against the cluster's
services; one run each): `mlops info --json` 152.1 MiB peak RSS, `mlops ingestion list --json`
165.2 MiB, `mlops registry show` 181.4 MiB.

**Failed-run alert to e-mail** (`airflow-alert-m3p2a-20261208.json`): an always-failing DAG
`alert_drill_fail` (one Python task that raises, no retry) was committed to the branch
`m3-airflow-platform` only (commit `2d6905e`) and removed by the next commit (`edd2840`); it was
never on `main`. The DAG appeared 60.31 s after the drill started (git-sync period). The run
failed in 1.09 s (13:19:08.806 to 13:19:09.897 UTC). After the script had seen the failed state:
metric `airflow_dagrun_failed_count{dag_id="alert_drill_fail"}` in Prometheus after 20.1 s, alert
firing after 52.23 s, e-mail in Mailpit after 52.24 s. The e-mail reached Mailpit at
13:20:00.798 UTC, 50.9 s after the run ended: subject `[FIRING:1] AirflowDagRunFailed
(alert_drill_fail monitoring/kube-prometheus-stack-prometheus warning)`, from
`alertmanager@mlops.local`, to `operator@mlops.local`. The e-mail was left in Mailpit.

**Idle footprint** (`footprint-idle-m3p2a-20261208.json`, 120 s, 5 s interval, started 13:21:06
UTC, 6 s after the third smoke run ended; other work packages were active on the cluster):
the Airflow pods together 1082.0 MiB working set and 15.13 % of one core on average: scheduler
462.0 MiB / 6.74 %, API server 309.6 MiB / 0.25 %, DAG processor 299.7 MiB / 7.84 %, StatsD
exporter 10.7 MiB / 0.30 % (container sums per pod, git-sync and log groomers included).
Namespace `mlops-core` in total 1888.9 MiB / 17.62 %; node container 7359.97 MiB mean (peak
7485.4) and 50.07 % CPU mean (peak 132.23).

A second idle measurement (`footprint-idle-m3p2a-20261208-run2.json`, 120 s, 5 s interval,
started 13:25:43 UTC, 4 min 43 s after the third smoke run ended) gave almost the same for
Airflow: 1081.5 MiB / 14.55 % (scheduler 460.2 MiB / 6.51 %, API server 309.7 MiB / 0.24 %, DAG
processor 299.5 MiB / 7.51 %, StatsD exporter 12.1 MiB / 0.29 %); `mlops-core` 1908.0 MiB /
18.39 %; node 7329.19 MiB mean (peak 7552.0), 79.81 % CPU mean (peak 187.82), with 46.55 % of
it in `serving`, where another work package was working.

## How it was set up on the shared cluster (2026-12-08)

The cluster `mlops` was not rebuilt and the bootstrap was not run. By hand, in this order:

1. `deploy/.env` of the worktree got the six new keys with random values (generated in a
   script, never printed); the JWT key was later replaced by an 86-character one.
2. Secrets with the bootstrap's own `build_secrets`, applied with `kubectl apply`: only
   `postgres-credentials` (after checking that its existing keys keep their values; the new key
   is `AIRFLOW_DB_PASSWORD`) and the five `airflow-*` Secrets. No `github-app` Secret (no key).
3. From `kubectl kustomize deploy/core`, only the new objects: ServiceAccount `pipeline`,
   ConfigMap `pipeline-env`, ConfigMap `airflow-db-init-<hash>`, Job `airflow-db-init`
   (`mlops-core`), Role and RoleBinding `pipeline-rollout-reader` (`serving`). The Job was run a
   second time (delete, apply) to check that it is idempotent.
4. Application `airflow` with `step_platform_apps` (revision `m3-airflow-platform`), then
   Application `monitoring-config` the same way on the same branch.
5. After the JWT key change: `kubectl apply` of the Secret `airflow-jwt-secret` and deletion of
   the scheduler and API-server pods (recreated by their Deployments).
6. Refresh annotations on `airflow` and `monitoring-config` to sync new commits at once.

Both Applications still track `m3-airflow-platform` (and git-sync follows it); they go back to
`main` with `cluster_bootstrap.py` or by applying `deploy/argocd/apps/airflow.yaml` and
`monitoring-config.yaml` as committed once the branch is merged.
