# Local Kubernetes platform (kind) — operator notes

Milestone M2 says "the serving API is deployed to the local cluster". This file describes the
kind cluster `mlops`, how one script rebuilds it from nothing, how Argo CD deploys the model
API and (from M3) the monitoring stack from Git, and what was measured on it. The monitoring
stack itself (rules, dashboards, alert e-mail) is described in `docs/monitoring-stack.md`. The
Compose stack (`docs/platform.md`) keeps running
next to it; the two share no containers, volumes, networks or host ports.

## What runs where

| Namespace | Objects | Source |
|---|---|---|
| `mlops-core` | PostgreSQL 17 (StatefulSet + 2 Gi PVC), SeaweedFS 4.51 with S3 gateway (StatefulSet + 10 Gi PVC; identity file from the Secret `seaweedfs-s3-config`), bucket Job, MLflow 3.18.0 tracking server (Deployment), Airflow database Job, service account `pipeline` and ConfigMap `pipeline-env` of the pipeline pods | `deploy/core` (kustomize, applied by the bootstrap) |
| `mlops-core` | Airflow 3.3.2 (scheduler with LocalExecutor, DAG processor, API server, StatsD exporter; DAGs by git-sync from `dags/`), Secrets `airflow-*`, pipeline pods of DAG tasks | Argo CD Application `airflow` (chart `airflow` 1.22.0 with `deploy/kind/airflow-values.yaml`); see `docs/airflow.md` |
| `argocd` | Argo CD v3.6.3: application controller, repo server, API server with web UI, Redis (ApplicationSet controller at 0 replicas; no Dex, no notifications) | Helm chart argo-cd 10.20.2 with `deploy/argocd/values.yaml` (installed by the bootstrap) |
| `serving` | model API (Argo Rollouts `Rollout` with canary analysis + HorizontalPodAutoscaler + NodePort Service + canary Service + ServiceMonitor + AnalysisTemplates), Secret `predictions-writer` | `deploy/charts/model-api` + `deploy/kind/model-api-values.yaml`, synced by Argo CD (Application `argocd/model-api`) |
| `monitoring` | Prometheus Operator, Prometheus, Alertmanager, Grafana, kube-state-metrics, Pushgateway, Mailpit, alert rules and dashboards; Secret `grafana-admin` | Argo CD Applications `kube-prometheus-stack`, `pushgateway`, `mailpit`, `monitoring-config` (`deploy/argocd/apps`) |
| `kube-system` | (besides the kind system pods) metrics-server | Argo CD Application `metrics-server` |
| `argo-rollouts` | Argo Rollouts v1.10.2 controller (1 replica, dashboard off, metrics with ServiceMonitor; Pod Security `restricted`) | namespace from `deploy/core/namespaces.yaml`; Argo CD Application `argo-rollouts` (chart argo-rollouts 2.43.12 with `deploy/kind/argo-rollouts-values.yaml`) |

**Airflow** (M3 work package P2a) runs in `mlops-core` and starts every pipeline step as a pod
of the released training image (service account `pipeline`, which may only read the Rollout
`model-api` and list ReplicaSets in `serving`). The cluster's PostgreSQL has the databases
`mlflow` and `airflow`. Details, checks and measurements: `docs/airflow.md`.

Buckets (Job `create-buckets`): `raw`, `validated`, `quarantine`, `features`, `reference`,
`predictions`, `monitoring`, `tlc-mirror`, `mlflow-artifacts`, `dvc-store`. Object-store
identities: the full-access key of `deploy/.env` (`S3_ACCESS_KEY_ID`); `predictions-writer`
(write and list in `predictions` only, Secret `serving/predictions-writer` with
`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION`); anonymous read and list on
`tlc-mirror` only, so a pod reads the TLC files with plain HTTP from
`http://seaweedfs.mlops-core.svc.cluster.local:8333/tlc-mirror/trip-data/green_tripdata_YYYY-MM.parquet`
(GET and HEAD with `Content-Length`, `ETag`, `Last-Modified`). A month is put there with
`scripts/publish_mirror.py` (below). The identities other than the full-access key come from
the identity file `s3.json` in the Secret `mlops-core/seaweedfs-s3-config`, which the bootstrap
builds from `deploy/.env`; its sha256 is an annotation of the SeaweedFS pod template, so a new
key restarts SeaweedFS.

The core services use the same images (pinned by digest), versions and settings as Compose:
MLflow with one worker, `MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false`, proxied artefacts in
`s3://mlflow-artifacts`, a Host-header allow-list that covers the in-cluster names
(`mlflow`, `mlflow.mlops-core`, `...svc`, `...svc.cluster.local`) and `127.0.0.1`/`localhost`
with any port; the kubelet probes send `Host: localhost`. Every container has CPU/memory
requests and limits. MLflow waits for PostgreSQL in an init container (see the issue log).

## Endpoints (host, `127.0.0.1` only)

| Service | URL | NodePort | Credentials |
|---|---|---|---|
| MLflow UI / API | http://127.0.0.1:15000 | 30500 | none |
| S3 gateway | http://127.0.0.1:18333 | 30833 | `S3_ACCESS_KEY_ID` / `S3_SECRET_ACCESS_KEY` in `deploy/.env` |
| model API | http://127.0.0.1:18000 | 30800 | none |
| Argo CD web UI / API (plain HTTP) | http://127.0.0.1:18080 | 30880 | user `admin`, generated initial password (below) |
| Grafana | http://127.0.0.1:13000 | 30300 | `GRAFANA_ADMIN_USER` / `GRAFANA_ADMIN_PASSWORD` in `deploy/.env`; anonymous access off |
| Prometheus UI / API | http://127.0.0.1:19090 | 30990 | none |
| Mailpit (web UI and API of the alert mailbox) | http://127.0.0.1:18025 | 30825 | none (local SMTP sink) |
| Airflow UI / REST API | http://127.0.0.1:18081 | 30881 | `AIRFLOW_ADMIN_USER` / `AIRFLOW_ADMIN_PASSWORD` in `deploy/.env` (FAB login; the API takes a JWT from `POST /auth/token`) |

Alertmanager and the Pushgateway have no host port; the smoke script reads them through the
API server (`kubectl get --raw /api/v1/namespaces/monitoring/services/<svc>:<port>/proxy/...`),
an operator with `kubectl --context kind-mlops -n monitoring port-forward`. The Prometheus
Service also has a second port (8080, the config reloader) with a NodePort chosen by Kubernetes;
it is not mapped to the host.

The Argo CD admin password is generated at install time and kept only in the Secret
`argocd-initial-admin-secret`; the bootstrap prints this command, never the password:

```powershell
# PowerShell
[Text.Encoding]::UTF8.GetString([Convert]::FromBase64String((kubectl --context kind-mlops -n argocd get secret argocd-initial-admin-secret -o jsonpath="{.data.password}")))
```

```sh
# Git Bash
kubectl --context kind-mlops -n argocd get secret argocd-initial-admin-secret -o jsonpath="{.data.password}" | base64 -d; echo
```

Use `127.0.0.1`, not `localhost`: Windows tries `::1` first and these ports are bound on IPv4
only, which costs about 2 s per new connection (`docs/issues/platform.md`). In the cluster:
`http://mlflow.mlops-core.svc.cluster.local:5000`, `http://seaweedfs.mlops-core:8333`,
`postgres.mlops-core:5432`, `http://kube-prometheus-stack-prometheus.monitoring:9090`,
`http://kube-prometheus-stack-alertmanager.monitoring:9093`, `http://pushgateway.monitoring:9091`,
`mailpit.monitoring:1025` (SMTP). kubectl context: `kind-mlops` (the bootstrap restores your previous
current context, so always pass `--context kind-mlops`).

## Rebuild, re-run, delete

```sh
uv run python scripts/cluster_bootstrap.py --mirror ../tlc-mirror   # from nothing, or re-run (idempotent)
uv run python scripts/cluster_bootstrap.py --revision feat/x   # the Application tracks a pushed branch
uv run python scripts/cluster_bootstrap.py --skip-train        # never train; the registry must have @champion
uv run python scripts/cluster_bootstrap.py --destroy           # delete the cluster (and its volumes)
uv run python scripts/cluster_smoke.py smoke --expect-version 1
uv run python scripts/cluster_smoke.py alert-mail              # test alert -> e-mail in Mailpit
uv run python scripts/publish_mirror.py --mirror ../tlc-mirror --months 2023-09..2023-12 --misc
```

`deploy/.env` needs every key of `deploy/.env.example`; the `secrets` step stops before it
changes anything and names the missing keys (an existing `deploy/.env` from M2 lacks
`PREDICTIONS_WRITER_ACCESS_KEY_ID`, `PREDICTIONS_WRITER_SECRET_ACCESS_KEY`, `GRAFANA_ADMIN_USER`
and `GRAFANA_ADMIN_PASSWORD`: add them with values of your own).

`scripts/publish_mirror.py` uploads files of a local TLC mirror to the bucket `tlc-mirror` (keys
as in the mirror: `trip-data/green_tripdata_YYYY-MM.parquet`, `misc/...`) through the host port
with the full-access key. `--months` takes a range `2023-09..2023-12` or a list
`2023-09,2023-11`, `--misc` adds the zone lookup CSV and the shapefile ZIP, `--remove MONTH`
deletes a month's file. Every object carries the sha256 of its file as metadata; a file whose
object has the same size and sha256 is not sent again. Everything is checked before the first
upload (a missing file: exit 2, nothing uploaded). One JSON document goes to stdout.

The seed step works on the host against the cluster's stores only (object store
`http://127.0.0.1:18333` with the full-access key of `deploy/.env`, MLflow
`http://127.0.0.1:15000`); it neither reads nor writes the local `data/` folder. Each month
2023-09..2023-12 without a feature table in the bucket `features` is ingested from the local TLC
mirror (`--mirror <dir>` or the environment variable `TLC_MIRROR`; DVC pushes to `dvc-store`),
validated and turned into a feature table; a month already there is left alone, and without
missing months no mirror is needed. A month that fails the contract stops the step. Without
`@champion` the step then trains batch 2023-12 against these stores and runs `bootstrap-champion`
(which publishes the reference data to the bucket `reference`); with a champion it runs only
`mlops monitoring publish-reference --version <champion>`, which writes nothing when the
reference data exist. `--skip-train` still seeds the data but never trains.

Steps, each timed in `reports/cluster/bootstrap-<UTC>.json`: `preflight` (tools; copies
`deploy/.env.example` to the git-ignored `deploy/.env` if missing) -> `cluster` (`kind create
cluster --config deploy/kind/cluster.yaml`, skipped if it exists) -> `images` (build
`mlops-mlflow:kind-<sha>` with `--provenance=false` and `kind load` it, skipped when the node
already has the same image id; the model API image is NOT built or loaded) -> `secrets`
(builds every Secret from `deploy/.env` first and stops with the names of missing keys, then
applies the namespaces and the Secrets `postgres-credentials`, `s3-credentials`,
`seaweedfs-s3-config` in `mlops-core`, `predictions-writer` in `serving`, `grafana-admin` in
`monitoring`, the Airflow Secrets `airflow-metadata` (connection URI built with escaping),
`airflow-fernet-key`, `airflow-api-secret-key`, `airflow-jwt-secret`, `airflow-admin` and, only
with both GitHub App keys, `github-app` in `mlops-core`) -> `core` (delete the finished bucket
and Airflow database Jobs, `kubectl apply -k` on a temporary overlay that sets the MLflow image
tag and the sha256 annotation of the identity file, wait for everything, the Job
`airflow-db-init` included) -> `seed` (data of 2023-09..2023-12 into the cluster stores; only
if MLflow has no `@champion`: `mlops training run --batch 2023-12` on the host against the
cluster's stores, then `mlops registry bootstrap-champion --version <n>`; see above) -> `argocd` (`helm upgrade --install argocd
oci://ghcr.io/argoproj/argo-helm/argo-cd --version 10.20.2 -n argocd -f
deploy/argocd/values.yaml --wait`, then `rollout status` of every Argo CD workload and
`/healthz` of the UI) -> `platform-apps` (below) -> `application` (see below) -> `smoke`. Flags: `--skip-build` and `--tag`
(MLflow image only), `--mirror <dir>`, `--skip-train`, `--retrain`, `--skip-deploy` (no `argocd`, `platform-apps`,
`application`, `smoke`), `--skip-smoke`, `--revision <ref>` (default `main`; sets `targetRevision` of every source of this repository in
all seven Applications, and the git-sync revision of `airflow`), `--reference <run.json>` (compare
MAE and booster sha256 with a host run), `--test-helm-parameter NAME=VALUE` (test only, model-API
Application only, see "GitOps with Argo CD"). Every wait has a timeout and fails with the last observed state.

The `platform-apps` step applies, in this order, the Applications `metrics-server`,
`kube-prometheus-stack`, `pushgateway`, `airflow`, `mailpit` and `monitoring-config` from
`deploy/argocd/apps` (with `targetRevision: <--revision>` on the sources of this repository;
the chart versions stay pinned), requests a refresh and waits (at most 900 s each) until each is
`Synced` and `Healthy` with every source of this repository at the head commit of
`--revision`, before it applies the next one. The order matters: kube-prometheus-stack installs
the CRDs (`ServiceMonitor`, `PrometheusRule`) that the Pushgateway chart, `monitoring-config`
and the model API chart use; `airflow` needs the database Job of `core` and its Secrets, and its
git-sync parameters `dags.gitSync.ref` / `dags.gitSync.branch` get the same `--revision`. The report keeps per Application the chart, repository and
version, the repository paths, sync status, health and the seconds from "applied" to "Synced and
Healthy".

The `application` step reads `deploy/kind/model-api-values.yaml` as committed at the head of
`--revision` on GitHub (`git ls-remote`, then `raw.githubusercontent.com` at that commit, so
the check sees what Argo CD will see, not the local checkout). The `model.version` in it must
exist in the registry (missing: the step fails with a clear message); a version that exists but
is not `@champion` is only a warning in the report. Then it applies
`deploy/argocd/apps/model-api.yaml` with `targetRevision: <--revision>`, removes any
parameter override left from a test, requests a refresh (annotation
`argocd.argoproj.io/refresh=normal`) and waits (at most 900 s) until the Application is `Synced`
and `Healthy` at that commit, the Rollout is fully released (`rollout_settled`) and every pod runs
`<image.repository>@<image.digest>` of the values file. The report keeps the Argo CD chart and
application version, sync status, health, synced revision, the seconds from "Application
applied" to "Synced and Healthy with all replicas ready", and the image the pod runs.

The node image is the default of kind v0.33.0, pinned by digest:
`kindest/node:v1.37.0@sha256:a1ed56cf...ae5`. Because etcd was very slow in the shared Docker
Desktop VM (leader leases lost, controller restarts), `deploy/kind/cluster.yaml` runs etcd
with `unsafe-no-fsync=true` and gives the scheduler and controller manager 60 s / 40 s leader
leases. This is acceptable only because the cluster is disposable and rebuilt by script;
PostgreSQL and SeaweedFS data on the PVCs still use normal syncs. kubectl on this machine is
v1.34.1 against a v1.37 server (outside the +/-1 skew policy); every command used here worked.

## Model API chart (`deploy/charts/model-api`)

Since M3 (work package P1b) the workload is an Argo Rollouts `Rollout` with the pod template
inline (the same pods as the former Deployment) and a canary strategy with analysis; releases,
analysis, autoscaler and drills are described in `docs/releases.md`. With
`autoscaling.enabled` (kind values) a HorizontalPodAutoscaler (1-4 replicas, 70 % CPU) owns the
replica count and the chart renders no `replicas`. The kind values also switch the prediction
log to the object store (`predictionLogSink: s3`, bucket `predictions`, key of the Secret
`predictions-writer`, writer id = pod name). The rest of this section describes the pod, which
is unchanged: Service (NodePort when `service.nodePort` is set). Values: `image.repository`,
`image.tag`, `image.digest` (when set the pod uses `repository@sha256:...`), `model.name`,
`model.version` (required; `values.schema.json` accepts only an integer >= 1 and the template
refuses anything that is not a number, so `champion`/`latest` cannot be deployed),
`mlflow.trackingUri`, `replicaCount`, `logLevel`, resources, probes. Probes: startup `/ready`
(5 s x 60 = 5 min for the model download), readiness `/ready`, liveness `/health`. Canary
steps with `maxUnavailable: 0`, `maxSurge: 1` and a 5 s preStop sleep. Pod security: non-root
uid 10001, read-only root file system with `emptyDir` on `/tmp` and `/app/logs`, all
capabilities dropped, no privilege escalation, seccomp `RuntimeDefault`,
`automountServiceAccountToken: false`. The `serving` namespace enforces the Pod Security
Standard `restricted`; the smoke test shows the running pod is admitted (a server-side dry-run
relabel gives no warning) and a privileged pod is rejected (`Forbidden: violates PodSecurity
"restricted:latest"`). `deploy/kind/model-api-values.yaml` holds the kind settings.

Checks: `helm lint deploy/charts/model-api --set model.version=1` (needs a version: without it
lint only warns, `helm template`/`install` fail), `helm template ... | kubectl --context
kind-mlops apply --dry-run=server -f -`, and `uv run pytest tests/deploy` (renders the chart and
the kustomization). Raw outputs: `reports/cluster/chart-lint.txt`,
`reports/cluster/chart-dry-run-server.txt`.

## GitOps with Argo CD

**What a deployment is.** Git holds the desired state of the model API: the chart
`deploy/charts/model-api` and one environment values file, `deploy/kind/model-api-values.yaml`
(`image.repository`, `image.digest`, `model.version`). A deployment is:

1. a change to an image input is merged to `main`;
2. `release.yml` builds, pushes and scans `ghcr.io/diniz12/mlops-model-api:<sha>` and opens a
   pull request (GitHub App) that writes `image.repository`/`image.digest` into the values
   file; the pull request merges itself when `CI result` is green (`docs/ci.md`, "Release");
3. Argo CD polls `main` (every 60 s, no jitter), renders the chart with the values file and
   syncs: the Rollout releases the new digest as a canary with analysis (`docs/releases.md`). The node pulls the
   public image from GHCR; nothing is loaded into the node for the API.

Promoting another model version is the same: a pull request that changes `model.version`. A
change made by hand in the cluster is reverted (`selfHeal: true`) and objects removed from Git
are deleted (`prune: true`). Nobody runs `helm` against the `serving` namespace.

**Installation** (`deploy/argocd/values.yaml`, chart argo-cd 10.20.2 = Argo CD v3.6.3; the
version is the constant `ARGOCD_CHART_VERSION` in `scripts/cluster_bootstrap.py`, and
`tests/deploy/test_argocd.py` keeps every mention equal): application controller, repo server,
API server with web UI (`server.insecure`, plain HTTP, NodePort 30880 = host
`127.0.0.1:18080`), Redis; Dex and notifications off; the ApplicationSet controller has no
switch in the chart and runs with 0 replicas. The repository is the public HTTPS URL
`https://github.com/DINIZ12/gitops-mlops-framework.git`, without credentials.
`timeout.reconciliation: 60s`, `timeout.reconciliation.jitter: 0s`.

Requests / limits per container (CPU, memory):

| Container | requests | limits |
|---|---|---|
| application controller | 100m, 256Mi | 500m, 640Mi |
| repo server | 50m, 128Mi | 500m, 512Mi |
| repo server init `copyutil` | 10m, 32Mi | 100m, 64Mi |
| API server | 50m, 128Mi | 300m, 256Mi |
| Redis | 20m, 32Mi | 100m, 128Mi |
| `redis-secret-init` (pre-install hook Job) | 10m, 32Mi | 100m, 64Mi |
| ApplicationSet controller (0 replicas) | 10m, 32Mi | 100m, 128Mi |

Sum of the limits of the four running pods: 1.4 CPU, 1536 MiB; counting the init container,
the hook Job and the ApplicationSet controller too: 1.7 CPU, 1792 MiB (bound: 2 CPU, 2 GiB).

**Pod Security and network.** All Argo CD pods run under the Pod Security Standard
`restricted` (non-root, no privilege escalation, all capabilities dropped, seccomp
`RuntimeDefault`), so the `argocd` namespace enforces `restricted` like `serving`; the smoke
check `pod_security_argocd` confirms it with a server-side dry-run relabel and a rejected
privileged pod. `deploy/core` has no NetworkPolicy, so nothing restricts `argocd` or `serving`.
The chart's own NetworkPolicies (ingress only: who may reach the repo server, Redis and the
controller metrics; the API server is open) stay on; Argo CD's egress (DNS, the Kubernetes API,
HTTPS to github.com, image pulls) is not restricted, so no policy had to be added.

**The Application** (`deploy/argocd/apps/model-api.yaml`): `repoURL` above,
`targetRevision: main`, `path: deploy/charts/model-api`, release name `model-api`,
`helm.valueFiles: ["../../kind/model-api-values.yaml"]` (relative to the chart path), no inline
values or parameters; destination in-cluster, namespace `serving` (created by `deploy/core`,
`CreateNamespace=false`); `syncPolicy.automated` with `prune` and `selfHeal`, 3 retries with
back-off.

**Testing a branch.** `--revision <branch>` creates the Application with that
`targetRevision`; the branch must be pushed (Argo CD and the values check read GitHub, not the
local checkout). The committed manifest always says `main`. `--test-helm-parameter NAME=VALUE`
puts a Helm parameter override on the Application object (never in Git); it exists only for
tests and is recorded as `test_only_helm_parameters` in the report. A later run without it
removes it.

**Drills** (`scripts/cluster_smoke.py`). With `selfHeal: true` Argo CD would revert a
`helm upgrade`, so `self-heal` and `rollout` set a temporary Helm parameter override on the
Application (`spec.source.helm.parameters`, `kubectl patch`): `autoscaling.minReplicas` for the
drill (since M3; before, `replicaCount`), `logLevel` for the release. Each change is timed from
the patch until Argo CD has synced it and the Rollout is fully released. The override is removed at the end, also when the drill
fails, and the drill waits until the Application is `Synced` and `Healthy` again; the report has
the override and `"removed": true`. The rollout "rollback" is the removal of the `logLevel`
override, i.e. the return to the state in Git. `gitops-drift` changes the autoscaler by hand
(since M3: `kubectl patch hpa`, `maxReplicas` = Git value + 2, because the replica count now
belongs to the autoscaler; before, `kubectl scale` of the Deployment) and measures the seconds
until Argo CD has put the Git value back; it fails after `--limit` (default 180 s). All three run the
same client as before (one prediction every 100 ms on a new connection, 2 s timeout).

`smoke` checks, besides MLflow, S3 and the API: the Application is `Synced` and `Healthy`; its
synced revision is the head of the tracked revision on GitHub (`git ls-remote`); every model API
pod runs exactly `<image.repository>@<image.digest>` of the values file at that commit; the
version served by `/version` and `/v1/predict` equals `model.version` of that file (or the
test-only override when one is set, named in the report) and `--expect-version` when given; that
version exists in the registry (whether it is `@champion` is reported, not required); Pod
Security of `serving` and `argocd`. These are the ten checks of M2. From M3 it also checks:
`platform_applications` (the five other Applications `Synced` and `Healthy` at the same head
commit), `prometheus` (`/-/ready`, every model API pod is a target with health `up`, targets
counted per job), `alertmanager` (`/-/ready` through the API server, Prometheus has an active
Alertmanager), `grafana` (`/api/health`; `/api/search` answers 401 without login and with a
wrong password; the admin login of `deploy/.env` lists the dashboards `mlops-model-api` and
`mlops-cluster-resources`), `pushgateway` (a test metric pushed through the API server appears
in Prometheus, is deleted from the Pushgateway and disappears from Prometheus), `mailpit_api`,
`metrics_server` (`kubectl top pods -n serving` and `kubectl top node`), `predictions_writer`
(the key writes and lists in `predictions`; writing to `raw` and `tlc-mirror`, listing `raw` and
reading from `predictions` are refused; the test object is deleted), `tlc_mirror_anonymous` (a
short-lived restricted pod in `mlops-core` with the MLflow image reads a test object of
`tlc-mirror` with plain HTTP HEAD and GET, no key: status 200, `Content-Length`, `ETag`,
`Last-Modified`, same content; listing `tlc-mirror` works; reading or listing `raw` and writing
to `tlc-mirror` answer 403) and `pod_security_monitoring` (`baseline`).

`alert-mail` posts one test alert (`alertname` `MlopsAlertMailDrill<id>`, label `drill_id`) to
Alertmanager's `/api/v2/alerts` through a `kubectl port-forward` opened for the drill (the API
server proxy cannot be used for this POST: `kubectl create --raw` sends no Content-Type, see
`docs/issues/cluster.md`), polls the Mailpit API every 0.5 s for
the `[FIRING` e-mail, checks subject, sender `alertmanager@mlops.local`, recipient
`operator@mlops.local` and that the body names the drill id, then resolves the alert (`endsAt`
= now) and waits for the `[RESOLVED` e-mail; it records the seconds from the POST to the e-mail
for both and deletes exactly the e-mails it found (fails after `--limit`, default 180 s per
e-mail). `footprint` now also sums the containers per namespace (`namespaces` in the report).

## From Deployment to Rollout (M3 work package P1b, 2026-12-08; shared machine)

The running cluster was moved once from the Deployment to the Rollout without a rebuild.
Before the Application `model-api` was pointed at the new chart, the live Deployment was
annotated by hand with `argocd.argoproj.io/sync-options=PruneLast=true`, so Argo CD deleted it
only after the Rollout's pod was ready (`reports/cluster/migration-rollout-m3p1b-20261208.json`:
Rollout pod ready 15.23 s after the patch, Deployment pod terminating at 45.14 s, Application
`Synced Healthy` after 47.12 s; the request client of that record did not run). This was a
one-off aid: `PruneLast=true` is NOT a permanent sync option of the Application, because a
cluster built from nothing has no Deployment to replace. The bootstrap now applies the
Application `argo-rollouts` (Rollout CRDs, controller) last among the platform Applications and
before `model-api`, and waits for the Rollout instead of the Deployment.

## Airflow on the cluster (M3 work package P2a, 2026-12-08; shared machine)

Added by hand to the running cluster (not rebuilt; the bootstrap code paths were called from a
Python snippet, see `docs/airflow.md`, "How it was set up"), on the branch `m3-airflow-platform`.
Raw files (new, in `reports/cluster/`): `application-airflow-m3p2a-20261208.json`,
`application-monitoring-config-m3p2a-20261208.json`,
`airflow-first-sync-jobs-m3p2a-20261208.json`, `airflow-smoke-m3p2a-20261208.json`
(`-run2`, `-run3`), `airflow-alert-m3p2a-20261208.json`,
`pipeline-command-memory-m3p2a-20261208.json`, `footprint-idle-m3p2a-20261208.json` (`-run2`).
Other agents used the same machine and cluster at the time.

- Application `airflow` Synced and Healthy 101.08 s after it was applied (first install, Airflow
  image pulled); the admin user Job ended 5 s before the sync operation finished.
- `cluster_smoke.py airflow`: all seven checks passed in three runs. Smoke DAG run 57.13 s with
  the first pull of the training image, 22.63 s on a just restarted scheduler, 9.60 s warm; a
  warm pod task took 7.67-7.79 s for a 2 s `mlops` command.
- Failed-run alert: e-mail `[FIRING:1] AirflowDagRunFailed (alert_drill_fail ...)` in Mailpit
  50.9 s after the run of a test-only always-failing DAG ended.
- Idle: the Airflow pods together 1082.0 MiB working set and 15.13 % of one core
  (`footprint-idle-m3p2a-20261208.json`; the second idle measurement is in `docs/airflow.md`).

## Rebuild with the monitoring stack (M3 work package P1a, 2026-12-08; shared machine)

The cluster was deleted (`--destroy`) and rebuilt from nothing on the branch
`m3-platform-monitoring` (commit `1fa7b8c`), with `MLOPS_STORAGE_ROOT` set to the main
checkout's `data` folder and `--reference
reports/e2e-20261208-run2/host-reference-run_2023-12.json` (main checkout). Other agents worked
in other git worktrees of the repository at the same time, so these timings come from a shared
machine. Raw files (new, in `reports/cluster/`): `bootstrap-20261208T120311Z.json`,
`train-2023-12-20261208T120311Z.json`, `smoke-20261208T120311Z.json`,
`alert-mail-m3p1a-20261208.json`, `footprint-idle-m3p1a-20261208.json`,
`self-heal-r1-m3p1a-20261208.json`, `rollout-m3p1a-20261208.json`,
`gitops-drift-m3p1a-20261208.json`, `control-plane-m3p1a-20261208.json`,
`smoke-after-drills-m3p1a-20261208.json`.

**Bootstrap** (`ok`, 740.4 s in total):

| step | seconds |
|---|---:|
| preflight | 1.18 |
| cluster | 35.96 |
| images | 33.67 |
| secrets | 0.85 |
| core | 46.41 |
| seed (training 308.98, `bootstrap-champion` 3.51) | 315.13 |
| argocd | 41.5 |
| platform-apps | 149.22 |
| application | 33.43 |
| smoke | 83.03 |

The seed trained and registered version 1; MAE of variant (a) `2.668716115371728`, variant (b)
`3.384195994803117`, B0 `4.113162097943934`, 2,996 / 2,029 trees and the booster sha256 of both
variants are identical to the host reference run (`identical_mae: true`,
`identical_booster: true`). The data folder had the same 499 files, bytes and newest
modification time before and after the run.

Seconds from "Application applied" to "Synced and Healthy" (every source of this repository at
`1fa7b8c`):

| Application | chart / path | seconds |
|---|---|---:|
| metrics-server | metrics-server 3.14.0 | 37.43 |
| kube-prometheus-stack | kube-prometheus-stack 94.4.0 | 77.99 |
| pushgateway | prometheus-pushgateway 3.11.2 | 22.4 |
| mailpit | `deploy/charts/mailpit` | 6.98 |
| monitoring-config | `monitoring` | 2.61 |
| model-api | `deploy/charts/model-api` (to Synced, Healthy and all replicas ready) | 32.12 |

**Smoke** (`smoke-20261208T120311Z.json`, again after the drills in
`smoke-after-drills-m3p1a-20261208.json`): all 20 checks passed both times. The model API pod
was an `up` target 25.06 s after the smoke step began, with the label
`mlops_framework_model_version="1"`; a pushed test metric reached Prometheus after 14.09 s and
was gone 30.18 s after its deletion; Grafana answered 401 without login and with a wrong
password and listed both dashboards for the admin; the predictions-writer key was refused
(`AccessDenied`) for writing to `raw` and `tlc-mirror`, listing `raw` and reading from
`predictions`; the probe pod read the test object of `tlc-mirror` anonymously (HEAD and GET 200,
`Content-Length` 56, `ETag`, `Last-Modified`) and got 403 for `raw` and for a write.

**Alert e-mail** (`alert-mail-m3p1a-20261208.json`): the firing e-mail was in Mailpit 10.2 s
after the POST (group_wait 10 s), the resolved e-mail 60.06 s after the resolve (group_interval
1 min); subject `[FIRING:1] MlopsAlertMailDrill<id> ...`, sender and recipient as configured,
both test messages deleted. The first attempt failed before any e-mail was sent (issue log).

**Drills** (same client as before: one prediction every 100 ms, 2 s timeout):

- `self-heal --replicas 1`: the deleted pod's replacement was ready after 6.37 s (6.0 s from
  creation to ready); 15 of 167 requests failed (`ConnectionError`) in one window of 1.4 s. With
  one replica this is the expected gap, as in M2.
- `rollout` (2 replicas): `logLevel` DEBUG rolled out in 14.83 s and the return to Git in
  14.95 s, 0 of 449 requests failed, p95 latency 50.51 ms.
- `gitops-drift`: a hand scale to 3 replicas was undone by Argo CD in 0.98 s (spec) and 9.03 s
  (extra pods gone), 0 of 193 requests failed.
- `control-plane`: 1,088 s after creation, 6 slow etcd requests (max 0.22 s), no restart in
  `kube-system`.

**Footprint at idle** (`footprint-idle-m3p1a-20261208.json`, 120 s, 5 s interval, started
12:17:55 UTC): node container memory mean 4016.9 MiB (peak 4033.5), CPU mean 25.1 % of one core
(peak 65.6). Mean working set per namespace (sum of containers): `kube-system` 1069.9 MiB (of
which `kube-apiserver` 798.4), `mlops-core` 614.7, `monitoring` 563.8 (13 containers: Grafana
230.8 plus its two sidecars 80.4 and 78.5, Prometheus 81.7, operator 20.0, kube-state-metrics
17.6, Alertmanager 14.7, Mailpit 11.6, Pushgateway 8.3, two config reloaders 10.6 and 9.5),
`argocd` 380.0, `serving` 181.5, `local-path-storage` 9.1; metrics-server 21.5. Against the
final M2 rebuild (`footprint-idle-argocd-20261208.json`: node 2900.2 MiB, `kube-system` 749.4
MiB with `kube-apiserver` 540.4 MiB) the node's mean memory is 1116.7 MiB higher; the new pods of
`monitoring` account for 563.8 MiB of it and metrics-server for 21.5 MiB, and `kube-apiserver`
uses 258.0 MiB more. The cause of the API server's growth (for example the CRDs of the
Prometheus Operator) is not confirmed; the node's memory also includes the page cache.

## Measurements with Argo CD (2026-12-07; shared machine, single node)

Raw files (new, in `reports/cluster/`): `bootstrap-20261207T112416Z.json` (from nothing),
`train-2023-12-20261207T112416Z.json`, `smoke-20261207T112416Z.json`,
`smoke-argocd-20261207.json`, `self-heal-r1-argocd-20261207.json`,
`self-heal-r2-argocd-20261207.json`, `rollout-argocd-20261207.json`,
`gitops-drift-argocd-20261207*.json` (3 runs), `smoke-after-drills-argocd-20261207.json`,
`control-plane-argocd-20261207.json`, `footprint-idle-argocd-20261207.json`,
`footprint-idle-scripted-20261207.json` (the old scripted cluster just before it was deleted),
`bootstrap-20261207T115057Z.json` (re-run).

**Test-only override in these runs.** `main` did not yet contain `model.version` in the values
file, so every run here used `--test-helm-parameter model.version=1`: one Helm parameter on the
Application object, not in Git (`test_only_helm_parameters` in the bootstrap report,
`model_version_source: "application helm parameter override"` in the smoke reports). Everything
else came from `main` on GitHub, commit `94fdbf0` (the release pull request #7, merged while the
bootstrap ran, had just written the digest `sha256:1c82574b...`).

**Without the override.** After the branch `feat/gitops-argocd` was pushed, the bootstrap was
run on the same cluster with `--revision feat/gitops-argocd` and no override
(`bootstrap-20261207T115806Z.json`, `smoke-20261207T115806Z.json`): ok in 75.16 s, the leftover
override was removed, `model.version: 1` came from the values file at the branch head
(`model_version_source: "values file"`, `test_only_helm_parameters: null`), the Application was
`Synced` and `Healthy` at that commit (`d0dffa9`) 3.44 s after it was applied, the pod kept the
same digest, and all 10 smoke checks passed.

**Rebuild from nothing** (no cluster -> prediction through 127.0.0.1:18000),
`bootstrap-20261207T112416Z.json`, seconds:

| Step | seconds |
|---|---:|
| preflight | 2.94 |
| cluster (kind create) | 43.25 |
| images (MLflow image only: build 149.70, `kind load` 37.82) | 187.95 |
| secrets | 1.32 |
| core | 71.79 |
| seed (host training 429.55 s + bootstrap-champion) | 440.62 |
| argocd (`helm upgrade --install --wait` 50.87, workloads, UI `/healthz`) | 52.75 |
| application (values check, apply, until Synced/Healthy/rolled out) | 69.22 |
| smoke | 8.90 |
| **total** | **878.77** |

From "Application applied" to "`Synced` and `Healthy` at `94fdbf0`, all replicas ready, pod on
the digest of the values file": 66.24 s; the pod's creation to Ready was 60 s (Kubernetes
timestamps, 1 s resolution), which includes the first pull of the API image from GHCR (the
scripted deployment loaded it into the node beforehand: 7-10 s). The pod ran
`ghcr.io/diniz12/mlops-model-api@sha256:1c82574bf39edcfe14f972a7599bd838ab0944d11f54556bb9c455ecc01dd9d2`
(image ID equal). Argo CD chart 10.20.2, application v3.6.3. A re-run on the running cluster
took 73.26 s (training skipped, `application` 2.58 s; `bootstrap-20261207T115057Z.json`).

**Same model.** Batch 2023-12, seed 42, against the in-cluster MLflow: MAE variant (a)
2.668716115371728 (the reference value, exactly), RMSE 4.312259049044433, variant (b)
3.384195994803117, B0 4.113162097943934, K* a = 2996 / b = 2029, gate pass, registered as
version 1 and set as `@champion`. The booster sha256 (`62cfe5cf...79af`) is not comparable with
the 2026-11-12 values: commit `18a7e50` changed the hash to normalised line endings.

**Smoke** (`smoke-argocd-20261207.json`, again after the drills in
`smoke-after-drills-argocd-20261207.json`): all 10 checks passed, among them Application
`Synced`/`Healthy` at the head of `main`, pod image = digest of the values file at that commit,
`/version` and `/v1/predict` serve version 1, the UI answers on `http://127.0.0.1:18080`
(`/healthz` "ok", `/` HTTP 200), Pod Security `restricted` admits all running pods in `serving`
and `argocd` and rejects a privileged pod in both.

**Drills** (same client as below: one request every 100 ms on a new connection, 2 s timeout).
The temporary override was removed at the end of every drill (`"removed": true`).

| Drill | result | failed requests |
|---|---|---|
| self-heal, 1 replica | Deployment fully ready again 6.39 s after the pod delete | 8 / 168 (7 connection errors, 1 timeout, in one window 5.4-6.1 s after the delete) |
| self-heal, 2 replicas (override applied in 8.19 s) | ready again after 6.37 s | 0 / 167 |
| rollout, 2 replicas: `logLevel` INFO -> DEBUG by override | rolled out 14.83 s after the patch | 0 / 148 |
| "rollback": override removed, back to INFO from Git | rolled out 14.52 s after the patch | 0 / 145 |
| gitops-drift: `kubectl scale` 1 -> 3 (3 runs) | Git's 1 replica back in the spec after 1.09 / 1.12 / 1.16 s; extra pods gone, Application `Synced` and `Healthy` after 9.84 / 8.53 / 9.12 s (limit 180 s) | 0 / 202, 0 / 189, 0 / 195 |

The rollout times include Argo CD noticing the change, the sync and the rolling update; the
scripted `helm upgrade --wait` took 12.42-21.95 s for the same change. The drift was reverted
within about 1 s by a self-heal sync (`successfully synced (all tasks run)`); the 0.5 s
polling of the drill never saw `OutOfSync`. Request latency during the drills: p50 44.6-52.8 ms,
p95 61.5-94.5 ms.

**Footprint at idle** (120 s, 5 s interval; `footprint-idle-argocd-20261207.json`, started 1 min
after the bootstrap): the Argo CD containers together 165.9 MiB working set and 0.67 % of one
core (controller 94.2 MiB, server 37.1 MiB, repo server 29.4 MiB, Redis 5.2 MiB), i.e. far
below their limits (1536 MiB, 1.4 CPU). The node container: 2849.5 MiB (mean) and 14.9 % CPU
against 1726.6 MiB and 15.9 % for the old scripted cluster measured just before it was deleted
(`footprint-idle-scripted-20261207.json`). The node's memory includes
page cache and the freshly started cluster (kube-system 780.6 MiB against 563.6 MiB), so the
difference is not all Argo CD; the pod working sets above are the Argo CD share.

**Control plane** (`control-plane-argocd-20261207.json`, 26 min after creation, incl. training
and all drills): 8 slow etcd requests (max 1.07 s), 0 restarts in kube-system.

## One deployment through CI/CD and Argo CD (2026-12-07)

Raw file: `reports/cluster/gitops-deploy-20261207T121600Z.json` (keys `events`, `summary`,
`watch`). It measures one whole deployment, from the merge of a source pull request to the new
pod serving, with no manual step in between (`manual_steps_between_merge_and_new_pod` is 0).

**Re-run from `main` after the Argo CD pull request.** After pull request #8 had been merged
(12:04:30Z, commit `1886a8c`), the bootstrap was run again on the running cluster with no
override and no `--revision` (`bootstrap-20261207T120446Z.json`, `smoke-20261207T120446Z.json`):
ok in 72.24 s (training skipped). The Application tracked `main` and was `Synced` and `Healthy`
at `1886a8c`, 3.13 s after it was applied; the pod ran
`ghcr.io/diniz12/mlops-model-api@sha256:1c82574b...` (the digest of the values file); the model
version 1 came from the values file (`model_version_source: "values file"`); all 10 smoke checks
passed. (The `note` field of these two files says "shared machine"; it is a fixed text of the
scripts.)

**What was measured.** Pull request #9 ("Pass the build date and image tag to the released
images, refresh the README") changed an image input. Its merge to `main` started the release
run 47818352255, which built, pushed and scanned both images and let the GitHub App
`gitops-mlops-bot` open pull request #10 with the new model-api digest
(`sha256:d8d6d624...`). Pull request #10 merged itself when `CI result` was green; Argo CD then
synced the commit and the Deployment rolled the pod.

| Event | UTC time (2026-12-07) | Seconds after the source merge |
|---|---|---:|
| source pull request #9 merged (commit `4ef048e`) | 12:16:23 | 0.0 |
| release run started | 12:16:25 | 2.0 |
| digest pull request #10 opened by `app/gitops-mlops-bot` | 12:18:46 | 143.0 |
| release run finished (success) | 12:18:51 | 148.0 |
| CI on the digest pull request finished (success) | 12:22:18 | 355.0 |
| digest pull request merged by `app/gitops-mlops-bot` (commit `620d3a8`) | 12:22:22 | 359.0 |
| new pod created (Kubernetes timestamp) | 12:23:20 | 417.0 |
| Argo CD saw the digest commit | 12:23:20.772 | 417.8 |
| Application synced at the digest commit | 12:23:22.140 | 419.1 |
| new pod ready, Application healthy | 12:23:51.527 | 448.5 |
| service reports the new build (`/version`) | 12:23:52.915 | 449.9 |
| old pod gone | 12:23:59.796 | 456.8 |

Summary figures (`summary`): source merge to digest merge 359.0 s; digest merge to Argo CD
seeing the commit 58.8 s (the polling interval is 60 s); digest merge to the new pod ready
89.5 s; source merge to the service reporting the new build 449.9 s; source merge to the old pod
gone 456.8 s. Release jobs: build and push (model-api) 93 s, build and push (training) 122 s,
pull request with the digest 19 s. Argo CD also synced the source merge commit itself (the time
line shows the synced revision `4ef048e` at 12:17:21Z, first seen then) without any change to the pod, because
the values file had not changed yet.

**Client during the deployment.** One prediction every 100 ms on a new connection, 2 s timeout
(the `Client` of `scripts/cluster_smoke.py`), from 12:16:00.848 to the end of the watch: 4,997
sent, 4,997 ok, 0 failed (no failure window); only model version `1` was served; latency p50
33.78 ms, p95 46.89 ms, max 156.86 ms.

**What the service reported.** At the start `/version` showed the earlier build (commit
`18a7e50`, `build_date` `unknown`, `image_tag` `dev`, the defects described in
`docs/issues/ci.md`). At the end it showed commit `4ef048e38dd7c02f4648a510a51091723684183b`,
`build_date` `2026-12-07T15:16:22+03:00` and `image_tag` `4ef048e38dd7c02f4648a510a51091723684183b`
(`watch.end.version`), so the release build now passes both build arguments.

**How it was recorded.** `scripts/gitops_deploy_watch.py` was started before the merge
(12:16:00.849) and polled once per second: `kubectl get application model-api -n argocd`,
`kubectl get pods -n serving -l app.kubernetes.io/name=model-api` and `GET /version` of the
service through `127.0.0.1:18000`. It changes nothing in the cluster or on GitHub and stopped
when the new image ran on every pod, all pods were ready, no old pod was left, the Application
was `Synced` and `Healthy` and `/version` reported another build commit than at the start
(12:24:20.492). Changes are seen at the next poll, so the Kubernetes and Argo CD times have a
resolution of about 1 s. The GitHub times (merges, pull request, release run) come from the
GitHub REST API through `gh` and have a resolution of 1 s. No command was run by hand between
the merge of #9 and the new pod. See `docs/ci.md`, "Release", for the three release runs.

## Timed deployment through CI/CD and Argo CD (2026-12-10)

Raw files: `reports/cluster/gitops-deploy-20261210T051159Z.json` (keys `events`, `summary`,
`source_pull_request`, `release_run`, `digest_pull_request`, `watch`; the file the values below
come from), `gitops-deploy-watch-20261210T051159Z.json` (the watch alone; equal to the key
`watch`), `rollout-guard-20261210T051159Z.jsonl` (the guard) and the GitHub answers in
`gitops-deploy-20261210T051159Z-raw/`. The raw answer of the release run is not stored in the
repository because it holds the e-mail addresses of the merge commit; the values used from it
(`created_at`, `updated_at`, `conclusion`) are under the key `release_run` of the result file.
The same measurement as on 7 December, on the canary Rollout of the final system:
`manual_steps_between_merge_and_new_pod` is 0.

**What was measured.** Source pull request #59 ("Final README and release builds without the
layer cache") was merged by the repository owner at 05:12:36Z (commit `4f94623`). Its merge
started the release run 48477780210 (conclusion `success`), whose job "pull request with the
image digests" let the GitHub App open the digest pull request #60 ("Deploy model-api 4f94623 by digest"). #60 had 22 checks, all
completed with `success` (`CI result` 05:19:36Z to 05:19:40Z,
`gitops-deploy-20261210T051159Z-raw/pr-60-check-runs.json`), and was merged by
`app/gitops-mlops-bot` (commit `cb00710`). Argo CD then synced the commit and the Rollout released
the new image `sha256:2a2c2281415069723576ec50bf2a77c2a7ba84d66c763583024cbf8e92ec3ea9` through
its canary steps.

| Event | UTC time (2026-12-10) | Seconds after the source merge |
|---|---|---:|
| source pull request #59 merged (commit `4f94623`) | 05:12:36 | 0.0 |
| release run started | 05:12:38 | 2.0 |
| digest pull request #60 opened by `app/gitops-mlops-bot` | 05:15:17 | 161.0 |
| release run finished (success) | 05:15:21 | 165.0 |
| CI on the digest pull request finished (success) | 05:19:41 | 425.0 |
| digest pull request merged by `app/gitops-mlops-bot` (commit `cb00710`) | 05:19:43 | 427.0 |
| Argo CD saw the digest commit | 05:21:42.708 | 546.7 |
| new pod created (Kubernetes timestamp) | 05:21:43 | 547.0 |
| Application synced at the digest commit | 05:21:45.527 | 549.5 |
| service reports the new build (`/version`) | 05:22:22.091 | 586.1 |
| old pod gone | 05:27:20.684 | 884.7 |
| new pods ready, Application healthy | 05:29:38.076 | 1,022.1 |

Summary figures (`summary`): source merge to digest merge 427.0 s; digest merge to Argo CD
seeing the commit 119.7 s; digest merge to the new pods ready 595.1 s; source merge to the
service reporting the new build 586.1 s; source merge to the old pod gone 884.7 s. Release jobs:
build and push (model-api) 103 s, build and push (training) 137 s, pull request with the image
digests 20 s. The service reported the new build at 586.1 s, before the old pod was gone
(884.7 s) and before the new pods were all ready (1,022.1 s). At the end three new pods ran, all
ready (`watch.end.pods`).

**Client during the deployment.** One prediction every 100 ms on a new connection, 2 s timeout,
from 05:12:06.672 to the end of the watch: 10,722 sent, 10,722 ok, 0 failed (no failure window);
only model version `9` was served; latency p50 36.38 ms, p95 46.78 ms, max 134.6 ms.

**What the service reported.** At the start the pods ran the image
`sha256:c46be5c7798e16934c8aeafc7cca25486510e72d21376288ab8d157a0ce59cde` with build commit
`f6e69aa` (`watch.start`). At the end `/version` showed commit
`4f94623f06f9c5b46199889388c14b798e6f542c`, `build_date` `2026-12-10T08:12:35+03:00`, `image_tag`
`4f94623f06f9c5b46199889388c14b798e6f542c` and model version 9 (`watch.end.version`).

**How it was recorded.** Both recorders were started before the merge and are read-only.
`scripts/gitops_deploy_watch.py` (05:12:06.673 to 05:29:58.777, `result: rolled_out`) works as
on 7 December. It does not read the Rollout, so a separate guard, a helper script kept outside
the repository, read the Rollout `model-api` about every 5 s (`kubectl get rollout`, 209
observations from 05:12:06.209 to 05:30:04.237) to see an abort at once. The guard saw no abort:
`abort` is `false` in all 209 observations, and the phase is only `Healthy` (117) or
`Progressing` (92); at the end the stable ReplicaSet is the new pod-template hash `6c8b5756d6`.
No command was run by hand between the merge of #59 and the new pods
(`manual_steps_between_merge_and_new_pod` 0).

## Rebuild check from nothing on `main` (2026-12-10)

Raw files (new, in `reports/cluster/`): `bootstrap-20261210T090357Z.json`,
`train-2023-12-20261210T090357Z.json`, `smoke-20261210T090357Z.json`; console log
`rebuild-check-20261210-log.txt`. Times are UTC.

**What it shows.** The final code on `main` builds the whole system from nothing without a
manual step: one command deleted the cluster, one command built it again (core services, Argo CD,
the seven platform Applications with the monitoring stack, Airflow and Argo Rollouts, the training
of version 1 and the model API), and the smoke test passed. The deleted cluster was the one built
on 9 December (`bootstrap-20261209T065212Z.json`), on which the final replay and the measurements
of 10 December had run (docs/final-replay.md). The new cluster started with empty stores: the seed
found no month stored (`already_stored` empty), and the registry began again at version 1.

**Conditions.** Commit `697e5a9`, the head of `main` (the merge of #61). One start script ran
both commands; its console begins at 09:03:36 (`pid ... started`, then the commit line).
`uv run python scripts/cluster_bootstrap.py --destroy` printed "cluster deleted" and ended with
exit code 0 at 09:03:57; then `uv run python scripts/cluster_bootstrap.py --mirror <tlc-mirror>`
ran from 09:03:57 to 09:22:01 (`ok: true`, exit code 0 at 09:22:02). No `--revision`, no
`--reference` and no `--test-helm-parameter` (`args`; `test_only_helm_parameters: null`), so the
image digest and `model.version` came from `main` on GitHub. Two fields of the report need a
remark, as on 8 December:

- `git.dirty` `true` (`git` in the bootstrap report) is `git status --porcelain` with any output,
  untracked files included (`scripts/cluster_bootstrap.py::git_info`). The training run of the
  same bootstrap records `git_dirty` `"false"` (`lineage` in the training file): it is
  `git status --porcelain --untracked-files=no` (`common/lineage.py::git_info`), which counts
  only changed tracked files. Both read the main checkout, where the training runs on the host.
  So no tracked file was changed, and the checkout held untracked files; the result files of
  10 December under `reports/` were not yet committed. Which untracked files there were at
  09:03:57 is not recorded.
- `note` ("timings taken on a shared machine while other jobs were running", also in the smoke
  report) is a fixed text that `cluster_bootstrap.py` and `cluster_smoke.py` write into every
  report. The files do not record which other work ran on the machine during the build.

**Rebuild from nothing**, seconds, next to the rebuild of 9 December before the final replay
(`bootstrap-20261209T065212Z.json`, commit `ebd0828`, the same arguments; docs/final-replay.md,
section 1):

| Step | 10 Dec | 9 Dec |
|---|---:|---:|
| preflight | 3.56 | 1.45 |
| cluster (kind create) | 41.24 | 39.34 |
| images (MLflow image only: build 2.13 / 2.43, `kind load` 41.05 / 36.64) | 43.68 | 39.74 |
| secrets | 0.92 | 0.87 |
| core | 45.02 | 61.98 |
| seed (host training 305.3 / 340.04, `bootstrap-champion` 5.23 / 4.93) | 365.2 | 395.12 |
| argocd | 44.63 | 46.26 |
| platform-apps (seven Applications) | 298.08 | 270.52 |
| application (values check, apply, until Synced/Healthy/rolled out) | 63.91 | 63.56 |
| smoke | 176.37 | 172.6 |
| **total** | **1,082.66** | **1,091.46** |

Seconds from "Application applied" to "Synced and Healthy" on 10 December (9 December in
brackets): metrics-server 39.89 (33.2), kube-prometheus-stack 92.97 (90.36), pushgateway 22.24
(22.11), airflow 112.38 (99.79), mailpit 7.01 (6.9), monitoring-config 4.97 (2.53), argo-rollouts
15.84 (13.48); `model-api` to Synced, Healthy and all replicas ready 62.64 (62.33).

**Same model.** Batch 2023-12, seed 42, gate `pass`: MAE variant (a) 2.668716115371728 (the
reference value, exactly), variant (b) 3.384195994803117, B0 4.113162097943934, 2,996 / 2,029
trees, booster sha256 (a) `62cfe5cf...79af` and (b) `b50f1a0e...c084`, the same values as in the
rebuild of 8 December below. Registered as version 1 and set as `@champion` by
`bootstrap-champion` (`previous_champion` null). No `--reference` was given, so the report has no
`reference_comparison`.

**Application and smoke.** The Application `model-api` was `Synced` and `Healthy` at `697e5a9`;
the pod ran `ghcr.io/diniz12/mlops-model-api@sha256:2a2c2281...3ea9` (image ID equal), the digest
of the values file on `main`, with model version 1 from the values file, which the registry check
found to be `@champion`. The smoke test (`smoke-20261210T090357Z.json`, 09:19:04 to 09:22:01,
`expect_version` 1) passed 32 of 32 checks, the same 32 checks as on 9 December: served version 1
= champion, model API 0.3.1, one pod (Ready 36.0 s after creation, no restart), Rollout `Healthy`
with 1 replica, autoscaler 1 to 4 replicas, all seven platform Applications `Synced` and `Healthy`
at `697e5a9`, the Airflow DAG run `cluster_smoke` `success`, promotion through the GitHub App
`enabled`.

## Final rebuild from nothing on `main` (2026-12-08; no other project workload)

Raw files (new, in `reports/cluster/`): `bootstrap-20261208T081200Z.json`,
`train-2023-12-20261208T081200Z.json`, `smoke-20261208T081200Z.json`,
`footprint-idle-argocd-20261208.json`, `self-heal-r1-argocd-20261208.json`,
`self-heal-r2-argocd-20261208.json`, `rollout-argocd-20261208.json`,
`gitops-drift-argocd-20261208-run1.json` to `-run3.json`,
`smoke-after-drills-argocd-20261208.json`, `control-plane-argocd-20261208.json`; console logs
`rebuild-20261208-log.txt` and `drills-20261208-log.txt`.

**Conditions.** Commit `620d3a8`, the head of `main`, with no change to a tracked file. The
cluster was deleted first (`cluster_bootstrap.py --destroy`) and then built with
`uv run python scripts/cluster_bootstrap.py --reference reports/e2e-20261208-run2/host-reference-run_2023-12.json`:
no `--revision` and no `--test-helm-parameter` (`test_only_helm_parameters: null`), so the
image digest and `model.version` both came from `main` on GitHub. The Compose stack was stopped
and no other project workload ran on the machine. Two fields of the report need a remark:
`git.dirty` is `true` only because the script counts untracked files, and the new result files
under `reports/` were not committed yet (the training run of the same bootstrap records
`git_dirty` `false`); the `note` field ("shared machine") is a fixed text of the scripts and
does not apply to this run.

**Rebuild from nothing** (no cluster -> prediction through 127.0.0.1:18000), seconds:

| Step | seconds |
|---|---:|
| preflight | 1.37 |
| cluster (kind create) | 40.41 |
| images (MLflow image only: build 3.68 from the build cache, `kind load` 31.60) | 35.72 |
| secrets | 0.80 |
| core | 66.33 |
| seed (host training 286.17 s + bootstrap-champion 3.32 s) | 292.17 |
| argocd (`helm upgrade --install --wait` 46.78, workloads, UI `/healthz`) | 48.28 |
| application (values check, apply, until Synced/Healthy/rolled out) | 37.59 |
| smoke | 6.46 |
| **total** | **529.15** |

The run of 2026-12-07 took 878.77 s; the two large differences are the MLflow image build
(149.70 s then, 3.68 s now from the build cache) and the host training (429.55 s then,
286.17 s now). From "Application applied" to "`Synced` and `Healthy` at `620d3a8`, all replicas
ready, pod on the digest of the values file": 36.12 s, which includes the pull of the API image
from GHCR by the new node. The pod ran
`ghcr.io/diniz12/mlops-model-api@sha256:d8d6d62498f8c8a833f4b1e3d0e177d10ed2ce45f73469dfd5b95bd4358fb4bf`
(image ID equal), the digest that release run 47818352255 wrote into the values file. Model
version 1 came from the values file (`model_version_source: "values file"`); the registry check
found version 1 and found it to be `@champion`. No command was run by hand between
`--destroy` and the passed smoke test.

**Same model.** Batch 2023-12, seed 42, against the in-cluster MLflow: MAE variant (a)
2.668716115371728 (the reference value, exactly), variant (b) 3.384195994803117, B0
4.113162097943934, K* a = 2996 / b = 2029, registered as version 1 and set as `@champion`.
Against the Windows host reference of the same day (`reference_comparison` in the bootstrap
report): `identical_mae` true and `identical_booster` true (booster sha256 (a) `62cfe5cf...79af`,
(b) `b50f1a0e...c084` on both sides).

**Smoke** (`smoke-20261208T081200Z.json`, again after the drills in
`smoke-after-drills-argocd-20261208.json`): all 10 checks passed both times; after the drills the
Application was `Synced` and `Healthy` at `620d3a8` with no Helm parameter left on it.

**Drills** (one request every 100 ms on a new connection, 2 s timeout). The temporary override
was removed at the end of every drill that used one (`"removed": true`).

| Drill | result | failed requests |
|---|---|---|
| self-heal, 1 replica | Deployment fully ready again 6.41 s after the pod delete | 9 / 167 (9 connection errors, in one window 5.2-6.0 s after the delete) |
| self-heal, 2 replicas (override applied in 7.61 s) | ready again after 6.38 s | 0 / 167 |
| rollout, 2 replicas: `logLevel` INFO -> DEBUG by override | rolled out 13.52 s after the patch | 0 / 136 |
| "rollback": override removed, back to INFO from Git | rolled out 13.58 s after the patch | 0 / 135 |
| gitops-drift: `kubectl scale` 1 -> 3 (3 runs) | Git's 1 replica back in the spec after 0.82 / 0.83 / 0.82 s; extra pods gone, Application `Synced` and `Healthy` after 8.79 / 7.77 / 7.82 s (limit 180 s) | 0 / 191, 0 / 180, 0 / 181 |

With one replica some requests fail while the replacement pod starts; with two replicas no
request failed. The 0.5 s polling of the drift drill again never saw `OutOfSync`; each drift
was reverted by a self-heal sync
(`successfully synced (all tasks run)`). Request latency during the drills: p50 41.2-42.2 ms,
p95 46.3-48.4 ms (2026-12-07, with other workload on the machine: p50 44.6-52.8 ms,
p95 61.5-94.5 ms).

**Footprint at idle** (120 s, 5 s interval; `footprint-idle-argocd-20261208.json`, started 40 s
after the bootstrap had finished): the Argo CD containers together 183.2 MiB working set and
0.51 % of one core (controller 103.6 MiB, server 43.6 MiB, repo server 30.5 MiB, Redis 5.4 MiB),
far below their limits (1536 MiB, 1.4 CPU). Working sets by namespace: `mlops-core` 859.2 MiB,
`kube-system` 749.4 MiB, `serving` 183.7 MiB, `argocd` 183.2 MiB, `local-path-storage` 9.1 MiB.
The node container as a whole: 2900.2 MiB on average (peak 2975.7 MiB) and 13.5 % of one core
(peak 18.9 %); its memory includes the page cache.

**Control plane** (`control-plane-argocd-20261208.json`, 838 s after the creation of the
cluster, incl. training and all drills): 12 slow etcd requests (p50 0.32 s, max 1.05 s),
0 restarts in kube-system.

## Measurements with the scripted deployment (2026-11-12; shared machine, single node)

These numbers were measured before Argo CD, when the bootstrap built the API image, loaded it
with `kind load` and ran `helm upgrade --install model-api`; the drills used `helm upgrade` and
`helm rollback`. The flow no longer exists; the numbers are kept as the earlier baseline.

Raw files are in `reports/cluster/`. Docker build steps were build-cache hits (images built
earlier the same day), so `images` measures a cached build, not a cold one.

**Scripted rebuild from nothing** (no cluster -> prediction through 127.0.0.1:18000),
`bootstrap-20261112T182535Z.json` (final kind config) and `bootstrap-20261112T180543Z.json`
(default kind config, before the etcd patch), seconds:

| Step | final config | default config |
|---|---:|---:|
| preflight | 9.90 | 1.71 |
| cluster (kind create) | 51.37 | 64.85 |
| images (cached builds) | 22.78 | 21.28 |
| load (kind load, 2 images) | 168.24 | 166.24 |
| secrets | 1.07 | 1.48 |
| core (PostgreSQL, SeaweedFS incl. Docker Hub pulls, buckets, MLflow) | 142.14 | 272.48 |
| seed (host training 530.41 s + bootstrap-champion) | 541.53 | 570.79 |
| resolve | 0.04 | 0.03 |
| deploy (helm --wait) | 11.53 | 11.47 |
| smoke | 7.83 | 6.35 |
| **total** | **956.43** | **1116.67** |

Without training (registry already seeded) a re-run took 174.88 s when the images changed
and 42.49 s when nothing changed (`bootstrap-20261112T184859Z.json`,
`bootstrap-20261112T185156Z.json`).

**Same model as on the host.** In all three runs that trained against the in-cluster MLflow,
batch 2023-12, seed 42: MAE variant (a) 2.668716115371728, RMSE 4.312259049044433, variant (b)
3.384195994803117, B0 4.113162097943934, K* a = 2996 / b = 2029, booster sha256 (a)
`0b6bc313...d4af`, (b) `fb167c71...d705` — identical to the host reference
(`identical_mae: true`, `identical_booster: true` in the `seed` step of each report; full
summaries in `train-2023-12-*.json`). The training wall time was 499-560 s against 278 s for
the reference, because the machine was shared.

**Serving the registered version** (`smoke-final.json`): `/version` and the prediction both
report `nyc-green-duration` version `1` (the `@champion`), image
`mlops-model-api@sha256:1705e1c0...`; pod creation to Ready: 10 s in both rebuilds
and 7 s for the final pod (Kubernetes timestamps, 1 s resolution).

**Self-healing** (one API pod deleted while a client sends one request every 100 ms on a new
connection, 2 s timeout; `self-heal-r1*.json`, `self-heal-r2*.json`, 3 runs each):

| replicas | seconds until the Deployment is fully ready again | failed requests |
|---|---|---|
| 1 | 10.51, 10.39, 10.40 | 32 / 209, 27 / 207, 48 / 192 |
| 2 | 7.04, 5.77, 5.77 | 0 / 173, 0 / 162, 0 / 161 |

With one replica the failures were connection errors (and 1-2 client timeouts), mostly in one
window starting about 5 s after the delete, when the old pod's preStop sleep ended; in two
runs 2-3 failed right after the delete and up to 7 around the moment the new pod was seen
ready (about 10.6 s after the delete). Some requests succeeded between the end of the main
window and that moment; how they were routed is not confirmed.

**Rolling update and rollback** (2 replicas, `helm upgrade --reuse-values --set
logLevel=DEBUG --wait`, then `helm rollback <previous> --wait` + `rollout status`, same client;
`rollout.json`, `rollout-run2.json`, `rollout-run3.json`):

| run | upgrade duration s | failed during upgrade | rollback until ready s | failed during rollback |
|---|---:|---:|---:|---:|
| 1 | 21.95 | 0 / 220 | 12.80 | 0 / 127 |
| 2 | 12.42 | 0 / 125 | 13.01 | 0 / 130 |
| 3 | 13.32 | 0 / 134 | 13.06 | 0 / 131 |

A first look at PR3 (no failed requests caused by a release) and PR6 (rollback within 5 min):
both held in these three runs, for a change that does not touch the model. Request latency
through the NodePort during the runs: p50 44-50 ms, p95 64-83 ms, max 176-259 ms.

**Footprint** (`footprint-idle.json`, 120 s, 5 s interval; node = `docker stats` of
`mlops-control-plane`, pods = `crictl stats` working set):

| | memory MiB (mean / peak) | CPU % of one core (mean / peak) |
|---|---|---|
| node container, idle | 2080.6 / 2084.9 | 31.6 / 91.3 |
| node container, during self-heal / rollout runs | peak 2102-2866 | peaks 153-210 |
| kube-apiserver | 288.8 | 6.5 |
| MLflow | 444.1 | 0.4 |
| model API (1 pod) | 181.8 (up to 185.2 during rollouts) | 0.3 (up to 51 at start-up) |
| SeaweedFS | 119.6 | 0.8 |
| kube-controller-manager | 55.9 | 2.7 |
| PostgreSQL | 55.2 | 1.2 |
| etcd | 46.1 | 3.6 |
| kube-scheduler | 26.3 | 1.0 |
| CoreDNS (2 pods) | 14.8 + 15.0 | 0.4 + 0.4 |

The node's idle CPU includes kubelet and containerd, and probably the sampler's own
`docker exec ... crictl stats` calls (not measured separately). The node's memory grew over
the experiment series (2081 -> 2866 MiB peak); the cause (page cache or leftover containers)
is not confirmed.

**Control plane** (`control-plane-*.json`): default kind settings, 18 min after creation: 991
slow etcd requests, 7 kube-system restarts; with the patch: 39 after 15 min (rebuild incl.
training) and 46 after 34 min (all experiments), 0 restarts.

## Final state

State at the end of the last bootstrap from nothing, the rebuild check of 2026-12-10
(`bootstrap-20261210T090357Z.json`, smoke test until 09:22:01 UTC): cluster `mlops` with Argo CD
in `argocd` and the seven platform Applications `Synced` and `Healthy` at `697e5a9`; the
Application `model-api` tracks `main` with no parameter override and is `Synced` and `Healthy`;
the model API (Rollout, 1 replica, autoscaler 1 to 4) serves `nyc-green-duration` version 1
(`@champion`) from `ghcr.io/diniz12/mlops-model-api@sha256:2a2c2281...`, the digest in
`deploy/kind/model-api-values.yaml`. Image digest and model version change only through a commit
on `main`.
