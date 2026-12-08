# Local Kubernetes platform (kind) — operator notes

Milestone M2 says "the serving API is deployed to the local cluster". This file describes the
kind cluster `mlops`, how one script rebuilds it from nothing, how Argo CD deploys the model
API from Git, and what was measured on it. The Compose stack (`docs/platform.md`) keeps running
next to it; the two share no containers, volumes, networks or host ports.

## What runs where

| Namespace | Objects | Source |
|---|---|---|
| `mlops-core` | PostgreSQL 17 (StatefulSet + 2 Gi PVC), SeaweedFS 4.51 with S3 gateway (StatefulSet + 10 Gi PVC), bucket Job, MLflow 3.18.0 tracking server (Deployment) | `deploy/core` (kustomize, applied by the bootstrap) |
| `argocd` | Argo CD v3.6.3: application controller, repo server, API server with web UI, Redis (ApplicationSet controller at 0 replicas; no Dex, no notifications) | Helm chart argo-cd 10.20.2 with `deploy/argocd/values.yaml` (installed by the bootstrap) |
| `serving` | model API (Deployment + NodePort Service) | `deploy/charts/model-api` + `deploy/kind/model-api-values.yaml`, synced by Argo CD (Application `argocd/model-api`) |
| `monitoring` | empty, labelled `mlops-framework/reserved-for: next-milestone` | `deploy/core/namespaces.yaml` |

**Airflow stays on Compose at M2.** Its DAGs are milestone M3 work; the cluster has no Airflow
and its PostgreSQL has only the MLflow database.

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
`postgres.mlops-core:5432`. kubectl context: `kind-mlops` (the bootstrap restores your previous
current context, so always pass `--context kind-mlops`).

## Rebuild, re-run, delete

```sh
uv run python scripts/cluster_bootstrap.py                     # from nothing, or re-run (idempotent)
uv run python scripts/cluster_bootstrap.py --revision feat/x   # the Application tracks a pushed branch
uv run python scripts/cluster_bootstrap.py --skip-train        # never train; the registry must have @champion
uv run python scripts/cluster_bootstrap.py --destroy           # delete the cluster (and its volumes)
uv run python scripts/cluster_smoke.py smoke --expect-version 1
```

The seed step trains on the host with the data store of the checkout (`data/`); from a git
worktree without `data/`, point `MLOPS_STORAGE_ROOT` at the main checkout's `data` directory
(training only reads it).

Steps, each timed in `reports/cluster/bootstrap-<UTC>.json`: `preflight` (tools; copies
`deploy/.env.example` to the git-ignored `deploy/.env` if missing) -> `cluster` (`kind create
cluster --config deploy/kind/cluster.yaml`, skipped if it exists) -> `images` (build
`mlops-mlflow:kind-<sha>` with `--provenance=false` and `kind load` it, skipped when the node
already has the same image id; the model API image is NOT built or loaded) -> `secrets`
(namespaces, Secrets `postgres-credentials` and `s3-credentials` from `deploy/.env`) -> `core`
(delete the finished bucket Job, `kubectl apply -k` on a temporary overlay that only sets the
MLflow image tag, wait for everything) -> `seed` (only if MLflow has no `@champion`: `mlops
training run --batch 2023-12` on the host against `http://127.0.0.1:15000`, then `mlops
registry bootstrap-champion --version <n>`) -> `argocd` (`helm upgrade --install argocd
oci://ghcr.io/argoproj/argo-helm/argo-cd --version 10.20.2 -n argocd -f
deploy/argocd/values.yaml --wait`, then `rollout status` of every Argo CD workload and
`/healthz` of the UI) -> `application` (see below) -> `smoke`. Flags: `--skip-build` and `--tag`
(MLflow image only), `--skip-train`, `--retrain`, `--skip-deploy` (no `argocd`, `application`,
`smoke`), `--skip-smoke`, `--revision <ref>` (default `main`), `--reference <run.json>` (compare
MAE and booster sha256 with a host run), `--test-helm-parameter NAME=VALUE` (test only, see
"GitOps with Argo CD"). Every wait has a timeout and fails with the last observed state.

The `application` step reads `deploy/kind/model-api-values.yaml` as committed at the head of
`--revision` on GitHub (`git ls-remote`, then `raw.githubusercontent.com` at that commit, so
the check sees what Argo CD will see, not the local checkout). The `model.version` in it must
exist in the registry (missing: the step fails with a clear message); a version that exists but
is not `@champion` is only a warning in the report. Then it applies
`deploy/argocd/model-api-application.yaml` with `targetRevision: <--revision>`, removes any
parameter override left from a test, requests a refresh (annotation
`argocd.argoproj.io/refresh=normal`) and waits (at most 900 s) until the Application is `Synced`
and `Healthy` at that commit, the Deployment is rolled out and every pod runs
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

Deployment + Service (NodePort when `service.nodePort` is set). Values: `image.repository`,
`image.tag`, `image.digest` (when set the pod uses `repository@sha256:...`), `model.name`,
`model.version` (required; `values.schema.json` accepts only an integer >= 1 and the template
refuses anything that is not a number, so `champion`/`latest` cannot be deployed),
`mlflow.trackingUri`, `replicaCount`, `logLevel`, resources, probes. Probes: startup `/ready`
(5 s x 60 = 5 min for the model download), readiness `/ready`, liveness `/health`. Rolling
update with `maxUnavailable: 0`, `maxSurge: 1` and a 5 s preStop sleep. Pod security: non-root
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
   syncs: the Deployment rolls out the new digest (`maxUnavailable: 0`). The node pulls the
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

**The Application** (`deploy/argocd/model-api-application.yaml`): `repoURL` above,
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
Application (`spec.source.helm.parameters`, `kubectl patch`): `replicaCount` for the drill,
`logLevel` for the rolling update. Each change is timed from the patch until Argo CD has synced
it and the Deployment is rolled out. The override is removed at the end, also when the drill
fails, and the drill waits until the Application is `Synced` and `Healthy` again; the report has
the override and `"removed": true`. The rollout "rollback" is the removal of the `logLevel`
override, i.e. the return to the state in Git. `gitops-drift` scales the Deployment by hand
(`kubectl scale`, Git value + 2) and measures the seconds until Argo CD has put the Git value
back and the extra pods are gone; it fails after `--limit` (default 180 s). All three run the
same client as before (one prediction every 100 ms on a new connection, 2 s timeout).

`smoke` checks, besides MLflow, S3 and the API: the Application is `Synced` and `Healthy`; its
synced revision is the head of the tracked revision on GitHub (`git ls-remote`); every model API
pod runs exactly `<image.repository>@<image.digest>` of the values file at that commit; the
version served by `/version` and `/v1/predict` equals `model.version` of that file (or the
test-only override when one is set, named in the report) and `--expect-version` when given; that
version exists in the registry (whether it is `@champion` is reported, not required); Pod
Security of `serving` and `argocd`.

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

Cluster `mlops` running (last bootstrap from nothing: `bootstrap-20261208T081200Z.json`): Argo CD
in `argocd`; the Application `model-api` tracks `main` with no parameter override and is
`Synced` and `Healthy`; the model API with 1 replica serves `nyc-green-duration` version 1
(`@champion`) from `ghcr.io/diniz12/mlops-model-api@sha256:d8d6d624...`, the digest in
`deploy/kind/model-api-values.yaml`. Image digest and model version change only through a commit
on `main`.
