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

## Measurements (all on a shared machine while other engineers' jobs ran; single node)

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

Cluster `mlops` running, model API with 1 replica serving `nyc-green-duration` version 1
(`@champion`), Helm release `model-api` in `serving`. Old image digests stay in the node's
containerd so that `helm rollback` to an older revision finds its image.
