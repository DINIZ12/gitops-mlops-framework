# Releases of the model API: canary with analysis, autoscaler, drills

Milestone M3, work package P1b (decisions D5, D6, D16, D30 of `report_build/M3_BRIEF.md`). This
file describes how a release of the model API runs on the kind cluster `mlops`, how the canary
analysis decides, and what the drills measured on 8 December 2026. **Every timing here was taken
on a shared machine** (other agents ran Airflow DAG pods in `mlops-core` and trainings on the
host at the same time), so the seconds are indications, not benchmarks. Raw outputs are under
`reports/cluster/` (file names below); a file is never overwritten.

## Components

| Object | Where | Source |
|---|---|---|
| Argo Rollouts v1.10.2 controller (1 replica, 20m/64Mi requests, 300m/256Mi limits, dashboard off, metrics Service `argo-rollouts-metrics` with ServiceMonitor) | namespace `argo-rollouts` (Pod Security `restricted`) | Argo CD Application `argo-rollouts`: chart argo-rollouts 2.43.12 + `deploy/kind/argo-rollouts-values.yaml` (CRDs installed and kept, ServerSideApply because the CRDs exceed the annotation limit) |
| `Rollout` `model-api` (pod template inline, the same pods as the former Deployment) | `serving` | `deploy/charts/model-api/templates/rollout.yaml` |
| `AnalysisTemplate` `model-api-warmup` (Job) and `model-api-readings` (Prometheus), ConfigMap `model-api-warmup` (`files/warmup.py`) | `serving` | `templates/analysis.yaml` |
| Service `model-api-canary` (ClusterIP, selects only pods with `mlops-framework/track: canary`; left out of scraping by the label `mlops-framework/service-role: canary`) | `serving` | `templates/service.yaml` |
| HorizontalPodAutoscaler `model-api` (autoscaling/v2, target the Rollout, 1-4 replicas, 70 % average CPU of the request, default behaviour) | `serving` | `templates/hpa.yaml`, switched on in `deploy/kind/model-api-values.yaml` |
| Alert rules `ModelReleaseAborted`, `ModelApiReplicasAtMaximum`; dashboard row "Releases" of "Model API" | `monitoring` | `monitoring/rules/releases.yaml` (promtool tests `monitoring/tests/releases.test.yaml`), `monitoring/dashboards/model-api.json` |

With the autoscaler on, the chart renders no `replicas` in the Rollout, so Argo CD never fights
the autoscaler. Every limit, count, interval, weight and the Prometheus address are chart values
(`canary.*`, `autoscaling.*`, checked by `values.schema.json`).

## How a release runs

A release is any change of the pod template that Argo CD syncs (a new image digest or
`model.version` in `deploy/kind/model-api-values.yaml`, or a test parameter of a drill). The
canary strategy (`maxSurge: 1`, `maxUnavailable: 0`, no traffic router) runs these steps:

`setWeight 25` -> warm-up -> readings -> `setWeight 50` -> warm-up -> readings -> `setWeight 100`
-> warm-up -> readings.

- **Share of new pods.** Without a traffic router, the share of requests that reach new pods is
  the ratio of new to all ready pods behind the one Service, i.e. the nearest replica ratio the
  current replica count allows. Measured at the start of the analysis of the 25 % step: 0.5 with
  1 replica (1 new, 1 old), 0.3333 with 2 replicas (the autoscaler had raised them to 3: 1 new,
  2 old), 0.25 with 4 replicas (1 new, 3 old). The 50 % step gave 0.5 and the 100 % step 1.0 in
  all three runs. This is an accepted, documented property of the basic canary.
- **Warm-up** (Job, model API image of the release, Python standard library, script from the
  ConfigMap, restricted Pod Security, no service-account token). It first waits until the canary
  Service answers `/ready` with 200 (at most `readyTimeoutSeconds`, 120 s), then sends 200
  requests 0.2 s apart with `X-Traffic-Class: warmup` and `X-Request-ID: warmup-<hash>-<i>` to the
  canary Service only. HTTP error answers are counted, not judged; the Job fails only when a
  request gets no HTTP answer after 3 attempts.
- **Readings** (Prometheus): three readings at 30, 60 and 90 s, each over the last 2 minutes, for
  the pods of the new ReplicaSet only (target label `rollouts_pod_template_hash` = the new pod
  template hash): 5xx share of `/v1/predict` below 0.01, and 95th-percentile latency of
  `/v1/predict` at most 0.1 s. `failureLimit: 0`: every reading must pass. An empty result (no
  data) counts as failed, not inconclusive.
- **Abort.** A failed analysis aborts the release: the new ReplicaSet is scaled to 0 and the
  stable pods keep serving. `progressDeadlineSeconds: 300` with `progressDeadlineAbort: true`
  aborts a release whose new pods do not become available. 3 old ReplicaSets and 6 successful
  and 6 failed AnalysisRuns (two per weight) are kept.
- **Prediction log.** The pods write their prediction log to the object store
  (`predictionLogSink: s3`, bucket `predictions`, key of the Secret `predictions-writer`, writer
  id = pod name). Key layout (brief 3.2):
  `green/dt=<date>/model_version=<v>/<pod>-<UTC time>-<seq>.jsonl.gz`; each record carries
  `traffic_class` (`live` or `warmup`) and `writer_id`.

## Alerts and dashboard

- `ModelReleaseAborted` (critical): `rollout_info{exported_namespace="serving", name="model-api"}`
  with phase `Abort`, `Timeout` or `Error` is 1 (the controller's metric names the Rollout's
  namespace `exported_namespace`). Fires at once.
- `ModelApiReplicasAtMaximum` (warning): the autoscaler's current replicas >= its maximum (4) for
  15 minutes.
- Dashboard "Model API", row "Releases": pods and ready pods per ReplicaSet hash
  (kube-state-metrics, owner = the Rollout), Rollout phase (`rollout_info`), canary step under
  analysis (from the AnalysisRun names; the controller exports no step metric), replicas wanted
  by the autoscaler (desired, current, min, max) and the autoscaler's CPU against its target.
  Every query was checked against the cluster's Prometheus before it was committed.

## Measurements (8 December 2026; shared machine)

The drills of `scripts/cluster_smoke.py` start a release without a Git change: a temporary Helm
parameter on the Application `model-api` (a pod-template annotation, or `model.version`),
removed at the end. A client sends one prediction every 100 ms on a new connection (2 s
timeout) through the NodePort during the whole drill.

### Smoke (`smoke-m3p1b-20261208.json`)

24 of 25 checks passed, among them `rollout` (Healthy, the nine steps, both templates, deadline
300 s with abort), `autoscaler` (target the Rollout, 1-4, 70 %, reading CPU), `prediction_log`
(the live and the warm-up test request were in the bucket after 6.15 s under
`green/dt=2023-12-14/model_version=1/<pod>-<time>-<seq>.jsonl.gz`, marked `live` and `warmup`,
writer = pod name; the pod's key may put into `predictions` but is refused get on `predictions`,
put, get and list on `raw`, put on `monitoring` and list on `features`), `argo_rollouts_controller`
(target up, `rollout_info` phase `Completed`) and `pod_security_argo_rollouts`. The failed check
`platform_applications` only reflects that, during this work, three Applications tracked the
work branch and the others `main` (docs/issues/cluster.md).

### Canary release under constant load (`canary-release-r{1,2,4}-m3p1b-20261208.json`)

`--replicas` sets the autoscaler's minimum for the drill. In the run with 1 replica the
autoscaler went up to 4 replicas about 52 s into the release, in the run with 2 to 3 (the client,
the warm-up traffic and new pods loading their model against a CPU request of 250m).

| Minimum replicas | Total (s) | 25 % step (s) | 50 % step (s) | 100 % step (s) | Share of new pods at 25 / 50 / 100 % | Error-rate readings | p95 readings (s) | Client requests during the release (failed) | Warm-up records on old pods |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 458.92 | 150.13 | 148.94 | 156.97 | 0.5 / 0.5 / 1.0 | all 0 | 0.061-0.093 | 4590 (0) | 0 of 600 |
| 2 | 453.26 | 149.78 | 150.17 | 149.94 | 0.3333 / 0.5 / 1.0 | all 0 | 0.048-0.074 | 4533 (0) | 0 of 600 |
| 4 | 459.13 | 149.68 | 149.76 | 157.47 | 0.25 / 0.5 / 1.0 | all 0 | 0.048-0.092 | 4592 (0) | 0 of 600 |

No request failed in any release (PR3). Each warm-up Job answered 200 of 200 (statuses 200) in
47.14-48.95 s. The prediction log of each release held 600 warm-up records, every one written by a
pod of the new ReplicaSet (writer id = pod name), and none by an old pod.

### Canary abort with a faulty version (`canary-abort-{failing,slow}-run2-m3p1b-20261208.json`)

The drill registers a faulty copy of version 1 with `python -m harness faults register` against
the cluster's MLflow, releases it with the Application parameter `model.version`, then removes
the parameter (the Rollout returns to the stable template) and the faulty version.

| | failing (version 7) | slow, 300 ms (version 8) |
|---|---|---|
| Failed reading | `error-rate` = 1 (first reading of the 25 % step, run `model-api-7f4bfb6964-17-2`) | `p95-latency` = 0.492 s (first reading of the 25 % step, run `model-api-c7c449856-19-2`) |
| Rollout message | `Metric "error-rate" assessed Failed due to failed (1) > failureLimit (0)` | `Metric "p95-latency" assessed Failed due to failed (1) > failureLimit (0)` |
| Start to abort (s) | 101.08 | 175.25 |
| Abort to only stable pods (s; PR6 limit 300) | 18.4 (met) | 18.58 (met) |
| `ModelReleaseAborted` firing after the abort (s) | 35.11 | 20.03 |
| Stable pods during the drill | same hash throughout, at least 2 ready | same hash throughout, at least 3 ready |
| Client during the canary phase | 1195 sent, 269 answered with 500 by the faulty pod | 1222 sent, 0 failed; 251 answered by version 8, 536 slower than 100 ms (p95 419.58 ms) |
| Warm-up | 200 of 200 answered (all 500) | 200 of 200 answered (all 200, 120.47 s) |
| Restore to Healthy after removing the parameter (s) | 8.06 | 5.01 |

Without a traffic router the faulty pod takes its pod share of live traffic until the abort: in
the `failing` run 269 live requests got a 500 before the release was stopped. This is the cost of
a basic canary and is reported, not hidden.

The first attempt of both drills (`canary-abort-failing-m3p1b-20261208.json`,
`canary-abort-slow-m3p1b-20261208.json`) did not test the analysis: the faulty versions could not
be loaded in the pod (code path written on Windows), so the release was aborted by the progress
deadline after 302.92 s and 435.33 s; only stable pods 7.66 s and 18.6 s later; no wrong
answers. The harness was corrected (docs/issues/cluster.md) and a container proof
(`faulty-version-load-proof-m3p1b-20261208.txt`) showed both kinds loading in a model API pod
before the second attempt.

### Self-heal, manual change, footprint

- `self-heal --replicas 1` (`self-heal-r1-m3p1b-20261208.json`): the one API pod was deleted; the
  Rollout was fully ready again after 12.56 s (new pod 12.0 s from creation to ready). The client
  got 55 failures of 213 requests (53 connection errors, 2 time-outs) while no pod was ready: with
  one replica there is no second pod to take over. (The drill first waited 293.63 s until the
  autoscaler was back at one replica.)
- Manual change (`gitops-drift-m3p1b-20261208.json`): the replica count belongs to the
  autoscaler, so the drill patches the autoscaler by hand (`maxReplicas` 4 -> 6). Argo CD put 4
  back after 1.66 s; Application `Synced` and `Healthy` after 2.52 s (limit 180 s); 126 client
  requests, 0 failed.
- Footprint (`footprint-idle-m3p1b-20261208.json`, 120 s, 5 s interval, no drill load but 3 API
  pods still running because the autoscaler had not scaled down yet, and Airflow DAG pods of
  another worker in `mlops-core`): Argo Rollouts controller 33.8 MiB, 0.16 % CPU on average;
  `serving` 625.5 MiB over 8 containers (3 API pods and finished warm-up Job pods); node 6590.24
  MiB mean, 6784.0 MiB peak.

### Autoscaling, FR12 (`autoscale-m3p1b-20261208.json`)

Load: worker threads on the host, each sending one request with 20 trips after the other (new
connection each), 2 more threads every 45 s until the autoscaler wants more replicas; hold 120 s
after that, then stop and wait for the return to the minimum. The drill first waited 167.69 s
for the autoscaler to be back at one replica after the earlier drills.

- With the first 2 threads (11.4-18.0 requests/s, i.e. about 230-360 trips/s, answered by one
  pod) the autoscaler read 393 % CPU of the request at 48.7 s and asked for 4 replicas at once
  (the maximum); 4 pods were ready at 54.1 s.
- Holding the same 2 threads with 4 pods: 15.5-29.3 requests/s, CPU 400 % falling to 149-166 %
  (above the 70 % target, so the autoscaler stayed at 4). No request failed during the whole
  drill.
- After the load stopped (168.8 s) the CPU reading fell to 0-1 % within about 60 s, but the
  replicas stayed at 4 for the default scale-down stabilisation window (5 minutes) and went back
  to 1 at 511.6 s: 342.8 s from the end of the load to one replica.
- `ModelApiReplicasAtMaximum` did not fire: the maximum was held for less than its 15 minutes.

The drill shows that the autoscaler adds and removes replicas; it is not the load test of PR1 and
PR2 (experiment E9 of milestone M4), and it did not search for the highest request rate one or
four pods can serve.

## Limits and known properties

- The share of new pods per step is a pod ratio (see "How a release runs").
- Live requests that reach a faulty canary pod before the first failed reading are answered by
  it (269 answers with 500 in the `failing` drill).
- With one replica, deleting the pod causes failed requests until its replacement is ready
  (55 of 213 in the self-heal drill); the default minimum of the autoscaler is 1.
- One pod at its CPU request (250m) reaches several times the 70 % target with a light load, so
  the autoscaler jumps straight to its maximum of 4.
