# Load test of the model API: PR1, PR2 (experiment E9)

Milestone M4, experiment E9. The report's requirements:

- **PR1**: the 95th percentile of the prediction latency of the API is at most 100 ms at
  50 requests/s, with warm pods and the autoscaler active (1 to 4 replicas).
- **PR2**: a throughput of at least 200 requests/s with at most four replicas and an error rate
  below 1 %.

`scripts/load_test.py` sends a constant request rate at levels from 10 to 300 requests/s to the
model API in the kind cluster `mlops` and measures latency, error share and the autoscaler's
scale-up and return. Its levels also serve the autoscaling requirement FR12. It changes nothing
in the cluster and on GitHub. The run of record is `reports/load-test-20261210T034404Z/`
(section "Result of the run of record"): PR1 met, PR2 not met. A supplementary run at 60 to 90
requests/s (`reports/load-test-20261210T071952Z/`, section "Supplementary run of 2026-12-10")
started from one pod, failed at every level and gives no verdict.

`scripts/cluster_smoke.py autoscale` is a different drill: it raises a thread-based load until
the autoscaler adds replicas (docs/releases.md) and does not measure PR1 or PR2.

## Components

| Part | What | Source |
|---|---|---|
| Load generator | vegeta v12.13.0, official release asset `vegeta_12.13.0_linux_amd64.tar.gz`, sha256 `e8759ce45c14e18374bdccd3ba6068197bc3a9f9b7e484db3837f701b9d12e61` (from `vegeta_12.13.0_checksums.txt` of the release; equal to the asset digest GitHub lists) | github.com/tsenart/vegeta, release v12.13.0 |
| Tool cache | the archive is downloaded once into `%LOCALAPPDATA%\mlops-load-test\vegeta-12.13.0\` (outside Git, `--tool-cache`); its sha256 is checked on every run and a mismatch is refused; the binary is extracted afresh from the checked archive | `scripts/load_test.py` (`ensure_vegeta`) |
| Container | `alpine:3.24.1@sha256:28bd5fe8...943f8b`, the image the repository already pins (tag and digest) for the Airflow XCom sidecar; one long-lived container per run on the Docker network `kind`, vegeta mounted read-only at `/opt/vegeta`, the result folder at `/work`; removed at the end | `deploy/kind/airflow-values.yaml`; `tests/deploy/test_load_test.py` keeps the two pins equal |
| Target | `http://mlops-control-plane:30800/v1/predict`: the NodePort of the node container, read at run time from `service.nodePort` of `deploy/kind/model-api-values.yaml` and checked against the live Service | `deploy/kind/model-api-values.yaml`, `deploy/kind/cluster.yaml` |
| Requests | `POST /v1/predict`, one trip per request; 1,000 distinct trips of the validated batch 2023-12 (`data/validated/green/2023-12/`), chosen from the evaluation population (record rules of `configs/data_contract.yaml`) with `numpy.random.default_rng(42).choice(n, 1000, replace=False)`, bodies built by `trip_request` of `scripts/e2e_compose.py` and checked with the API's request model (`model_api.schemas`, limits of `configs/serving.yaml`); cycled in that order at every level | `scripts/load_test.py` (`select_trips`) |
| Traffic class | header `X-Traffic-Class: warmup`, as the release warm-up and the replay's background load send it: the requests are recorded in the prediction log as `warmup`, and the monitoring of live traffic ignores them | `services/model-api/src/model_api/app.py` |
| Client settings | constant rate (`-rate=<r>/1s`), keep-alive on, time-out 10 s per request, vegeta's default workers (more are added when needed to keep the rate) | `attack_command` |

## Protocol of a run of record

1. **Preconditions** (checked and recorded; when one fails the run is refused, no request is
   sent, and `result.json` has `"status": "refused"`): Rollout `model-api` in phase `Healthy`;
   its ready replicas equal to the autoscaler's minimum; no pod of a promotion run
   (`open-pull-request-*`, `wait-merge-*`, `wait-rollout-*`, `revert-*`) Pending or Running in
   `mlops-core`; the NodePort of the values file equal to the Service's; the node container
   `mlops-control-plane` on the network `kind`. Recorded with them: the deployed model version
   (`MODEL_VERSION` of the pod template), the image and its digest, the image ids of the pods,
   the autoscaler's bounds and target, the Docker VM's CPUs and memory.
2. **Levels**: 10, 25, 50, 100, 200, 300 requests/s (`--rates`), 180 s each (`--step-seconds`),
   one after the other without a pause (each level is one `docker exec` of `vegeta attack` in
   the running container), one run.
3. **Samples** every 5 s from the start of the first level until the end: ready replicas
   (`status.readyReplicas` of the Rollout), the autoscaler's current and desired replicas and its
   CPU reading (average utilisation of the request), the API pods and the sum of their restarts.
4. **Return**: after the last level, the seconds until the autoscaler's current replicas and the
   ready replicas are back at its minimum, with a limit (`--return-limit`, default 900 s;
   reaching the limit is recorded as `"limit_reached": true`, not as an error). vegeta's reports
   are produced in this phase, after the load.

## Definitions

Per level, computed by the script from vegeta's raw results (send time, latency, status code,
error of every request), for the whole level and separately for its last 60 s; vegeta's own JSON
report of the level is stored next to it in `result.json` and as a file.

| Field | Definition |
|---|---|
| `requests` | requests sent in the window |
| `offered_rate_per_s` | requests / (last send time - first send time): the rate actually offered (vegeta's `rate`) |
| `successes_2xx` | answers with a 2xx status |
| `errors`, `error_share` | every request without a 2xx answer, time-outs and connection errors included (vegeta records status 0 for them); share of `requests` |
| `successes_per_s` | 2xx answers / (end of the last answer - first send time) |
| `latency_s` | mean, median (`p50`), `p95`, `p99`, `max` in seconds over all requests of the window (time-outs and errors included), percentiles linear-interpolated (numpy's default) |
| `status_codes` | count per status code (`0`: no HTTP answer) |
| `first_errors` | the first 5 distinct error texts in send order (`HTTP <code>` when vegeta gives none) |
| `last_60_s` | the requests sent at least `step_seconds - 60` s after the level's first request |
| `replicas` | ready and desired replicas at the start (the last sample at or before the level's start) and the end (the last sample in the level), their maxima, the highest CPU reading, the restarts at start and end |
| `scale_up` | seconds from the level's start to the first sample in the level with more desired replicas than at its start, and to the first sample from then on in which the ready replicas reach the desired ones (null when the desired replicas did not rise in the level; that second sample may lie after the level, `ready_after_level_end`) |
| `client_limited` | `true` when the offered rate is below 99 % of the level's target: the client, not the API, was the limit |

The level's start is the moment the attack command was started on the host; the samples have
a resolution of 5 s, so scale-up times are known to within 5 s.

## Rules (fixed before any run; also written into `result.json` under `rules`)

- `pr1_met`: at the level of 50 requests/s, the 95th percentile of the latency over the **whole**
  level is at most 0.100 s. The value of the last 60 s is reported next to it and does not
  change the verdict.
- `pr2_met`: at the level of 200 requests/s, the error share over the whole level is below 1 %,
  the rate actually offered is at least 99 % of 200/s, and the maximum of ready replicas sampled
  in the level is at most 4. The level of 300 requests/s is reported and does not change the
  verdict.
- A level whose offered rate is below 99 % of its target is marked `client_limited: true`.

The limits 100 ms, 200/s, 1 % and 4 replicas are the report's; they are constants of the script,
not options. A verdict is `null` when its level was not run (for example with other `--rates`)
or the run did not complete.

## How to run

From the repository root, with Docker Desktop and the kind cluster `mlops` running, nothing else
loading the machine, and the autoscaler back at its minimum:

```sh
uv run python scripts/load_test.py --trial      # 10 requests/s for 20 s: tool path check only
uv run python scripts/load_test.py              # run of record: 6 x 180 s + return (<= 900 s)
```

`--data-root <dir>` points to another `data/` (for example from a git worktree, which has none).
The run of record takes 18 minutes of load plus the return to the minimum (the autoscaler's
default scale-down stabilisation is 5 minutes; the autoscale drill in docs/releases.md needed
342.8 s; at most `--return-limit`, 900 s) plus about a minute of set-up and reports. The exit
code is 0 when the run completed (whatever the verdicts) and 1 when it was refused or failed.

`--trial` runs one level of 10 requests/s for 20 s (200 requests), gives no verdicts
(`pr1_met`/`pr2_met` are `null`) and marks the result `"trial": true`; its folder is
`reports/load-test-trial-<UTC stamp>/`. Its numbers are not results.

Two trials checked the tool path on 9 December 2026, from a git worktree with uncommitted changes
(`"dirty": true`) and while the final replay experiment was using the cluster:
`reports/load-test-trial-20261209T074436Z/` (its console file is still `console.log`, see
docs/issues/cluster.md) and `reports/load-test-trial-20261209T075103Z/`. They are trials, not
results.

## Result of the run of record

`reports/load-test-20261210T034404Z/` (`result.json`): `status: completed`, `trial: false`,
10 December 2026, 03:44:04 to 04:10:20 UTC, commit `ee59c3e`, `dirty: false`, model version 9,
preconditions `ok` (Rollout `Healthy` with 1 ready replica, autoscaler 1 to 4). Every value
below is read from `result.json`; latencies in seconds.

| Level (req/s) | Requests | 2xx | Error share | p95 whole level | p95 last 60 s | Ready replicas start -> end (max) | Pod restarts start -> end |
|---|---|---|---|---|---|---|---|
| 10 | 1,800 | 1,800 | 0.0 | 0.031219894 | 0.030844544 | 1 -> 2 (2) | 0 -> 0 |
| 25 | 4,500 | 4,500 | 0.0 | 0.032308453 | 0.032861753 | 2 -> 4 (4) | 0 -> 0 |
| 50 | 9,000 | 9,000 | 0.0 | 0.03463813 | 0.03602371 | 4 -> 4 (4) | 0 -> 0 |
| 100 | 18,000 | 162 | 0.991 | 10.001074318 | 10.001111508 | 4 -> 4 (4) | 0 -> 0 |
| 200 | 36,000 | 3 | 0.999916667 | 10.001095372 | 10.001098295 | 4 -> 3 (4) | 0 -> 8 |
| 300 | 54,000 | 111 | 0.997944444 | 10.001077348 | 10.00109148 | 3 -> 0 (3) | 8 -> 18 |

- No level was `client_limited`. From 100 req/s most requests ended with the client time-out of
  10 s (status 0: 17,838 at 100 req/s, 35,995 at 200 req/s, 42,607 at 300 req/s; status 503: 2
  at 200 req/s, 11,282 at 300 req/s).
- **PR1 met** (`pr1_met: true`): p95 0.03463813 s over the whole 50 req/s level, limit 0.1 s.
- **PR2 not met** (`pr2_met: false`): error share 0.999916667 at an offered 200.005972 req/s with
  at most 4 ready replicas. The API answered every request up to 50 req/s and failed from
  100 req/s; no rate between 50 and 100 req/s was measured in this run. The supplementary run
  below measured 60 to 90 req/s, but from other start conditions, so it does not close that gap.
- Autoscaler: 1 -> 2 replicas in the 10 req/s level (34.8 s to the higher desired count,
  39.796 s until ready), 2 -> 4 in the 25 req/s level (34.52 s, 44.524 s); back at the minimum
  462.366 s after the last level (limit 900 s not reached).
- Kubernetes events of namespace `serving`, saved after the run
  (`reports/cluster/load-test-events-20261210T041056Z.json`): from 03:56:35, in the 200 req/s
  level, liveness and readiness probes of the four pods timed out, and containers were restarted
  after failed liveness probes ("Container model-api failed liveness probe, will be restarted").
  The cause of the failures from 100 req/s was not examined beyond these files; issue block "The
  model API failed from 100 requests per second in the load test of record" in
  docs/issues/cluster.md. Details: docs/final-replay.md, section 7.

## Supplementary run of 2026-12-10 (60 to 90 requests/s)

`reports/load-test-20261210T071952Z/` (`result.json`): `status: completed`, `trial: false`,
10 December 2026, 07:19:52 to 07:47:40 UTC, commit `cb00710`, `dirty: false`, model version 9,
image `sha256:2a2c2281...` (the image of the timed deployment, docs/cluster.md), preconditions
`ok` (Rollout `Healthy` with 1 ready replica, autoscaler 1 to 4). Levels 60, 70, 80 and
90 requests/s (`settings.rates_per_s`), 180 s each, with the requests and client settings of the
run of record (time-out 10 s). It is a supplement: the run of record above stays the basis of
the PR1 and PR2 verdicts, and this run gives none (`pr1_met` and `pr2_met` are `null`, no level
of 50 or 200 requests/s). Every value below is read from `result.json` and `samples.csv`;
latencies in seconds.

| Level (req/s) | Requests | 2xx | Error share | Status codes | p95 whole level | 2xx in the last 60 s | Ready replicas start -> end (max) | Pod restarts start -> end |
|---|---|---|---|---|---|---|---|---|
| 60 | 10,800 | 26 | 0.997592593 | 0: 10,774; 200: 26 | 10.001075439 | 0 of 3,600 | 1 -> 4 (4) | 0 -> 0 |
| 70 | 12,600 | 0 | 1.0 | 0: 12,600 | 10.001075665 | 0 of 4,200 | 4 -> 4 (4) | 0 -> 0 |
| 80 | 14,400 | 0 | 1.0 | 0: 14,400 | 10.001080468 | 0 of 4,799 | 4 -> 4 (4) | 0 -> 0 |
| 90 | 16,200 | 0 | 1.0 | 0: 16,200 | 10.001071723 | 0 of 5,400 | 4 -> 4 (4) | 0 -> 0 |

- No level was `client_limited` (offered 60.005731 to 90.00526 per second). The only error text
  of every level is the client time-out ("context deadline exceeded (Client.Timeout exceeded
  while awaiting headers)"); no answer had status 503.
- Autoscaler (`levels[0].scale_up`, `samples.csv`): desired replicas 1 -> 2 at 9.803 s into the
  first level (both ready at 19.804 s), 2 -> 4 in the sample at 40 s, 4 ready from the sample at
  55 s. Its CPU reading (percentage of the request) was 140 % from 10 s and 399 or 400 % in every
  sample from 40 s to the end of the run.
- Return: in all 180 samples of the return phase (07:32:42 to 07:47:37) 4 replicas were ready
  and the CPU reading was 399 or 400 %; the minimum was not reached within the limit
  (`return_to_minimum`: `reached: false`, `limit_reached: true`, 900 s). No pod restarted in the
  run.

**Different start conditions.** The run of record reached 50 requests/s through the levels of
10 and 25 requests/s, and four replicas were ready before its 50 req/s level began. This run
started directly at 60 requests/s with one ready pod, and four replicas were ready only 55 s into
its first level. The two runs are therefore not one series, and this run gives no highest rate
without errors: a rate between 50 and 100 requests/s reached with four warm replicas was not
measured.

**State after the run.** `reports/cluster/overload-state-20261210T075522Z.json`, a read-only
observation at 07:55:22Z, 22 min 43 s after the end of the last level:

- Rollout `Healthy`, 4 of 4 pods ready, 0 restarts; autoscaler at 4 replicas with an average CPU
  reading of 200 % (501m).
- Two pods, `model-api-6c8b5756d6-6vjnd` (added at 07:20:07Z) and `model-api-6c8b5756d6-pdm2g`
  (the pod from before the run), used 1000m and 1001m CPU, their limit of one CPU
  (`deploy/charts/model-api/values.yaml`), with 9,810 and 9,670 requests in flight
  (`model_api_http_requests_in_flight`). Their last access-log lines were answers with status 200
  and durations of 1,859.2 to 1,872.7 s, logged at 07:55:20Z to 07:55:23Z: requests sent at
  07:24:09Z to 07:24:24Z (log time minus duration), in the 70 requests/s level.
- The two pods added at 07:20:37Z (`...-5dtjm`, `...-xstl7`) used 2m CPU with 1 request in
  flight. Their last answers to `/v1/predict` were logged at 07:52:33Z and 07:53:06Z with
  durations of up to 1,237.4 s; three of them were requests sent after the run had ended
  (07:48:27Z, 07:49:29Z and 07:51:14Z), which waited 246.8, 216.6 and 112.3 s.

What the files show: the service accepts every request and works through its queue after the
clients have given up (time-out 10 s); no request was refused and nothing shed load. The cause
was not examined further.

**Hand action.** A smoke check at about 07:51Z failed in `api_predict` and `prediction_log` with
a read time-out of 10 s; its output was not kept as a result file. At 07:55:34Z the two busy pods
were deleted by hand (`kubectl -n serving delete pod model-api-6c8b5756d6-6vjnd
model-api-6c8b5756d6-pdm2g`; the command and its time are the operator's record, not a result
file). The Rollout replaced them: `...-pcxtm` and `...-tbrv9` were created at 07:55:35Z and were
ready 5 s later (`reports/cluster/smoke-after-overload-recovery-20261210T075626Z.json`, check
`api_pods`). The smoke check in that file (07:56:26Z to 07:57:50Z) passed 32 of 32 checks: a
prediction in 150.09 ms (`api_predict`), the prediction-log records of both new pods in the
bucket (`prediction_log`), Rollout `Healthy` with 4 ready replicas, autoscaler reading 0 % (2m).
Issue block: "The model API did not recover by itself after the supplementary load test" in
docs/issues/cluster.md.

## What it writes

A new folder `reports/load-test-<UTC stamp>/` (`--out` sets another; an existing folder is
refused):

| File | Content |
|---|---|
| `result.json` | settings, tool (version, asset, sha256 of archive and binary, image, network), requests (source file sha256, choice, target URL), preconditions, rules, levels, return to the minimum, verdicts, stated limits, git commit; also printed on stdout |
| `samples.csv` | every 5-s sample (`t_s` since the first sample, UTC time, phase, replicas, CPU, pods, restarts, error of a failed reading) |
| `level-<rate>-report.json` | vegeta's JSON report of the level |
| `level-<rate>-hist.txt` | vegeta's histogram report, buckets 0, 10, 25, 50, 75, 100, 150, 200, 300, 500 ms, 1, 2, 5, 10 s |
| `console.txt` | the log lines of the run (also on stderr; `.txt`, as in the other report folders, because Git ignores `*.log`) |
| `raw/` | vegeta's raw results (`level-<rate>.bin`), their CSV encoding and the targets file; ignored by Git (`.gitignore`), kept in the local folder |

## Limits that must be stated

- The load generator runs on the same workstation as the cluster (one Docker Desktop VM): the
  client's CPU use competes with the API's, and the client can become the limit
  (`client_limited`).
- One node: the kind cluster `mlops` has a single node; the replicas share its CPUs.
- One run per level: no repetition, so no spread between runs is known.
- Requests of one trip each: the API's batch requests (up to 100 trips) are not tested.
- Latency is measured by the client inside the Docker network (through the NodePort and
  kube-proxy), not by the API's own histogram.
- The requests are marked `warmup`; Prometheus metrics of the API count them like any other
  request.
