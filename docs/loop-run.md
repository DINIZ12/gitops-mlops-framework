# Closed-loop run of 8 and 9 December 2026 (milestone M3)

The first closed-loop run on the kind cluster: the replay driver (`docs/replay.md`) sent the trips
of 2024-01 and 2024-02 day by day to the model API, and the pipeline DAGs (`docs/dags.md`)
monitored, retrained and promoted. Three tests through the promotion DAG ran outside the driver:
the promotion of version 2 by hand while the driver was stopped (its own promotion had failed),
and, after the driver had finished, a rollback test with a faulty version and a manual-approval
test. The evidence was collected and analysed on the morning of 9 December.

Every value below is read from the file named next to it or in "Evidence". Times are UTC.
Pull-request facts come from GitHub (`gh pr view`) and from the collected
`github/pull_requests.json`. Short names: `loop/` is `reports/replay/m3-loop-20261208/`,
`collected/` is `loop/collected-20261209T063658Z/`, `analysis/` is
`loop/analysis-20261209T063940Z/`.

## 1. What was run

**Cluster.** The cluster was rebuilt before the run. The first call of
`scripts/cluster_bootstrap.py` (`reports/cluster/bootstrap-20261208T180024Z.json`, 18:00:24 to
18:27:07) trained and registered version 1 (`reports/cluster/train-2023-12-20261208T180024Z.json`:
batch 2023-12, seed 42, MAE 2.668716115371728, gate `pass`) and then failed at the step
`platform-apps` (`ok: false`; issue "The bootstrap timed out at `platform-apps` because `main`
moved while it waited" in `docs/issues/cluster.md`). The second call
(`bootstrap-20261208T182805Z.json`, 18:28:05 to 18:39:45, commit `02a4374`, `dirty: true`) ended
with `ok: true`
after 700.33 s; its smoke test (`reports/cluster/smoke-20261208T182805Z.json`) passed 32 of 32
checks with version 1.

**Driver run** (`loop/`): `python -m harness replay run` with these options (`summary.json`,
`options`):

| Option | Value |
|---|---|
| Months | 2024-01 and 2024-02, every day |
| Scenario | S1 on 2024-02: `S1_covariate_distance_x1.2`, factor 1.2, on raw records; 50,731 of 53,577 rows changed, duplicate share 0.0; shifted file `files/green_tripdata_2024-02.parquet`, sha256 `de464a58...` (`summary.json`, `scenario`, `files`) |
| Trips per request | 100 |
| Poll, settle time, asset wait | 5 s, 12 s, 180 s |
| Background load | month 2023-12, 5 requests per second |
| Strict counts | off |

The run started at 18:40:06 and finished at 22:01:55 on 8 December (`state.json`, `started_utc`,
`finished_utc`): `finished: true`, 124 of 124 steps done, 60 days replayed (`summary.json`). The
JSON result files `summary.json`, `days.json`, `timeline.json` and `dag_runs.json` were written at
22:01:55 by the last resume and record commit `62ff64b`, `git_dirty: false`. That commit is the
merge of pull request #40 at 21:51:28 (GitHub), after the start of the run; the files hold no
commit for the parts that ran before the last resume.

**Resumes** (`state.json`, `resumed`):

- **19:02:13.** The driver had stopped on a refused replace of its state file (issue "The replay
  driver stopped when the replace of its state file was refused (WinError 5)" in
  `docs/issues/robustness.md`). `timeline.csv` has no entry for this stop: the last step done
  before it is `2024-01/21/monitor` (finished 19:01:12), and `2024-01/22/send` was done after the
  resume (19:02:14 to 19:02:15). The resume sent one request of 2024-01-22 again (`docs/replay.md`,
  "Resume"): the collected prediction log holds 1,863 live records with the pick-up date
  2024-01-22 (`collected/predictions/counts.csv`), and the API accepted 1,764 trips of that day
  (`days.csv`).
- **22:00:22.** The driver had stopped at 19:56:08 in the step `2024-02/ingest`, because the
  promotion run it waited for had failed (`timeline.csv`, status `stopped`; section 3). The resume
  repeated that step: a second `ingestion` run of 2024-02
  (`replay__ingestion__2024-02-ingest__20261208T220023Z_f1bfbc`; the first was
  `replay__ingestion__2024-02-ingest__20261208T194614Z_a5fbf6`) found the raw file `unchanged`,
  passed the contract and built the 49,655 feature rows again; its asset event started a
  `monitoring` run and a `training` run, which decided `skip` with the reason `cooldown`
  (`collected/airflow/task_instances.json`). No trips were sent again.

**Seconds in steps:** 4,588.4 s (`summary.json`). By kind of step (`timeline.csv`): send 134.71 s
(60 steps), monitor 3,646.37 s (60), publish 0.78 s (2), ingest 806.53 s (3 entries: 2024-01, the
stopped 2024-02 step with 594.57 s, and its repeat with 92.29 s).

Outside the driver: promotion of version 2 from 21:42:45, while the driver was stopped
(section 3); after it had finished, the rollback test from 22:02:41 and the manual approval from
22:18:37 (sections 4 and 5); evidence collection at 06:36:58 and analysis at 06:39:40 on
9 December (sections 2 and 6).

## 2. Results of the driver run

| Item (`summary.json`) | Value |
|---|---|
| Days replayed; requests | 60; 2,232 |
| Trips sent; accepted; refused | 110,120; 104,332; 5,788 |
| DAG runs by DAG and state | `monitoring` success 63, `training` success 37, `ingestion` success 3, `promotion` failed 1 |
| Monitoring triggers (days) | `none` 27, `training` 33 |
| Retraining decisions | `skip` 35, `retrain` 2 |
| `gate_verdicts` (state of the task `quality_gate`) | `skipped` 35, `success` 2 |
| Gate verdicts (`trainings`, `gate_result`) | batch 2024-01 `reject`, batch 2024-02 `pass` |
| Promotions | 1 run, `failed`; `promotions_done` 0; `rollbacks` 0 |
| Serving version | 1 on every replayed day (`serving_version_by_day`) |
| Count mismatches | 7 days: 2024-01-22 to 2024-01-28 |
| Warnings | 7, one per count mismatch |
| Background load | none recorded |
| Seconds in steps | 4,588.4 |

- **Refused trips.** Every refused trip in `days.csv` was refused on `trip_distance` (reasons
  `trip_distance:greater_than` and `trip_distance:less_than_equal`).
- **Decisions** (`analysis/events.csv`): 34 skips with the reason `cooldown`, 1 with
  `no_condition` (the training run of the asset event of the 2024-01 ingestion), both retrains
  with `drift`.
- **Retraining of batch 2024-01:** run `manual__2026-12-08T19:16:21.013396+00:00`, monitoring date
  2024-02-04 (`conf.as_of`). The gate rejected the challenger: condition (i) failed, challenger
  MAE 2.4437 against the limit 2.4419; (ii) to (iv) passed. `register_challenger` returned
  `registered_version: None` (`records.json`).
- **Retraining of batch 2024-02:** run `asset_triggered__2026-12-08T19:46:42.234335+00:00_MxX0PYA0`
  after the 2024-02 ingestion. The gate passed ((i) 3.0031 against the limit 3.2084); version 2
  was registered (`records.json`, `registered_version` 2, MLflow run
  `11b206345c0c4549a5b3e941cb04c253`) and the run started the promotion
  (`promotion_triggered: true`).
- **Count mismatches.** Each warning says that the drift window of the following date
  (2024-01-23 to 2024-01-29) had 99 more live rows in the monitoring report than trips accepted
  by the API for its replayed dates, for example 12,629 against 12,530 for the window of
  2024-01-23 (`summary.json`, `warnings`; `days.csv`, `window_rows_reported`,
  `window_rows_expected`). Each of these windows contains 2024-01-22, the day with the repeated
  request (section 1). The other 53 days have `counts_match` true. Strict counts were off, so the
  warnings did not stop the driver.

**Evidence collection** (`collected/manifest.json`): `python -m harness replay collect` with
`keep_predictions` and `keep_models`, on 9 December from 06:36:58 to 06:37:23 (24.96 s), commit
`ebd0828`, read-only, `since` 18:40:06 (the run's start). Every one of the eleven parts ended
`ok`, exit code 0.

| Part | State | Counts |
|---|---|---|
| `monitoring` | ok | 100 objects: 37 decisions, 60 drift reports, 3 performance reports |
| `reference` | ok | 4 objects, 2 meta files |
| `predictions` | ok | 324 objects, 109,680 records (104,441 `live`, 5,239 `warmup`), 63 pick-up dates, 0 bad lines |
| `stores` | ok | `raw` 18, `validated` 12, `quarantine` 0, `features` 12, `tlc-mirror` 2 |
| `mlflow` | ok | 112 runs in 3 experiments, all `FINISHED`; 2 versions; alias `champion` = 1 |
| `models` | ok | 2 versions, 14 files, 100,365,274 bytes, 4 boosters equal to the logged `booster_sha256` |
| `airflow` | ok | 108 DAG runs (`ingestion` success 3, `training` success 37, `monitoring` success 63, `promotion` failed 3 and success 2), 1,249 task instances, 422 return values |
| `mail` | ok | 1 message (1 firing) |
| `alerts` | ok | 19 series, 4 firing: `AirflowDagRunFailed`, `ModelApiHighErrorRate`, `ModelApiHighLatency`, `ModelReleaseAborted` |
| `github` | ok | 43 pull requests listed, 14 kept (9 deploy, 4 promote, 1 revert) |
| `cluster` | ok | Rollout 1, AnalysisRuns 7, ReplicaSets 3, autoscaler 1, Applications 8, pods 41, events 8 (`serving`) and 90 (`mlops-core`) |

The collection covers everything in the cluster from the run's start up to 06:37 on
9 December, so it also holds the promotion, rollback and manual-approval runs made after the
driver had finished. That is why Airflow shows 5 `promotion` runs where the driver recorded one
(`collected/airflow/dag_runs.json`):

| Run | Version | State | Start | End | `triggered_by` | Section |
|---|---|---|---|---|---|---|
| `manual__2026-12-08T19:52:06.673106+00:00` | 2 | failed | 19:52:07 | 19:56:02 | `operator` | 3, inside the driver run |
| `replay__promotion__20261208T214245Z_4bd488` | 2 | success | 21:42:46 | 21:55:52 | `rest_api` | 3, repeat by hand |
| `replay__promotion__20261208T220241Z_2468e1` | 3 | failed | 22:02:41 | 22:05:10 | `rest_api` | 4, attempt 1 |
| `replay__promotion__20261208T220609Z_7fbc45` | 4 | failed | 22:06:09 | 22:15:37 | `rest_api` | 4, run 2 (expected rollback) |
| `replay__promotion__20261208T221837Z_d4e35b` | 1 | success | 22:18:37 | 22:34:08 | `rest_api` | 5 |

The model files and prediction objects kept by the two options stay in the local run folder and
are not committed (`docs/replay.md`, "Local-only files"); their indexes are.

## 3. Promotion of version 2

**First run, inside the driver run.** The training run of batch 2024-02 started the promotion run
`manual__2026-12-08T19:52:06.673106+00:00` (`loop/dag_runs.json`: run type
`operator_triggered`, configuration `{"version": "2"}`). `open_pull_request` opened pull request
#35 (`promote/model-v2`, created 19:52:19). `wait_merge` returned after 215.2 s with
`merged: false` and `reason: checks_failed`: the check `CI result` of GitHub Actions run
48147157881 had the conclusion `failure`. The task `not_merged` failed, the run ended `failed` at
19:56:02, and the driver stopped at 19:56:08 (`timeline.csv`). Pull request #35 was closed without
a merge at 21:30:31 (GitHub).

The failed checks are described in two blocks of `docs/issues/ci.md`: "Tests coupled to the
deployed model version failed the promotion pull request" and "The secret scan of the promotion
pull request failed on findings of another pushed branch". The test correction reached `main`
with pull request #38, merged at 21:42:24 (commit message: "Promotion and reset tests start from
the committed values file normalised to version 1; ..."); the allowlist entry for the other
branch's findings with pull request #36, merged at 21:29:11 (GitHub).

**Repeat by hand** (`reports/replay/m3-promotion-v2-20261209/dag-run.json`): `replay dag-run` at
21:42:45, run `replay__promotion__20261208T214245Z_4bd488`, configuration `{"version": 2}`.

| Task | Seconds | Result |
|---|---|---|
| `open_pull_request` | 16.46 | pull request #39 (`promote/model-v2`, base `04aa71d`) |
| `wait_merge` | 227.37 | `CI result` success; merged at 21:46:51 by the GitHub App (`gitops-mlops-bot[bot]`) |
| `wait_rollout` | 525.48 | `healthy`; steps 25 %, 50 % and 100 % reached with new-pod shares 0.3333, 0.5 and 1.0 |
| `finalize` | 8.21 | `promoted`, version 2, previous champion 1; reference data written (`nyc-green-duration/v2/reference.parquet`, reference MAE 3.003130860175157, validation month 2024-02) |

The run ended `success` at 21:55:52 (785.3 s). The background load during `wait_rollout` sent
2,613 requests from 21:47:01 to 21:55:44, 0 failed; 1,881 were answered by version 1 and 732 by
version 2. The smoke test afterwards (`smoke-after-promotion.json`, 21:58:33 to 22:00:15) passed
32 of 32 checks with version 2.

The driver's `summary.json` therefore shows no completed promotion (`promotions_done: 0`): the
successful promotion ran outside the driver, after the last replayed day, and version 2 served no
replayed day (`serving_version_by_day`).

## 4. Rollback test

**Attempt 1** (`reports/replay/m3-rollback-20261209/`: `faults-register.json`, `dag-run.json`,
`faults-remove-v3.json`). The faulty version 3 (`kind: failing`, from version 2) was registered
with `alias: null`, `alias_set: false`. Run `replay__promotion__20261208T220241Z_2468e1`
(version 3) ran from 22:02:41 to 22:05:10 and failed: `open_pull_request` failed in try 3 with
"version 3 of nyc-green-duration does not carry @challenger (aliases: none)"; the tasks from
`after_open` to `wait_rollout` ended `upstream_failed`, and no pull request was opened. Version 3 was removed. Issue
"The runbook registered the faulty version without the alias `challenger`" in
`docs/issues/robustness.md`.

**Run 2** (`faults-register-run2.json`, `dag-run-run2.json`). Version 4 (`failing`, from
version 2) was registered with the alias `challenger`. Run
`replay__promotion__20261208T220609Z_7fbc45` ran from 22:06:09 to 22:15:37 (568.0 s), state
`failed`, `expected_rollback: true`.

| Task | Start | Seconds | Result |
|---|---|---|---|
| `open_pull_request` | 22:06:10 | 12.85 | pull request #41 (`promote/model-v4`, base `62ff64b`), created 22:06:20 |
| `wait_merge` | 22:06:24 | 205.21 | `CI result` success; merged at 22:09:45 by the GitHub App |
| `wait_rollout` | 22:09:51 | 115.1 | `aborted` at 22:11:44: "RolloutAborted: Rollout aborted update to revision 3: Step-based analysis phase error/failed: Metric "error-rate" assessed Failed due to failed (1) > failureLimit (0)"; step 25 % reached (share 0.3333, 1 new and 2 old pods), steps 50 % and 100 % not reached |
| `revert` | 22:11:48 | 227.6 | pull request #42 (`revert/model-v4`), created 22:11:56, merged at 22:15:29 by the GitHub App; version 2 restored; tag `release_result` `reverted` at 22:15:32 |
| `release_failed` | 22:15:36 | 0.67 | `failed` (it fails the run after a revert, `docs/dags.md`) |

**AnalysisRun** (`collected/cluster/analysisruns-serving.json`): `model-api-86d99cb4d9-3-2`, of the
pod-template hash `86d99cb4d9`, which `replicasets-serving.json` labels as model version 4.
Created 22:11:14, phase `Failed`: `error-rate` measured `[1]` at 22:11:44 (failed), `p95-latency`
0.0194 s (successful). The warm-up AnalysisRun of the step before it (step index 1) is not among
the collected AnalysisRuns.

**Alerts** (`collected/alerts/alerts.csv`, first and last firing sample, step 30 s):
`ModelApiHighErrorRate` 22:11:36 to 22:16:06, `ModelReleaseAborted` (phase `Abort`) 22:12:36 to
22:16:36.

**Prometheus.** Both files were queried on 9 December; they hold the answers only. The queries
were `sum by (pod, status) (increase(model_api_http_requests_total[10m]))` at 22:16:00 and
`sum by (pod, status) (rate(model_api_http_requests_total[1m]))` from 22:05 to 22:18, step 15 s
(the query text is not stored in the files). Model versions of the pods from
`replicasets-serving.json` (`7c94d9547c` = version 2, `86d99cb4d9` = version 4).

Requests in the 10 minutes up to 22:16:00 (`prometheus-requests-10m-to-2216Z.json`; `increase`
extrapolates, so the values are not whole numbers):

| Pod | Model version | Status | Requests |
|---|---|---|---|
| `model-api-7c94d9547c-24d4w` | 2 | 200 | 819.55 |
| `model-api-7c94d9547c-qznc5` | 2 | 200 | 107.88 |
| `model-api-86d99cb4d9-gflhk` | 4 | 200 | 26.5 |
| `model-api-86d99cb4d9-gflhk` | 4 | 500 | 200 |

Request rates (`prometheus-request-rate-2205Z-2218Z.json`): `model-api-7c94d9547c-24d4w` status
200 in every sample from 22:05:00 to 22:18:00 (at most 5.38 per second);
`model-api-7c94d9547c-qznc5` status 200 from 22:11:30 to 22:16:30; `model-api-86d99cb4d9-gflhk`
status 200 and status 500 from 22:11:00 to 22:12:15, the status-500 rate not zero up to 22:12:00
(at most 4.18 per second). No other status occurs in the two files.

The driver's background client (`dag-run-run2.json`, `background`) sent 584 requests from
22:09:52 to 22:11:49 at 5 per second, 0 failed, all answered by version 2. The files do not record
which client sent the requests answered with status 500.

**Afterwards.** The smoke test (`smoke-after-rollback.json`, 22:16:45 to 22:18:15) passed 32 of 32
checks with version 2 and the head `d24de1c` (merge of pull request #42). Version 4 was removed
together with its alias `challenger` (`faults-remove-v4.json`).

## 5. Manual approval

- **Precondition** (`reports/replay/m3-manual-approval-20261209/set-challenger.json`, 22:18:29):
  the alias `challenger` was set by hand on version 1 (before: `champion` = 2; after:
  `challenger` = 1, `champion` = 2), because the promotion accepts only a challenger.
- **Run** `replay__promotion__20261208T221837Z_d4e35b`, configuration
  `{"mode": "manual", "version": 1}`, 22:18:37 to 22:34:08, `success`. The record comes from the
  collected Airflow data (`collected/airflow/dag_runs.json`, `task_instances.json`): the watcher's
  own result file was left empty when its command was stopped and is not in the repository (issue
  "The host-side watcher of the manual-approval run was stopped; its result file is empty" in
  `docs/issues/robustness.md`).

| Task | Start | Seconds | Result |
|---|---|---|---|
| `resolve_version` | 22:18:37 | 4.66 | `mode: manual`, version 1 |
| `open_pull_request` | 22:21:12 | 13.26 | try 2 (issue "Name resolution for GitHub timed out inside the cluster for about two minutes" in `docs/issues/cluster.md`); pull request #43 (`promote/model-v1`, base `d24de1c`), created 22:21:23 |
| `wait_merge` | 22:21:28 | 209.91 | manual mode, no check read (`check: null`); merged at 22:24:51 under the repository owner's account (`merged_by`) |
| `wait_rollout` | 22:24:59 | 537.85 | `healthy`; new-pod shares 0.25 (1 new, 3 old pods), 0.5 and 1.0 |
| `finalize` | 22:33:59 | 7.92 | `promoted`, version 1, previous champion 2, approver = the merging account; `reference_written: false`, reference MAE 2.668716115371728 (validation month 2023-12) |

- **Before the merge** (`pr-before-merge.json`, observed 22:24:45): pull request #43 `OPEN`,
  22 of 22 checks successful, `CI result` completed at 22:24:17 with `SUCCESS`.
- **AnalysisRuns** of the version-1 pod-template hash `587d896d7c`
  (`collected/cluster/analysisruns-serving.json`): six, all `Successful`: warm-up at step indexes
  1, 4 and 7, readings at 2, 5 and 8 with an error rate of 0 in all nine readings and a
  95th-percentile latency of 0.041 to 0.067 s.
- **Prometheus** (`prometheus-request-rate-2218Z-2300Z.json`; request rate per pod and status,
  22:18:00 to 23:00:00, step 15 s; the query is not stored in the file): status 200 only. The
  series of the version-2 pods `model-api-7c94d9547c-24d4w`, `-74q7t` and `-9scvp` end at
  22:32:00 at the latest; those of the version-1 pods run from 22:26:45 to 23:00:00
  (`model-api-587d896d7c-bh4bq`) and from 22:29:30 to 22:36:45 (`model-api-587d896d7c-v2brh`).
  No statistics of the background client exist for this run.
- **Smoke test** (`smoke-after-promotion.json`), run on 9 December from 06:34:48 to 06:36:43
  after a restart of the workstation: 32 of 32 checks with version 1 and the head `ebd0828`.
- **Reset script** (`reset-model-version.json`): `status: unchanged`, version 1, base commit
  `ebd0828`: `main` already held version 1.
- **Registry afterwards** (`collected/mlflow/versions.json`): `champion` = version 1 with the tags
  `promotion_pr` 43 and `previous_champion_version` 2; version 2 has no alias.

## 6. Analysis

`python -m harness replay analyse` wrote `analysis/` on 9 December at 06:39:40, at commit
`ebd0828` (`analysis/manifest.json`). Files: `analysis.md` (definitions and tables, no
interpretation), `monthly.csv`, `tests.json`, `requirements.json`, `events.csv`, `slices.csv` and
`manifest.json` (inputs with sha256, label and model checks). Replayed months: 2024-01 and
2024-02; none cut off.

| Month | Evaluation rows | Served by | E | E_B | E_b | E_0 | Report value | Difference |
|---|---|---|---|---|---|---|---|---|
| 2024-01 | 52,527 | version 1 | 2.4665 | 3.72547 | 3.18359 | 2.4665 | 2.4665 | 0 |
| 2024-02 | 49,655 | version 1 | 3.24071 | 3.72585 | 3.13701 | 3.24071 | 3.24071 | 0 |

Values as rounded in `analysis.md`; full values in `monthly.csv`. Labels (`monthly.csv`,
`labels_source`): 2024-01 the stored feature table of the main checkout, 2024-02 a feature table
built from the shifted file kept by the driver. Version 1 served every evaluation row, so `E`
equals `E_0` in both months.

| Item | Target | Value in the files | Verdict in the files |
|---|---|---|---|
| `rho_B` | >= 0.15 (PR9, H2a) | 0.234066 | met |
| `rho_L` | > 0 (H3) | 0 | not met |
| `E_b < E_B` (H2b) | Wilcoxon, Holm, level 0.05 | 2 pairs, p 0.25, Holm 0.5 | not significant; cannot reach significance (fewer than 6 pairs) |
| `E < E_b` (H2b) | same | 2 pairs, p 0.5, Holm 0.5 | not significant; cannot reach significance |
| `E < E_0` (H3) | same | 2 pairs, both differences 0 | not computable; cannot reach significance |
| PR4 | <= 30 min from the start of ingestion to the registered challenger or gate verdict | 1 batch measured (2024-02): 5.83148 min; the 2024-01 ingestion and the repeated 2024-02 ingestion had no gate verdict | met |
| PR5 | <= 30 min from the merge to the end of `wait_rollout` | version 2 (pull request #39) 8.86 min; version 1 (pull request #43) 9.11 min | met |
| PR6 | <= 300 s from the abort to only stable pods | 1 rollback (version 4): `abort_to_stable_seconds` empty, "no RolloutAborted event of this rollout in the collected events"; `git_revert_seconds` 227.6 | not assessed (`met_all: null`) |
| PR11 | >= 95 % of final runs without manual help | 106 of 108 (0.981481); failed: the first promotion run (`not_merged: checks_failed`) and the version-3 run (`open_pull_request`); the version-4 run is an expected rollback; manual interventions: the stopped step and the two resumes | met |
| PR12 | 100 % of training and monitoring runs with CPU time, peak memory and energy | 69 of 69 (63 drift, 4 performance, 2 training); CPU 2,301.08 s, energy 0.00461645 kWh; 1 run outside the replay not counted | met |

Sources: `tests.json` and `analysis.md` for the effect sizes and tests, `requirements.json` for
PR4 to PR12.

- **Serving fit** (`analysis/manifest.json`, `serving_fits`): version 1 reproduced exactly; its
  variant (a), variant (b) and B0 gave 2.668716115371728, 3.384195994803117 and
  4.113162097943934, equal to the logged values. Version 2 served no evaluation row and is not
  scored.
- **Label checks** (`analysis/manifest.json`, `labels`): for 2023-12 and 2024-01 the md5 of the
  stored raw file and of the feature table equal the cluster's ETags; for 2024-02
  `feature_table_md5_equals_cluster_etag` is `false` (analysis `9db0c8a9...`, cluster
  `c07dd90d...`).
- **Repeated trips** (`monthly.csv`): repeated-key records, label rows with such a key, records
  beyond the labels and unmatched log records: 408, 211, 1,205, 1,205 for 2024-01 and 212, 120,
  1,044, 1,044 for 2024-02. A trip sent twice enters `E` once (`analysis.md`).
- **Events** (`analysis.md`, "Loop events"): 2024-01: 23 retraining decisions; 2024-02: 14
  retraining decisions, 2 trainings, 2 gate verdicts, 1 registered challenger, 1 promotion run.
- **Slices** (`slices.csv`): 48 rows, per month and series (`loop`, `l0`) 12 slices of which 9
  eligible; the `loop` and `l0` rows are equal in every row.

## 7. Deviations and limits

- The first promotion run failed: its pull request #35 did not pass `CI result`
  (`loop/dag_runs.json`; `docs/issues/ci.md`, the two blocks named in section 3).
- The driver therefore stopped at 19:56:08 (`loop/timeline.csv`), and the successful promotion of
  version 2 ran by hand outside the driver (`reports/replay/m3-promotion-v2-20261209/dag-run.json`).
  No replayed day was served by a retrained model (`loop/summary.json`,
  `serving_version_by_day`).
- Resume at 19:02:13 after the stop on WinError 5; that stop has no timeline entry
  (`loop/state.json`; `docs/issues/robustness.md`, "The replay driver stopped when the replace of
  its state file was refused (WinError 5)").
- The resume at 19:02:13 sent one request of 2024-01-22 again: 99 more live records than accepted
  trips for that day (`collected/predictions/counts.csv`, `loop/days.csv`; `docs/replay.md`,
  "Resume").
- Count mismatches of 99 rows in the drift windows of 2024-01-23 to 2024-01-29, 7 warnings
  (`loop/summary.json`, `count_mismatches`, `warnings`).
- The resume at 22:00:22 repeated the step `2024-02/ingest`: a second ingestion run of 2024-02
  with its monitoring and training runs (`loop/timeline.csv`, `collected/airflow/`).
- The result files of the driver record one commit, `62ff64b`, written by the last resume; the
  commit of the earlier parts is not recorded (`loop/summary.json`).
- The first rollback attempt was refused: version 3 lacked the alias `challenger`
  (`reports/replay/m3-rollback-20261209/dag-run.json`; `docs/issues/robustness.md`, "The runbook
  registered the faulty version without the alias `challenger`").
- The manual-approval run needed a second try of `open_pull_request` after a DNS time-out
  (`collected/airflow/task_instances.json`; `docs/issues/cluster.md`, "Name resolution for GitHub
  timed out inside the cluster for about two minutes").
- The watcher of the manual-approval run was stopped; its result file is empty and not committed,
  and no statistics of the background client load exist for that run (`docs/issues/robustness.md`,
  "The host-side watcher of the manual-approval run was stopped; its result file is empty").
- The alias `challenger` was set by hand on version 1 for the manual-approval test
  (`reports/replay/m3-manual-approval-20261209/set-challenger.json`).
- The workstation restarted in the night; the evidence was collected at 06:36:58 on 9 December
  (`collected/manifest.json`; `docs/issues/cluster.md`, "The workstation restarted in the night;
  the evidence was collected five hours late").
- No Kubernetes events of the rollback or of the manual-approval roll-out are in the collected
  data (the events in `collected/cluster/events-serving.json` and `events-mlops-core.json` start at
  06:31:22 on 9 December), so PR6 `abort_to_stable_seconds` is not assessed
  (`analysis/requirements.json`).
- The alert e-mails of the rollback test are not in the collected data: `collected/mail/messages.json`
  holds one message, `[FIRING:1] ModelApiHighLatency`, sent at 06:37:07 on 9 December; the Mailpit
  container runs since 06:31:27 with one restart (`collected/cluster/pods-all.json`). The alert
  series are in the collected data (`collected/alerts/`; issue block on the restart in
  `docs/issues/cluster.md`).
- `ModelApiHighLatency` has firing samples from 18:41:06 on 8 December to 06:37:06 on 9 December,
  137 samples at a step of 30 s (`collected/alerts/alerts.csv`); not investigated.
- The canary pod of version 4 answered 200 requests with status 500 in the 10 minutes up to
  22:16:00, while the driver's background client recorded 0 failed requests; the client of the
  failed requests is not recorded (`prometheus-requests-10m-to-2216Z.json`, `dag-run-run2.json`).
- The warm-up AnalysisRun of the aborted canary step is not among the collected AnalysisRuns
  (`collected/cluster/analysisruns-serving.json`).
- The analysis's feature table of 2024-02 does not equal the cluster's feature object by md5
  (`analysis/manifest.json`, `labels.2024-02`); not investigated.
- The tests of H2b and H3 rest on 2 months and cannot reach significance (`analysis/tests.json`).
- The rebuild before the run needed a second bootstrap call (`reports/cluster/bootstrap-20261208T180024Z.json`;
  `docs/issues/cluster.md`, "The bootstrap timed out at `platform-apps` because `main` moved while
  it waited").

**Disagreements between sources** (both values are given; none is chosen):

- `registered` of the training run `manual__2026-12-08T19:16:21.013396+00:00`: the block "The
  replay summary marked a rejected training run as registered" in `docs/issues/robustness.md`
  says that `summary.json` keeps `registered: true`; the `summary.json` in `loop/` (written at
  22:01:55 at commit `62ff64b`, which contains pull request #38) gives `registered: false`, in
  line with `records.json` (`registered_version: None`).
- Merge time of pull request #36: 21:24 in the block "The secret scan of the promotion pull
  request failed on findings of another pushed branch" (`docs/issues/ci.md`); GitHub gives created
  at 21:24:59 and merged at 21:29:11.
- Delay of the collection: the title of the block on the restart in `docs/issues/cluster.md` says
  "five hours late"; its text gives the planned collection at about 22:35 on 8 December and the
  collection at 06:36 on 9 December (`collected/manifest.json`: 06:36:58).
- Live trips: `loop/summary.json` gives 104,332 accepted trips; `collected/manifest.json` gives
  104,441 live records. `collected/predictions/counts.csv` differs from `loop/days.csv` on two
  pick-up dates: 2024-01-22 (99 more records, the repeated request) and 2023-12-14 (10 live
  records, not a replayed date; their sender is not recorded).
- Promotions in 2024-02: `analysis/monthly.csv` gives `promotions` 0, `analysis/events.csv` one
  `promotion_run` (state `failed`); `monthly.csv` does not say whether a failed run counts.

## 8. Evidence

| Folder or file | Content |
|---|---|
| `reports/cluster/bootstrap-20261208T180024Z.json` | first rebuild before the run: `ok: false` at `platform-apps`; trained version 1 |
| `reports/cluster/train-2023-12-20261208T180024Z.json` | training of version 1 in that rebuild (batch 2023-12, seed 42, MAE 2.668716115371728) |
| `reports/cluster/bootstrap-20261208T182805Z.json`, `smoke-20261208T182805Z.json` | second bootstrap call (`ok: true`) and its smoke test (32 of 32, version 1) |
| `reports/ci/ci-local-20261208T170408Z.json` | local CI stage `secrets` at 17:04:08 on 8 December, commit `6bfe945`: `pass`, 0 findings (before the run, not part of it) |
| `loop/summary.json` | driver summary: options, scenario and files, counts, decisions, trainings, gate results, promotions, serving version per day, warnings, seconds |
| `loop/state.json`, `records.json` | resume state (start, finish, resumes, steps done) and the raw records with task results |
| `loop/days.json`, `days.csv` | one row per replayed day |
| `loop/timeline.json`, `timeline.csv` | every step with start, end, seconds, status |
| `loop/dag_runs.json`, `dag_runs.csv` | the 104 DAG runs the driver recorded |
| `loop/files/green_tripdata_2024-02.parquet` | shifted month file of scenario S1 (1,440,902 bytes, sha256 `de464a58...`) |
| `collected/` | read-only evidence of the cluster up to 06:37 on 9 December: `manifest.json`; `airflow/` (108 runs, task instances); `mlflow/` (runs, versions, model index, `stage_fit.json` of versions 1 and 2); `monitoring/` (decisions, drift and performance reports); `predictions/` (index, counts); `reference/`; `stores/`; `github/pull_requests.json`; `mail/messages.json`; `alerts/`; `cluster/` (Rollout, AnalysisRuns, ReplicaSets, autoscaler, Applications, pods, events) |
| `analysis/` | offline analysis: `analysis.md`, `monthly.csv`, `tests.json`, `requirements.json`, `events.csv`, `slices.csv`, `manifest.json` |
| `reports/replay/m3-promotion-v2-20261209/` | `dag-run.json` (promotion of version 2 by hand), `smoke-after-promotion.json` |
| `reports/replay/m3-rollback-20261209/` | `faults-register.json`, `faults-remove-v3.json`, `dag-run.json` (attempt 1); `faults-register-run2.json`, `dag-run-run2.json`, `faults-remove-v4.json` (run 2); `smoke-after-rollback.json`; `prometheus-requests-10m-to-2216Z.json`, `prometheus-request-rate-2205Z-2218Z.json` |
| `reports/replay/m3-manual-approval-20261209/` | `set-challenger.json`, `pr-before-merge.json`, `smoke-after-promotion.json`, `reset-model-version.json`, `prometheus-request-rate-2218Z-2300Z.json` (the watcher's `dag-run.json` is empty and not committed) |
| `docs/issues/cluster.md`, `robustness.md`, `ci.md` | issue blocks named above |
