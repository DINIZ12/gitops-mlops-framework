# Final replay of 9 and 10 December 2026 and the measurements of 10 December

The final replay sent the trips of the 32 months 2024-01 to 2026-08 day by day to the model API
on the kind cluster, while the pipeline DAGs (`docs/dags.md`) ingested, validated and built
features, monitored, retrained, gated and promoted through pull requests and canary releases. It
ran from 9 December 07:13:43 to 10 December 03:38:43 and ended by itself. On the morning of
10 December followed the final collection, the load test of record, a latency check, the
failed-release drill, the analysis and two reproducibility checks.

Every value below is read from the file named next to it or in section 11. Times are UTC.
Short names: `final/` is `reports/replay/final-20261209/`, `collected/` is
`final/collected-20261210T033927Z/` (the final collection), `snapshot/` is
`final/collected-20261210T042205Z/` (a later partial snapshot), `analysis/` is
`final/analysis-20261210T043754Z/`, `last/` is `final/collected-20261210T083231Z/` (the last
collection, before the cluster was destroyed for the rebuild check; section 5).

## 1. What was run

**Cluster.** The cluster was rebuilt before the run by `scripts/cluster_bootstrap.py`
(`reports/cluster/bootstrap-20261209T065212Z.json`: 06:52:12 to 07:10:23 on 9 December, `ok: true`,
1,091.46 s, commit `ebd0828`, `dirty: true`). It trained and registered version 1
(`reports/cluster/train-2023-12-20261209T065212Z.json`: batch 2023-12, seed 42, MAE
2.668716115371728, gate `pass`, registered version 1); its smoke test
(`reports/cluster/smoke-20261209T065212Z.json`, 07:07:31 to 07:10:23) passed 32 of 32 checks with
version 1. Footprints of the rebuilt cluster: idle, 07:11:31 to 07:13:31
(`footprint-idle-final-20261209.json`), label `training-final`, 07:47:37 to 07:51:37
(`footprint-training-final-20261209.json`; the retraining run of batch 2024-01 has the run-id
time 07:47:10), and label `pipeline-run-final`, 09:27:41 to 09:33:11
(`footprint-pipeline-final-20261209T092741Z.json`), all in `reports/cluster/` and each
with the note "timings taken on a shared machine while other jobs were running".

**Driver run** (`final/`): `python -m harness replay run` (`docs/replay.md`) with these options
(`summary.json`, `options`; `state.json`, `plan`):

| Option | Value |
|---|---|
| Months | 2024-01 to 2026-08 (32), every day |
| Scenario | none (the months as published) |
| Trips per request | 100 |
| Poll, settle time, asset wait | 5 s, 12 s, 180 s |
| Run limit, wait limit | 3,600 s, 10,800 s |
| Background load | month 2023-12, 5 requests per second |
| Strict counts | off |

The result files of the driver record commit `ebd0828`, `git_dirty: false`, framework version
0.2.0 (`summary.json`). The run started at 07:13:43 on 9 December and finished at 03:38:43 on
10 December (`state.json`, `started_utc`, `finished_utc`): `finished: true`, `stopped: null`,
2,012 of 2,012 steps done (`summary.json`). The timeline has 2,013 entries: 974 `send`,
974 `monitor`, 32 `publish` and 33 `ingest`, one of them the stopped step of section 2
(`timeline.csv`). Seconds in steps: 72,827.3 (`summary.json`).

## 2. Time line

| Time (UTC) | Event | Source |
|---|---|---|
| 9 Dec 06:52:12 to 07:10:23 | Cluster rebuild, version 1 trained and registered, smoke test 32 of 32 | `reports/cluster/bootstrap-20261209T065212Z.json`, `smoke-...`, `train-...` |
| 9 Dec 07:13:43 | Start of the driver run | `final/state.json` |
| 9 Dec 10:43:55 | Step `2024-06/ingest` starts | `final/timeline.csv` |
| 9 Dec 10:50:55 to 10:54:51 | Promotion run of version 3 fails in task `not_merged` (`checks_failed`, pull request #48) | `final/records.json` |
| 9 Dec 10:55:01 | Step `2024-06/ingest` ends with status `stopped`: "run manual__2026-12-09T10:50:54.976428+00:00 of promotion failed (failed tasks: not_merged)" | `final/timeline.csv` |
| 9 Dec 10:56:11 | Automatic resume (the only one) | `final/state.json`, `resumed` |
| 9 Dec 10:56:11 to 10:57:28 | Step `2024-06/ingest` repeated | `final/timeline.csv` |
| 9 Dec 11:46:42 | Pull request #48 closed without merge | `collected/github/pull_requests.json` |
| 10 Dec 02:20:02 | Last promotion merged (#57, version 9) | `collected/github/pull_requests.json` |
| 10 Dec 03:38:43 | End of the driver run | `final/state.json`, `finished_utc` |
| 10 Dec 03:39:27 to 03:43:21 | Final collection | `collected/manifest.json` |
| 10 Dec 03:44:04 to 04:10:20 | Load test of record | `reports/load-test-20261210T034404Z/result.json` |
| 10 Dec 04:10:57 to 04:12:45 | Latency check | `reports/cluster/latency-check-20261210T041057Z.json` |
| 10 Dec 04:18:27 to 04:21:45 | Failed-release drill | `reports/cluster/canary-abort-final-20261210T041827Z.json` |
| 10 Dec 04:22:05 to 04:22:07 | Snapshot of mail, alerts and cluster | `snapshot/manifest.json` |
| 10 Dec 04:37:54 | Analysis written | `analysis/manifest.json` |
| 10 Dec 08:32:31 to 08:36:52 | Last collection, after the measurements of 10 December | `last/manifest.json` |
| 10 Dec 09:03:57 | Replay cluster deleted by the rebuild check; new cluster built until 09:22:01 | `reports/cluster/rebuild-check-20261210-log.txt`, `bootstrap-20261210T090357Z.json` |

**The one stop and resume.** The promotion run of version 3 failed because the check `CI result`
of its pull request #48 failed (`records.json`: `wait_merge` with `merged: false`, `reason:
checks_failed`, check `CI result` conclusion `failure`, GitHub Actions run 48285373393). The
failed jobs were the vulnerability scans of the model-api and training images; the cause (a stale
build cache in CI) and its correction are in the block "Promotion pull request blocked by the
image scan: stale build cache in CI" of `docs/issues/ci.md`. The driver stopped on the failed
promotion run and was resumed by its start script 70 s later (`state.json`, `resumed`:
10:56:11). The resume repeated the step `2024-06/ingest`: the second ingestion run
(`replay__ingestion__2024-06-ingest__20261209T105611Z_1646f4`) found the raw file `unchanged`,
and its two training runs decided `skip` with the reason `cooldown` (`records.json`,
`summary.json`, `trainings`). No trips were sent again. Version 3 was never deployed; version 2
went on serving.

## 3. Results of the driver run

| Item (`summary.json`) | Value |
|---|---|
| Days replayed; requests | 974; 31,884 |
| Trips sent; accepted; refused | 1,588,197; 1,516,514; 71,683 |
| DAG runs by DAG and state | `monitoring` success 1,007, `training` success 816, `ingestion` success 33, `promotion` success 7 and failed 1 |
| Monitoring triggers (days) | `none` 219, `training` 755 |
| Retraining decisions | `skip` 784, `retrain` 32 |
| `gate_verdicts` (state of the task `quality_gate`) | `skipped` 784, `success` 32 |
| Gate results of the 32 retrainings | `pass` 8, `reject` 24 |
| Promotions | 8 runs: 7 `promoted`, 1 `failed`; `promotions_done` 7; `rollbacks` 0 |
| Count mismatches; warnings | none; none |

- **Ingestion** (`records.json`, the 33 `ingestion` runs): 32 raw files `new` and 1 `unchanged`
  (the repeat of 2024-06); DVC push from the pipeline pod: `pushed` true in 32 runs, false in 1;
  contract result `pass` 13 and `warn` 20, every batch routed to `validated`; `publish_pointer`
  `unchanged` in all 33. The `quarantine` stage holds 0 objects (`collected/manifest.json`,
  part `stores`).
- **Served versions by month** (`summary.json`, `serving_version_by_day`; `analysis/analysis.md`):

| Version | Days served | Months |
|---|---|---|
| 1 | 60 | 2024-01, 2024-02 |
| 2 | 184 | 2024-03 to 2024-08 |
| 4 | 395 | 2024-09 to 2025-09 |
| 5 | 31 | 2025-10 |
| 6 | 30 | 2025-11 |
| 7 | 31 | 2025-12 |
| 8 | 181 | 2026-01 to 2026-06 |
| 9 | 62 | 2026-07, 2026-08 |

## 4. Retrainings, gate verdicts and promotions

The 32 retrainings (`summary.json`, `trainings` with decision `retrain`; condition (i) as
recorded in `gate_result`; registered versions from `collected/mlflow/versions.json`, tag
`validation_month`). The trigger is `drift` (a monitoring run) or a new validated batch (asset
event of the ingestion); the run-id time is the time in the Airflow run id (December).

| Batch | Trigger | As of | Run-id time | Verdict | Failed conditions | (i) challenger MAE vs limit | Version | Pull request |
|---|---|---|---|---|---|---|---|---|
| 2024-01 | drift | 2024-02-04 | 09 07:47:10 | reject | (i) | 2.4437 vs limit 2.4419 | - | - |
| 2024-02 | new batch | 2024-03-01 | 09 08:16:32 | pass | - | 2.3782 vs limit 2.4073 | 2 | #47 |
| 2024-03 | drift | 2024-04-28 | 09 09:18:20 | reject | (i) | 2.3928 vs limit 2.3748 | - | - |
| 2024-04 | new batch | 2024-05-01 | 09 09:28:08 | reject | (i) | 2.4409 vs limit 2.4405 | - | - |
| 2024-05 | new batch | 2024-06-01 | 09 10:06:39 | reject | (i) | 2.7325 vs limit 2.6878 | - | - |
| 2024-06 | new batch | 2024-07-01 | 09 10:44:20 | pass | - | 2.6145 vs limit 2.6442 | 3 | #48 (closed, not merged) |
| 2024-07 | new batch | 2024-08-01 | 09 11:28:40 | reject | (i) | 2.5431 vs limit 2.5371 | - | - |
| 2024-08 | new batch | 2024-09-01 | 09 12:06:52 | pass | - | 2.5732 vs limit 2.6421 | 4 | #51 |
| 2024-09 | drift | 2024-10-27 | 09 13:11:37 | reject | (i), (iii) | 2.8770 vs limit 2.7798 | - | - |
| 2024-10 | new batch | 2024-11-01 | 09 13:22:15 | reject | (i) | 2.6856 vs limit 2.6318 | - | - |
| 2024-11 | new batch | 2024-12-01 | 09 13:59:32 | reject | (iii) | 2.6238 vs limit 2.6460 | - | - |
| 2024-12 | new batch | 2025-01-01 | 09 14:38:50 | reject | (iii) | 2.6524 vs limit 2.7137 | - | - |
| 2025-01 | new batch | 2025-02-01 | 09 15:16:42 | reject | (i), (iii) | 2.4456 vs limit 2.3867 | - | - |
| 2025-02 | new batch | 2025-03-01 | 09 15:50:56 | reject | (i) | 2.5097 vs limit 2.4762 | - | - |
| 2025-03 | new batch | 2025-04-01 | 09 16:26:00 | reject | (iv) | 2.5778 vs limit 2.6781 | - | - |
| 2025-04 | new batch | 2025-05-01 | 09 17:01:40 | reject | (iv) | 2.5741 vs limit 2.7072 | - | - |
| 2025-05 | new batch | 2025-06-01 | 09 17:38:31 | reject | (iv) | 2.7426 vs limit 2.8435 | - | - |
| 2025-06 | new batch | 2025-07-01 | 09 18:15:40 | reject | (i), (iii), (iv) | 2.9304 vs limit 2.8249 | - | - |
| 2025-07 | new batch | 2025-08-01 | 09 18:54:32 | reject | (i), (iii) | 2.9590 vs limit 2.8436 | - | - |
| 2025-08 | new batch | 2025-09-01 | 09 19:29:00 | reject | (i) | 2.9730 vs limit 2.9174 | - | - |
| 2025-09 | new batch | 2025-10-01 | 09 20:02:39 | pass | - | 3.1099 vs limit 3.1256 | 5 | #53 |
| 2025-10 | new batch | 2025-11-01 | 09 20:54:53 | pass | - | 2.8821 vs limit 2.9163 | 6 | #54 |
| 2025-11 | new batch | 2025-12-01 | 09 21:47:25 | pass | - | 2.8880 vs limit 2.9283 | 7 | #55 |
| 2025-12 | new batch | 2026-01-01 | 09 22:39:32 | pass | - | 2.8932 vs limit 2.9382 | 8 | #56 |
| 2026-01 | new batch | 2026-02-01 | 09 23:27:21 | reject | (i) | 3.1151 vs limit 3.1001 | - | - |
| 2026-02 | new batch | 2026-03-01 | 10 00:01:27 | reject | (i) | 3.2201 vs limit 3.1684 | - | - |
| 2026-03 | drift | 2026-04-10 | 10 00:41:23 | reject | (i) | 2.9096 vs limit 2.8626 | - | - |
| 2026-04 | drift | 2026-05-08 | 10 01:08:39 | reject | (i) | 2.9337 vs limit 2.9018 | - | - |
| 2026-05 | new batch | 2026-06-01 | 10 01:35:47 | reject | (i) | 3.0026 vs limit 2.9769 | - | - |
| 2026-06 | new batch | 2026-07-01 | 10 02:09:44 | pass | - | 3.0178 vs limit 3.0289 | 9 | #57 |
| 2026-07 | new batch | 2026-08-01 | 10 02:59:46 | reject | (i) | 2.9592 vs limit 2.9236 | - | - |
| 2026-08 | new batch | 2026-09-01 | 10 03:35:30 | reject | (i) | 2.9492 vs limit 2.9392 | - | - |

Failed conditions over the 24 rejections: (i) 19 times, (iii) 6, (iv) 4 (counted from the
table; a rejection can fail more than one).

**Promotions** (`records.json`, results of `wait_merge`, `wait_rollout` and `finalize`;
pull-request times from `collected/github/pull_requests.json`; PR5 minutes from
`analysis/requirements.json`):

| Version | Pull request | Opened | Merged | `wait_rollout` result, `rollout_seconds` | PR5 minutes (rounded) | `finalize` | Background load (requests, failed, by version) |
|---|---|---|---|---|---|---|---|
| 2 | #47 | 08:21:54 | 08:25:38 | `healthy`, 451.52 s | 7.56 | `promoted`, previous 1 | 2,235, 0; v1 1,511, v2 724 |
| 3 | #48 | 10:51:08 | closed 11:46:42, not merged | not run | - | not run | - |
| 4 | #51 | 12:11:31 | 12:16:36 | `healthy`, 514.173 s | 8.61 | `promoted`, previous 2 | 2,540, 0; v2 1,818, v4 722 |
| 5 | #53 | 20:07:18 | 20:13:07 | `healthy`, 543.92 s | 9.10 | `promoted`, previous 4 | 2,703, 0; v4 1,959, v5 744 |
| 6 | #54 | 21:01:42 | 21:06:44 | `healthy`, 563.363 s | 9.43 | `promoted`, previous 5 | 2,823, 0; v5 2,095, v6 728 |
| 7 | #55 | 21:54:11 | 21:58:55 | `healthy`, 493.83 s | 8.26 | `promoted`, previous 6 | 2,436, 0; v6 1,717, v7 719 |
| 8 | #56 | 22:45:08 | 22:49:35 | `healthy`, 455.065 s | 7.62 | `promoted`, previous 7 | 2,257, 0; v7 1,514, v8 743 |
| 9 | #57 | 02:15:01 (10 Dec) | 02:20:02 | `healthy`, 489.078 s | 8.19 | `promoted`, previous 8 | 2,433, 0; v8 1,692, v9 741 |

Times are those of 9 December unless marked. Every pull request was opened by the GitHub App
and changes only `deploy/kind/model-api-values.yaml`; the seven merged ones were merged by the
App after `CI result` succeeded (`merged_by` `gitops-mlops-bot[bot]`). `rollout_seconds` runs from the merge to the end of the
rollout watch (`docs/promotion.md`). In every healthy
release the three `setWeight` steps 25 %, 50 % and 100 % were reached with new-pod shares
0.3333, 0.5 and 1.0. `finalize` wrote the reference data (`reference_written: true`) and pushed
to the Pushgateway (`pushed: true`) in all seven. Background-load columns from `summary.json`,
`background_load`. Afterwards the registry holds `champion` = 9 (`collected/mlflow/versions.json`).

## 5. Alerts and e-mails

**Final collection** (`collected/mail/messages.json`, `collected/alerts/alerts.csv`): 135
e-mails (68 firing, 67 resolved): `ModelApiHighLatency` 40 firing and 40 resolved,
`ModelInputDriftSignificant` 27 and 26, `AirflowDagRunFailed` 1 and 1. Firing alert series:
`ModelApiHighLatency` (07:14:13 on 9 December to 03:38:13 on 10 December, 431 samples),
`ModelInputDriftSignificant` (07:18:13 to 03:42:43, 2,106 samples), `AirflowDagRunFailed` with
`dag_id` `promotion` (10:55:43 to 11:10:13 on 9 December, 30 samples). The e-mail
`[FIRING:1] AirflowDagRunFailed` of the failed promotion was sent at 10:56:10 and its
`[RESOLVED]` at 11:11:09 on 9 December.

**Snapshot after the drill** (`snapshot/`, parts `mail`, `alerts`, `cluster` only, all `ok`):
149 e-mails (76 firing, 73 resolved). By alert: `ModelApiHighLatency` 42 firing and 42 resolved,
`ModelInputDriftSignificant` 27 and 26, `ModelApiDown` 2 and 2, `ModelApiReplicasAtMaximum` 1
and 1, `AirflowDagRunFailed` 1 and 1, `MonitoringTargetDown` 1 and 1, `ModelApiHighErrorRate` 1
firing, `ModelReleaseAborted` 1 firing. The e-mails of `ModelApiDown`, `MonitoringTargetDown`
and `ModelApiReplicasAtMaximum` were sent between 03:59:20 and 04:09:56 on 10 December, during
the load test (which ended at 04:10:20); `ModelApiHighErrorRate` at 04:19:50 and `ModelReleaseAborted` at
04:21:26, during the drill (section 9). This snapshot is newer than the final collection; the
analysis uses the final collection.

**Last collection** (`last/`, 08:32:31 to 08:36:52 on 10 December at commit `697e5a9`,
`read_only: true`, no failed part; parts `monitoring`, `mlflow`, `models` (`stage_fit.json` of
versions 1 to 9 only, `kept: false`), `airflow`, `mail`, `alerts`, `github`, `cluster`;
`reference`, `predictions` and `stores` `skipped`). It is the last collection from the replay
cluster: that cluster no longer exists since 09:03:57 on 10 December, when the rebuild check
deleted it and then built a new cluster from nothing (`reports/cluster/rebuild-check-20261210-log.txt`;
docs/cluster.md). The last collection also holds what came after the final collection: 158 e-mails
(80 firing, 78 resolved), 22 alert series (8 alert names), 1,865 DAG runs (one more promotion,
`success`: the manual-approval test, docs/promotion.md), 1,934 MLflow runs in 3 experiments
(alias `champion` on version 1), 19 pull requests of kinds `deploy` and `promote` (#60 of the
timed deployment and #61 of the manual-approval test are new), and the events of namespace
`serving` with last times from 07:55:35 to 08:21:40 (105) and of `mlops-core` from 07:49:24 to
08:19:19 (139).
The nine e-mails after the snapshot were sent from 04:22:26 to 08:02:50: two `[RESOLVED]` of the
drill (`ModelReleaseAborted` 04:22:26, `ModelApiHighErrorRate` 04:25:50),
`[FIRING:1] ModelInputDriftSignificant` at 07:17:53, during the supplementary load test
(docs/load-test.md) `[FIRING:1] ModelApiHighLatency` at 07:21:20 and
`[FIRING:1] ModelApiReplicasAtMaximum` at 07:36:25, both `[RESOLVED]` at 08:01:20 and 08:01:25,
and during the manual-approval test, before its merge, `ModelApiHighLatency` firing at 08:01:50
and resolved at 08:02:50. No e-mail in this collection was sent during the timed deployment
(05:12 to 05:30, docs/cluster.md). The counts of the replay itself stay those of the final collection and the
snapshot above.

No e-mail of a quarantined batch exists: no batch failed the contract (section 3), and no
message in either collection mentions a quarantine.

## 6. Analysis

`python -m harness replay analyse` wrote `analysis/` at 04:37:54 on 10 December, at commit
`ee59c3e`, `git_dirty: false`, on the final collection (`analysis/manifest.json`; `errors`
empty). All 32 months were analysed, none cut off. The monthly values (`E`, `E_B`, `E_b`, `E_0`,
evaluation rows and serving versions per month) are in the table "Monthly values" of
`analysis/analysis.md` and in full precision in `analysis/monthly.csv`; the difference between
`E` and the report value is 0 in every month. Serving fits: 8 versions (1, 2, 4, 5, 6, 7, 8, 9)
reproduced exactly (`analysis/manifest.json`, `serving_fit_reproduction`). In 2024-01 and
2024-02 version 1 served every evaluation row, so `E` equals `E_0` there.

| Item | Target | Value in the files | Verdict in the files |
|---|---|---|---|
| `rho_B` | >= 0.15 (PR9, H2a) | 0.348622 | met |
| `rho_L` | > 0 (H3) | 0.00624132 | met |
| `E_b < E_B` (H2b) | one-sided Wilcoxon, Holm, level 0.05 | 32 pairs, 0 zeros, statistic 0, p 2.32831e-10 (exact), Holm 6.98492e-10 | significant |
| `E < E_b` (H2b) | same | 32 pairs, 0 zeros, statistic 0, p 2.32831e-10 (exact), Holm 6.98492e-10 | significant |
| `E < E_0` (H3) | same | 32 pairs, 2 zeros, statistic 163, p 0.0764303 (asymptotic), Holm 0.0764303 | not significant |
| PR4 | <= 30 min from the start of ingestion to the registered challenger or gate verdict | 27 batches measured, at most 7.54016 min; paths: direct 27, deferred 5, skipped 1 | met |
| PR5 | <= 30 min from the merge to the end of `wait_rollout` | 7 promotions, 7.56 to 9.43 min (rounded; section 4) | met |
| PR6 | <= 300 s from the abort to only stable pods | 0 rollbacks in the replay | not assessed (`met_all: null`) |
| PR11 | >= 95 % of final runs without manual help | 1,863 of 1,864 (0.999464); the failed run is the promotion run of version 3 (`not_merged: checks_failed`); manual interventions: the stopped step and the resume of section 2 | met |
| PR12 | 100 % of training and monitoring runs with CPU time, peak memory and energy | 1,079 of 1,079 (1,007 drift, 40 performance, 32 training); CPU 28,777.51 s, energy 0.0557513 kWh; 1 run outside the replay | met |

Sources: `analysis/analysis.md` and `analysis/tests.json` for the effect sizes and tests,
`analysis/requirements.json` for PR4 to PR12. PR6 was measured outside the replay by the drill
of section 9.

## 7. Load test of record (experiment E9)

`scripts/load_test.py` (`docs/load-test.md`), folder `reports/load-test-20261210T034404Z/`
(`result.json`): `status: completed`, `trial: false`, 03:44:04 to 04:10:20 on 10 December, commit
`ee59c3e`, `dirty: false`, model version 9, preconditions `ok` (Rollout `Healthy`, 1 ready
replica, autoscaler 1 to 4 replicas at 70 % CPU, no promotion pod). Levels of 180 s each, one
trip per request, time-out 10 s:

| Level (req/s) | Requests | 2xx | Error share | p95 whole level (s) | p95 last 60 s (s) | Ready replicas start -> end (max) | Pod restarts start -> end | Status codes |
|---|---|---|---|---|---|---|---|---|
| 10 | 1,800 | 1,800 | 0.0 | 0.031219894 | 0.030844544 | 1 -> 2 (2) | 0 -> 0 | 200: 1,800 |
| 25 | 4,500 | 4,500 | 0.0 | 0.032308453 | 0.032861753 | 2 -> 4 (4) | 0 -> 0 | 200: 4,500 |
| 50 | 9,000 | 9,000 | 0.0 | 0.03463813 | 0.03602371 | 4 -> 4 (4) | 0 -> 0 | 200: 9,000 |
| 100 | 18,000 | 162 | 0.991 | 10.001074318 | 10.001111508 | 4 -> 4 (4) | 0 -> 0 | 0: 17,838; 200: 162 |
| 200 | 36,000 | 3 | 0.999916667 | 10.001095372 | 10.001098295 | 4 -> 3 (4) | 0 -> 8 | 0: 35,995; 200: 3; 503: 2 |
| 300 | 54,000 | 111 | 0.997944444 | 10.001077348 | 10.00109148 | 3 -> 0 (3) | 8 -> 18 | 0: 42,607; 200: 111; 503: 11,282 |

No level was `client_limited` (offered rates 10.005541 to 300.005036 per second). Status 0 means
no HTTP answer; the first error texts of the levels from 100 req/s on are client time-outs
("context deadline exceeded (Client.Timeout exceeded while awaiting headers)").

- **PR1 met** (`pr1_met: true`): p95 over the whole 50 req/s level 0.03463813 s, limit 0.1 s
  (last 60 s: 0.03602371 s).
- **PR2 NOT met** (`pr2_met: false`): at 200 req/s the error share is 0.999916667 (limit below
  0.01); the offered rate 200.005972 per second and at most 4 ready replicas meet the other two
  conditions. The service answered every request up to 50 req/s and failed from 100 req/s; no
  rate between 50 and 100 req/s was measured in this run. A supplementary run at 60 to 90 req/s
  started from one pod, failed at every level and gives no verdict (`docs/load-test.md`,
  "Supplementary run of 2026-12-10").
- **Autoscaler** (`levels[].scale_up`): 1 -> 2 replicas in the 10 req/s level (34.8 s to the
  higher desired count, 39.796 s until ready), 2 -> 4 in the 25 req/s level (34.52 s, 44.524 s).
  Back at 1 replica 462.366 s after the last level (`return_to_minimum`, limit 900 s not reached).
- **Kubernetes events** of namespace `serving`, saved right after the run
  (`reports/cluster/load-test-events-20261210T041056Z.json`, 53 event objects): from 03:56:35,
  in the 200 req/s level (started 03:56:19), liveness and readiness probes of the four model-API pods failed
  with time-outs ("context deadline exceeded"), later also with "connection refused";
  22 events "Container model-api failed liveness probe, will be restarted" on the four pods
  between 03:56:55 and 04:02:46 (6, 5, 6 and 5 per pod, from the event counts). The saved events
  hold no probe failure during the 100 req/s level. Why the API stopped answering from
  100 req/s was not examined beyond these files.

Issue block: "The model API failed from 100 requests per second in the load test of record" in
`docs/issues/cluster.md`.

## 8. Latency check of the alert `ModelApiHighLatency`

`reports/cluster/latency-check-20261210T041057Z.json` (04:10:57 to 04:12:45, 107.9 s, completed,
model version 9; the script is kept outside the repository): eight blocks of sequential requests
with keep-alive, request sizes 1, 10, 50, 100, 100, 50, 10, 1 trips, 30 warm-up and
200 measured requests per block, no error in any block. Preconditions: Rollout `Healthy` with
1 ready replica, autoscaler 1 to 4.

- **Outcome by the stored rule:** `size_explains_alert` (`explained: true`, "p95(1) < 0.100 s and
  p95(100) > 0.100 s"). Pooled client p95 by size (rounded to 0.1 ms): 1 trip 38.2 ms, 10 trips
  43.9 ms, 50 trips 101.6 ms, 100 trips 148.6 ms. `drift_flags`: size 1 (p95 of the two blocks
  47.2 ms and 35.1 ms).
- **Replicas changed during the check.** The file records 1 ready replica at the start and
  `ready_replicas_at_end` 4. The events of `snapshot/cluster/events-serving.json` show the
  autoscaler's rescales to 3 replicas (first at 04:11:28) and to 4 (last at 04:11:43), both with
  "cpu resource utilization (percentage of request) above target". The server-side values
  therefore exist only for the first two blocks (`up-1`: p95 48.5 ms; `up-10`: 49.8 ms); the six later blocks have `server_side.available: false`, "not exactly one
  ready pod before and after the block". The rule uses the client values only.

Issue block: "The autoscaler added replicas during the latency check" in
`docs/issues/cluster.md`.

## 9. Failed-release drill (PR6)

`scripts/cluster_smoke.py canary-abort --kind failing`
(`reports/cluster/canary-abort-final-20261210T041827Z.json`, 04:18:27 to 04:21:45, `ok: true`;
note "timings taken on a shared machine while other jobs were running"). A faulty copy of
version 9 was registered as version 10 (`kind: failing`) and deployed through a temporary Helm
parameter on the Argo CD Application (`model.version=10`), which was removed at the end.

- First failed reading: AnalysisRun `model-api-6b695bd97-9-2` (step index 2), metric
  `error-rate` `[1]`, `Failed`, at 04:20:25; the warm-up run of step index 1 was `Successful`,
  its 200 warm-up requests all answered with status 500.
- 93.11 s from the start of the change to the abort; 6.52 s from the abort until only stable
  pods were left: **PR6 met** (`pr6_met: true`, limit 300 s). Stable pod-template hash
  unchanged (`hash_unchanged: true`); `min_ready_during_drill` 1.
- Alert `ModelReleaseAborted`: `alert.seconds` 55.09. This is not counted from the abort.
  `scripts/cluster_smoke.py` calls `wait_alert` only after only stable pods were left
  (`seconds_abort_to_only_stable` 6.52) and the Argo CD Application was read
  (`application_at_abort`); `wait_alert` then queries Prometheus every 5 s, and 55.09 s is the
  time from its start to the query that found the alert firing. Measured from the abort the
  alert was found 61.61 s later (6.52 s + 55.09 s) plus the time of the Application read, which
  the file does not record. Its e-mail is in `snapshot/` (section 5).
- Client during the canary phase: 997 requests, 657 answered, 340 with status 500, all answers
  from version 9 (`served_by_faulty_version` 0).
- Afterwards: version 10 removed (`faulty_version_removed.removed: true`), the override removed,
  Application back to healthy after 4.13 s (`seconds_restore_to_healthy`).

## 10. Reproducibility checks against the cluster's registry (PR10)

`scripts/check_reproducibility.py` against the cluster's MLflow, at checkout `ee59c3e`:

| File (`reports/cluster/`) | Version | Batch, seed | Result |
|---|---|---|---|
| `repro-v1-cluster-20261210T042556Z.json` | 1 | 2023-12, 42 | "not retrained: lineage mismatch" (`git_commit`) |
| `repro-v9-cluster-refused-20261210T042616Z.json` | 9 | 2026-06, 42 | "not retrained: lineage mismatch" (`git_commit`) |
| `repro-v1-cluster-20261210T042627Z.json` | 1 | 2023-12, 42 | 40 of 40 metrics identical, largest relative difference 0.0, booster hash identical, `val_mae` 2.668716115371728; `pr10_met: true` |
| `repro-v9-cluster-20261210T043331Z.json` | 9 | 2026-06, 42 | 40 of 40 metrics identical, largest relative difference 0.0, booster hash identical, `val_mae` 3.017834373812669; `pr10_met: true` |

- In all four files the only lineage field that differs is `git_commit`: recorded `ebd0828` for
  version 1 and `f6e69aa` for version 9, current `ee59c3e`. `lock_hash`,
  `training_config_sha256`, `source_sha256` and the data hashes match. The script refuses to
  retrain on a mismatch unless `--allow-mismatch` is given (`scripts/check_reproducibility.py`);
  the two refusals are kept, and the two later files are the runs with that option.
- The retraining of version 9 has the gate verdict `reject` and that of version 1 `pass`, with
  version 9 as champion in both (`retrained_gate_verdict`, `retrained_champion_version`).
- Each retraining added one MLflow run tagged `purpose=reproducibility-check` to the cluster's
  MLflow (`d856e15fb687499b9db46b2e29ff991a`, `87137f39add6472789c77d63067afce0`), after the
  final collection: neither run id is in `collected/mlflow/runs.json`. Both are in
  `last/mlflow/runs.json` (tag `purpose` `reproducibility-check`), with the runs
  `batch-2023-12-seed42-variant-b` and `batch-2026-06-seed42-variant-b` and the drill's run
  `faulty-failing-from-v9` (experiment `nyc-green-duration-harness-faults`): five runs more than
  the final collection.

## 11. Evidence

| Folder or file | Content |
|---|---|
| `reports/cluster/bootstrap-20261209T065212Z.json`, `smoke-20261209T065212Z.json`, `train-2023-12-20261209T065212Z.json` | rebuild of 9 December before the run (`ok: true`), its smoke test (32 of 32) and the training of version 1 |
| `reports/cluster/footprint-idle-final-20261209.json`, `footprint-training-final-20261209.json`, `footprint-pipeline-final-20261209T092741Z.json` | footprints of the rebuilt cluster: idle, during a training, during a pipeline run |
| `final/summary.json`, `state.json`, `records.json` | driver summary, resume state, raw records with the task results |
| `final/days.json`, `days.csv`; `timeline.json`, `timeline.csv`; `dag_runs.json`, `dag_runs.csv` | one row per replayed day; every step; the 1,864 DAG runs the driver recorded |
| `final/collected-20261209T080357Z/` to `final/collected-20261210T032351Z/` | 24 snapshots taken during the run |
| `collected/` | final collection (all eleven parts `ok`): `manifest.json`, `airflow/`, `mlflow/` (runs, versions, model index, `stage_fit.json` of versions 1 to 9), `monitoring/`, `predictions/` (index, counts), `reference/`, `stores/`, `github/pull_requests.json`, `mail/messages.json`, `alerts/`, `cluster/` |
| `snapshot/` | parts `mail`, `alerts`, `cluster` after the drill (the other parts `skipped`) |
| `last/` | last collection before the rebuild check (section 5): parts `monitoring`, `mlflow`, `models` (metadata only), `airflow`, `mail`, `alerts`, `github`, `cluster`; `reference`, `predictions`, `stores` `skipped` |
| `analysis/` | `analysis.md`, `monthly.csv`, `tests.json`, `requirements.json`, `events.csv`, `slices.csv`, `manifest.json` |
| `reports/load-test-20261210T034404Z/` | load test of record: `result.json`, `samples.csv`, `level-*-report.json`, `level-*-hist.txt`, `console.txt` (`raw/` is ignored by Git and kept locally) |
| `reports/cluster/load-test-events-20261210T041056Z.json` | events of namespace `serving` saved after the load test |
| `reports/cluster/latency-check-20261210T041057Z.json` | latency check |
| `reports/cluster/canary-abort-final-20261210T041827Z.json` | failed-release drill |
| `reports/cluster/repro-v1-cluster-*.json`, `repro-v9-cluster-*.json` | reproducibility checks (two refusals, two retrainings) |

The model files and prediction objects kept by the final collection stay in the local run folder
and are not committed (`docs/replay.md`, "Local-only files"); their indexes are.

## 12. Deviations and limits

- One stop and one automatic resume, caused by the failed promotion of version 3 (section 2;
  `docs/issues/ci.md`). Version 3 was not deployed.
- The cluster rebuild ran from a checkout with uncommitted changes (`dirty: true` in
  `bootstrap-20261209T065212Z.json`).
- PR2 is not met; the API failed from 100 req/s (section 7).
- The latency check could not keep one replica; server-side values exist for two blocks only
  (section 8).
- PR6 rests on the drill; the replay had no rollback.
- `E < E_0` (H3) is not significant at the level 0.05 (section 6).
- The final collection holds no events of namespace `serving` (`collected/manifest.json`, part
  `cluster`, `events-serving` 0); the snapshot holds 123.
- Two MLflow runs of the reproducibility checks are not in the final collection; they are in the
  last collection (section 10).

## On other pages, and not done

- Manual-approval test of 10 December on the final system (FR15): promotion run
  `replay__promotion__20261210T075811Z_8c454b`, pull request #61 merged by the repository owner
  at 08:08:26, version 1 released through the canary steps (2,570 background requests, 0 failed)
  and promoted, smoke test 32 of 32 (`reports/replay/final-manual-approval-20261210/`;
  docs/promotion.md).
- Timed deployment through CI/CD and Argo CD: docs/cluster.md. Local CI runs and faulty-change
  self-test of 10 December: docs/ci.md. Supplementary load test at 60 to 90 requests/s:
  docs/load-test.md.
- Harness re-run of 10 December (M0, V1, V2, R1 to R7, `reports/robustness-20261210/`):
  docs/robustness.md, "Re-run of 2026-12-10".
- Rebuild check of 10 December (`reports/cluster/bootstrap-20261210T090357Z.json`,
  `smoke-20261210T090357Z.json`, `train-2023-12-20261210T090357Z.json`,
  `rebuild-check-20261210-log.txt`): the replay cluster deleted at 09:03:57, the whole system
  built again from nothing at `697e5a9` in 1,082.66 s without a manual step, version 1 trained
  with MAE 2.668716115371728, smoke test 32 of 32 with version 1: docs/cluster.md, "Rebuild check
  from nothing on `main` (2026-12-10)".
