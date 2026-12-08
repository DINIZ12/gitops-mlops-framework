# Offline detection tests: PR7A (input drift) and PR7B (concept shift)

Status: milestone M4. Two harness checks test whether the monitoring of Sub-system 2 detects
shifted data: PR7A the daily input-drift check, PR7B the monthly performance check. They
implement section 5 of `report_build/M4_BRIEF.md` (decisions D37 and D40) and give the
evidence for the report's performance requirements PR7a and PR7b. The tests are offline: they
run on the host from the stored data and do not use the model API, the object store or the
Airflow DAGs (see "Limits of the offline method").

## What is computed by whom

The harness only prepares the inputs. Everything that decides about drift or performance is
the framework's own code in `mlops_framework.monitoring`, the code the DAG tasks call:

| Step | Function |
|---|---|
| reference data of a champion | `monitoring.reference.publish_reference` (into a temporary store) |
| request model of the service | `model_api.schemas.build_request_models` with `configs/serving.yaml`, `trip_record` |
| model-input representation of the logged requests | `monitoring.predictions.read_prediction_log`, `log_model_inputs` (inside `compute_drift`) |
| drift scores, drifted flags, persistence rule, status | `monitoring.drift.compute_drift`, reports stored with `store_drift_report` |
| join of predictions and labels, performance condition | `monitoring.performance.compute_performance` |
| offline MAE of the champion | `training.pipeline.evaluate_predictions` (in the evaluator given to `compute_performance`) |

All limits and window sizes are read from `configs/monitoring.yaml` (`drift.window_days`,
`threshold`, `persistence_days`, `min_window_rows`, the monitored features, and
`performance.margin`); none is copied into the harness. Each result file records the whole
monitoring configuration and its hash, and the hash is part of the result's fingerprint.

The framework functions read a `DataStore`. The harness gives them an in-memory store
(`DataStore.memory`, removed after each run) that holds the feature tables of the
champion's training window, the published reference data, the prediction log (one
`jsonl.gz` object per pick-up date, in the layout the API writes, M3 brief 3.2) and the
drift reports of the earlier days.

## Definitions

- **Test months**: 2024-01, 2024-07, 2025-01, 2025-07, 2026-01.
- **Champion of test month m**: variant (a) of batch m-1 (training window m-4..m-2,
  validation month m-1), fitted by `fit_and_evaluate` with seed 42 and the repository's
  `configs/training.yaml` (4 threads), through the harness fit cache. For 2024-01 this is M0
  (batch 2023-12), whose MAE is asserted to be 2.668716115371728. The **reference MAE** is
  the champion's MAE on its validation month (the value the version tag `reference_mae`
  would hold). Its version label in the temporary store is `harness-<batch>`.
- **Requests of a month**: the rows of the month's validated batch (stage `validated`, in the
  canonical schema) whose pick-up time lies in the month. Rows with a pick-up time outside
  the month are not sent. Each row becomes the JSON body of one trip (the eight request
  fields; pick-up time as naive ISO 8601, New York local time as stored; integers as JSON
  integers; missing values as `null`) and is checked with the service's `Trip` model. A
  refused trip is counted by reason (`field:error type`) and not logged. An accepted trip is
  logged as the API logs it (`trip_record`), with the champion's raw and clipped prediction
  (clip range of `configs/serving.yaml`), traffic class `live`.
- **Day of a request**: the date part of `pickup_datetime` as sent. It is the partition the
  API writes and the one the drift window reads.
- **Daily runs of month m**: run k = 0 has run date = day 1 of m, its window is the last 7
  days of m-1; run k = 1..K (K = days of the month) has run date = the day after day k. The
  window is the 7 days before the run date. For k < 7 the window reaches into m-1, which
  carries the real, unshifted requests of m-1's validated batch. Each report is stored before
  the next run, so the persistence rule reads the report of the day before.
- **Input scenarios** (constants of `harness/checks/shift.py`, functions of
  `harness/scenarios.py`, applied to every request of month m from day 1; m-1 is unchanged):
  - **S1**: `trip_distance` x 1.2 in every request (`scale_distance`). No other field
    changes. A scaled distance above the service limit (100 miles) is refused and counted.
  - **S2**: the in-month requests are resampled with replacement to the same count
    (`resample_rows`, seed 42); a request whose `PULocationID` lies in borough Queens
    (`features.borough_of`) has weight 3, every other request weight 1. No request field
    changes. A drawn request keeps its own pick-up time, so its day is its original pick-up
    date (day volumes therefore change a little).
  - **S3**: as S2, weight 3 for requests whose pick-up hour (hour of the naive pick-up time,
    the feature `pickup_hour`) is 0 to 5.
  - **control**: month m unchanged (the paired control).
  The scenario is applied to the request rows before the request model checks them; refused
  counts are recorded per scenario.
- **Detection delay k\***: the smallest k >= 1 whose daily run reports significant drift
  (run k = 0 never counts). Detected within 7 days: k\* <= 7. **Attributable**: the paired
  control has no significant drift at any 1 <= k <= k\*. The feature(s) that caused the
  detection are the persistent features of the run at k\*.
- **False alarms**: for each champion, each of its three training months is split at trip
  level. A permutation from `numpy.random.default_rng([42, month index])` puts the first
  floor(n/2) rows of the validated batch into the first half, the rest into the second; no
  row is in both. The reference is published from feature tables that hold the rows of the
  stored feature table whose source row is in the first half (the harness rebuilds the table
  from the validated batch with the framework's schema, record rules and feature library and
  checks that it equals the stored table, which gives every feature row its source row). The
  requests are the second-half rows with a pick-up time in their month. Run dates: every date
  whose 7-day window lies inside the three months. False-alarm share = runs with significant
  drift / runs with status `ok`, per champion and over all five.
- **Concept shift S4 (PR7B)**: the durations of the trips of month m's feature table that
  start in the busiest pick-up zones (smallest set covering >= 50 % of the trips of that
  table, `busiest_zones`) are multiplied by 1.25 (`concept_shift`); inputs are unchanged.
  Primary variant `S4`: trips whose shifted duration exceeds `max_duration_min` of the data
  contract (60 min) are dropped, as the feature stage would drop them in a real ingestion;
  variant `S4_with_over_60` keeps them (both are reported, as in R5). The prediction log holds
  the champion's own predictions for the requests of month m (the same requests as the PR7A
  control). The monthly check is `compute_performance` with an evaluator that scores the
  champion on the label table of the temporary store. Detected = `performance_condition`
  (champion MAE > (1 + margin) x reference MAE). Paired control: the same check with the
  unchanged labels.
- **Targets**: PR7a: at least 14 of the 15 shifted runs detected within 7 days, and a
  false-alarm share of at most 5 %. PR7b: at least 4 of 5 months detected. Nothing was tuned
  after a result was seen.

## How to run

From the repository root. In a git worktree, point `--data-dir` at the `data/` folder of the
main checkout (stored stages, fit cache, scenario store):

```sh
uv run python -m harness --reports-dir reports/detection-20261208 --data-dir <main checkout>/data run --only PR7A PR7B
uv run python -m harness --reports-dir reports/detection-20261208 list
uv run python -m harness --reports-dir reports/detection-20261208/repeat-pr7b --data-dir <main checkout>/data run --only PR7B
```

The champion fits come from the harness fit cache (`data/harness_cache/fits/`); a missing fit
is trained there first (about 5 minutes each). The unit tests are in
`tests/harness/test_detection.py` (synthetic months from `tests/synth.py`, a tiny model).

## Result files (`reports/detection-20261208/`)

| File | Content |
|---|---|
| `PR7A.json` | method, monitoring configuration and hash, champions with fit lineage, request counts per month and scenario (sent, accepted, refused with reasons), one entry per (month, scenario), false-alarm summary per champion, summary rows, targets, versions and git commit |
| `PR7A.csv` | one row per (month, scenario): k\*, run date and features at k\*, detected within 7, attributable, significant runs |
| `PR7A_days.csv` | one row per (month, scenario, k): run date, window, window rows, status, score per monitored feature, drifted and persistent features, significant flag, requests of day k |
| `PR7A_false_alarms.csv` | one row per (champion, run date) of the false-alarm series |
| `PR7A_summary.csv` | one row per champion and one overall row |
| `PR7B.json`, `PR7B.csv` | one row per (month, label variant): champion MAE, reference MAE, ratio, margin, limit, condition, label rows, log records, rows joined, unmatched log records and labels; plus the full performance reports and the S4 zones |
| `PR7A_sensitivity_after_the_fact_*.csv` | analysis after the fact, not the test of record (D43): one summary row per variant, the 15 runs and the false-alarm counts per variant, and the median and maximum held-out score per feature and champion; the same content is in `PR7A.json` under `sensitivity_after_the_fact` |
| `console.txt` | complete console output of the run of record |
| `console-stopped-run1.txt` | console of a first run that was stopped by hand after 5 minutes, before any result file existed, to add the D43 analysis; it has no results |
| `repeat-pr7b/` | a second run of PR7B into a separate folder, to show that the result is identical |
| `summary.json`, `summary.md` | the harness summary of this folder |

## Measured values (run of 2026-12-08, commit `4d3b287`, `git_dirty` false)

Configuration of the run: the run of record was made at commit `4d3b287` with the `configs/monitoring.yaml` of that commit (`monitoring_config_sha256` `8931a399d51ed5e621fa5c613d6f31d24d0ace8a985200d9f204831e9af1f56f`); the block `health` added later on `main` (pull request #31) changes the hash to `cdb181f8456833afb444bc79da21589a4f2453e79b9413b65e7f8025b5e601cb` but does not enter the drift or performance computation (it is read only by `mlops monitoring health`; `monitoring/drift.py`, `performance.py`, `reference.py`, `predictions.py` and `stats.py` are unchanged between the two commits). The same merge changes `common/config.py`, so the fit-cache key of the five champions changes too (recorded `fit_code_sha256` `54be5042...`, after the merge `4e828913...`); a new run would fit the champions again. No result file was rewritten.

The result files of record name the fit-cache key of each champion `fit_key`; later runs name
the same value `fit_cache_entry` (the secret scan read `fit_key` as an API key; the three files
have an allowlist entry in `.gitleaks.toml`).

Wall time on the shared laptop: PR7A 1,990.9 s, PR7B 308.3 s (38 min 24 s for both; the five
champion fits had been added to the fit cache before, 153 to 552 s each, recorded in their
`fit.json`). The champions: 2024-01 = batch 2023-12 (reference MAE 2.668716115371728, the
asserted value), 2024-07 = 2024-06 (2.6144885415924546), 2025-01 = 2024-12
(2.652356023224381), 2025-07 = 2025-06 (2.930435475171612), 2026-01 = 2025-12
(2.8931648210052803).

Requests: 40,250 to 56,549 in-month requests per test month; the request model refused 1,295
to 2,998 of them in the control, all for `trip_distance` (1,288 to 2,986 at or below 0, 7 to 46
above 100 miles), and
somewhat more under S2 and S3 (resampling draws more of the refused rows). S1 refused one
more request than the control in 2025-01 (a distance above 100 miles after x 1.2).

### PR7A (test of record, `configs/monitoring.yaml`: limit 0.1, 2 runs in a row, 7 days)

| Month | Scenario | k\* | Feature(s) at k\* | Within 7 | Attributable | Control k\* |
|---|---|---|---|---|---|---|
| 2024-01 | S1, S2, S3 | 1, 1, 1 | PULocationID | yes, yes, yes | no, no, no | 1 (PULocationID) |
| 2024-07 | S1, S2, S3 | 1, 1, 1 | trip_distance | yes, yes, yes | no, no, no | 1 (trip_distance) |
| 2025-01 | S1, S2, S3 | 1, 1, 1 | PULocationID | yes, yes, yes | no, no, no | 1 (PULocationID) |
| 2025-07 | S1, S2, S3 | 1, 1, 1 | PULocationID, VendorID, trip_distance | yes, yes, yes | no, no, no | 1 (same three) |
| 2026-01 | S1, S2, S3 | 1, 1, 1 | PULocationID | yes, yes, yes | no, no, no | 1 (PULocationID) |

| Champion | Detected within 7 (of 3) | Attributable (of 3) | False-alarm runs ok | Significant | False-alarm share |
|---|---|---|---|---|---|
| 2024-01 | 3 | 0 | 85 | 21 | 0.2471 |
| 2024-07 | 3 | 0 | 86 | 7 | 0.0814 |
| 2025-01 | 3 | 0 | 85 | 48 | 0.5647 |
| 2025-07 | 3 | 0 | 86 | 12 | 0.1395 |
| 2026-01 | 3 | 0 | 85 | 42 | 0.4941 |
| overall | **15 of 15** | **0 of 15** | 427 | 130 | **0.3044** |

- Target "at least 14 of 15 detected within 7 days": **met** (15 of 15).
- Target "false-alarm share at most 5 %": **not met** (30.4 %, 130 of 427 runs).
- No detection is attributable: in every test month the unchanged control is already
  significantly drifted at k = 1 (the window of k = 1 holds six days of the unchanged month
  m-1 and one day of m), with the same feature as the shifted runs. The controls are
  significant on 23 to 31 of the 31 daily runs. The detections at k = 1 therefore show the
  drift between the champion's reference and later unchanged traffic, not the scenarios.
- The false alarms on the held-out halves come mostly from `PULocationID` (alone in 97 of the
  130 significant runs) and from `trip_distance`. Median / maximum daily score on the
  held-out series (the limit is 0.1):

| Champion | PULocationID | DOLocationID | RatecodeID | trip_type | VendorID | trip_distance | pickup_hour | passenger_count |
|---|---|---|---|---|---|---|---|---|
| 2024-01 | 0.097 / 0.190 | 0.077 / 0.105 | 0.016 / 0.074 | 0.013 / 0.067 | 0.004 / 0.016 | 0.042 / 0.331 | 0.023 / 0.094 | 0.016 / 0.045 |
| 2024-07 | 0.088 / 0.110 | 0.082 / 0.092 | 0.017 / 0.049 | 0.013 / 0.046 | 0.005 / 0.014 | 0.049 / 0.130 | 0.034 / 0.071 | 0.014 / 0.041 |
| 2025-01 | 0.104 / 0.194 | 0.083 / 0.117 | 0.018 / 0.083 | 0.011 / 0.078 | 0.008 / 0.021 | 0.042 / 0.302 | 0.025 / 0.082 | 0.016 / 0.042 |
| 2025-07 | 0.089 / 0.106 | 0.083 / 0.095 | 0.032 / 0.043 | 0.030 / 0.043 | 0.053 / 0.065 | 0.052 / 0.129 | 0.036 / 0.064 | 0.014 / 0.042 |
| 2026-01 | 0.101 / 0.168 | 0.085 / 0.103 | 0.029 / 0.075 | 0.024 / 0.068 | 0.024 / 0.050 | 0.059 / 0.203 | 0.026 / 0.094 | 0.013 / 0.032 |

  The median score of `PULocationID` on held-out data of the reference months themselves is
  0.088 to 0.104, at the limit; `DOLocationID` is at 0.077 to 0.085. The highest
  `trip_distance` scores (0.20 to 0.33) fall on the first three run dates of the three series
  that start in September (2023-09-08, 2024-09-08, 2025-09-08: windows of the first week of
  September); in the other two series the maximum is 0.13.

### PR7A sensitivity (analysis after the fact, not the test of record; D43)

The ten variants were fixed by the owner before any result was known. They are evaluated on
the daily scores of the same runs. The post-processing was checked against the framework's
verdicts for the configured variant (limit 0.10, all eight features) on all 1,067 daily runs
of the test of record (640 month runs, 427 held-out runs): 0 mismatches.

| Variant | Detected within 7 (of 15) | Attributable (of 15) | False-alarm share | Both PR7a targets met |
|---|---|---|---|---|
| limit 0.10, all eight | 15 | 0 | 0.3044 (130/427) | no |
| limit 0.10, six without PULocationID and DOLocationID | 13 | 7 | 0.0773 (33/427) | no |
| limit 0.15, all eight | 13 | 10 | 0.0211 (9/427) | no |
| limit 0.15, six without PULocationID and DOLocationID | 10 | 7 | 0.0211 (9/427) | no |
| limit 0.20, all eight | 9 | 13 | 0.0141 (6/427) | no |
| limit 0.20, six without PULocationID and DOLocationID | 9 | 10 | 0.0141 (6/427) | no |
| limit 0.25, all eight | 5 | 7 | 0.0094 (4/427) | no |
| limit 0.25, six without PULocationID and DOLocationID | 5 | 7 | 0.0094 (4/427) | no |
| limit 0.30, all eight | 3 | 4 | 0.0023 (1/427) | no |
| limit 0.30, six without PULocationID and DOLocationID | 3 | 4 | 0.0023 (1/427) | no |

(The attributable count can exceed the detected-within-7 count: a run detected after day 7 is
attributable when its control stays quiet up to its delay.)

### PR7B (test of record, margin 0.10)

| Month | Labels | Champion MAE | Reference MAE | Ratio | Limit | Condition | Label rows | Log records | Joined | Unmatched log |
|---|---|---|---|---|---|---|---|---|---|---|
| 2024-01 | control | 2.4666 | 2.6687 | 0.9243 | 2.9356 | no | 52,527 | 53,633 | 52,527 | 1,106 |
| 2024-01 | S4 | 3.0645 | 2.6687 | 1.1483 | 2.9356 | yes | 52,417 | 53,633 | 52,417 | 1,216 |
| 2024-07 | control | 2.5390 | 2.6145 | 0.9711 | 2.8759 | no | 47,697 | 48,813 | 47,697 | 1,116 |
| 2024-07 | S4 | 3.1177 | 2.6145 | 1.1925 | 2.8759 | yes | 47,621 | 48,813 | 47,621 | 1,192 |
| 2025-01 | control | 2.4496 | 2.6524 | 0.9236 | 2.9176 | no | 44,585 | 45,592 | 44,585 | 1,007 |
| 2025-01 | S4 | 3.0146 | 2.6524 | 1.1366 | 2.9176 | yes | 44,516 | 45,592 | 44,516 | 1,076 |
| 2025-07 | control | 4.2466 | 2.9304 | 1.4492 | 3.2235 | **yes** | 45,187 | 46,664 | 45,187 | 1,477 |
| 2025-07 | S4 | 4.9683 | 2.9304 | 1.6954 | 3.2235 | yes | 45,076 | 46,664 | 45,076 | 1,588 |
| 2026-01 | control | 3.1314 | 2.8932 | 1.0823 | 3.1825 | no | 37,513 | 38,955 | 37,513 | 1,442 |
| 2026-01 | S4 | 3.9694 | 2.8932 | 1.3720 | 3.1825 | yes | 37,422 | 38,955 | 37,422 | 1,533 |

- Target "at least 4 of 5 detected": **met** (5 of 5 with S4; also 5 of 5 with the variant
  `S4_with_over_60`, which keeps the 69 to 111 trips per month above 60 min).
- The paired control of 2025-07 also meets the performance condition (ratio 1.449): the
  2025-06 champion is already more than 10 % worse on the unchanged July 2025, so the
  detection in 2025-07 cannot be attributed to S4. In the other four months the control stays
  below the limit (ratios 0.924 to 1.082).
- Unmatched labels: 0 in every row. The unmatched log records are accepted requests whose
  trips are not in the label table: trips the record rules dropped from the feature table,
  plus, under S4, the trips dropped after the shift.
- Determinism: a second run of PR7B into `repeat-pr7b/` (wall time 298.3 s) has the same
  fingerprint, identical `results` and `table`, and a byte-identical `PR7B.csv`
  (`repeat-pr7b/comparison.txt`). PR7A was run once.

## Limits of the offline method

- No model API: requests are checked with the service's request model and logged in the
  API's record format, but no HTTP request is sent, so the API's own logger, batching and
  upload path are not exercised.
- No object store and no DAG: the framework's functions run on an in-memory store; the
  monitoring DAG, its scheduling, the Pushgateway metrics, the MLflow runs of the monitoring
  and the retraining decision are not part of these tests.
- The champions are harness fits, not registered versions; the reference MAE is the fit's
  validation MAE, the value the registry would write as `reference_mae`.
- S4 changes labels in the feature table directly; a real ingestion would change the drop-off
  time in the raw file and pass validation and feature building.
- The closed-loop run on the cluster (M3 loop run, D32) shows the real path: requests through
  the API, prediction log in the bucket, the monitoring DAG on schedule, and the trigger of
  retraining. These tests add the statistical part: detection delays over 15 shifted months,
  paired controls and a false-alarm rate, which the loop run cannot give.
