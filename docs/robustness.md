# Evaluation harness: scenario generator and preliminary robustness checks

Status: milestone M2. These are **preliminary validation and robustness checks** of the
first trained model and of the data contract. They are not the experiments of the evaluation
plan (Section 6 of the report). They run each fault or scenario once, on one model, without
repeated runs or confidence intervals, so they can show a problem but they cannot rank
designs or prove an effect.

## Design

- `harness/` is a separate root-level package. It is **not** part of the `mlops-framework`
  distribution, it is not installed with it and it is not copied into any image. So the
  framework itself contains no test-only code.
- The harness uses only the framework's public Python interfaces: `training.data`
  (`plan_batch`, `load_months`, `load_features`), `training.pipeline.fit_and_evaluate`,
  `training.baseline.ZonePairMedian`, `training.evaluation`, `training.gate.behaviour_tests`,
  `model.DurationPredictor`, `features.build_training_table` / `build_serving_frame`,
  `common.rules`, `common.schema.enforce_schema`, `validation.pipeline.validate_month` and
  `common.storage.DataStore`. It does not change any of them.
- It works in-process. It uses no Docker container and no MLflow server.
- Every number in `reports/robustness/`, `reports/robustness-20261207/` and
  `reports/robustness-20261210/` comes from a run of the commands below. `reports/robustness/`
  is the first run (2026-11-12), on which the report text is based;
  `reports/robustness-20261207/` and `reports/robustness-20261210/` are the re-runs described
  near the end of this file.

| Module | Role |
|---|---|
| `harness/env.py` | run context (data store, configs, output folders), code hashes |
| `harness/fits.py` | fits through `fit_and_evaluate` (variant (a) only), fit cache, base model M0 |
| `harness/frames.py` | request fields of a real month, aligned row by row with its feature table |
| `harness/scenarios.py` | scenario generator (pure, seeded functions) and the scenario store |
| `harness/corrupt.py` | corrupted copies of a raw batch with the expected contract verdicts |
| `harness/checks/` | the checks M0, V1, V2, R1-R7, and the detection tests PR7A/PR7B (`docs/detection.md`) |
| `harness/detection.py`, `harness/sensitivity.py` | building blocks of PR7A/PR7B and their D43 sensitivity analysis |
| `harness/results.py` | result files, fingerprints (resumability), CSV output |
| `harness/summary.py` | `summary.json` and `summary.md` |

## How to run

From the repository root (the path contains a space, so quote it in scripts):

```sh
uv run python -m harness list                  # checks and whether a result exists
uv run python -m harness run --all             # every check, in order (resumable)
uv run python -m harness run --only R5 R7      # some checks
uv run python -m harness run --only V1 --force # recompute although a current result exists
uv run python -m harness summary               # reports/robustness/summary.{json,md}
```

`run` also rewrites the summary at the end. The unit tests are in `tests/harness/` and run
with the normal `uv run pytest -q`. They use synthetic data and a tiny search budget.

### Resumability and caches

- **Result files.** Each check writes `reports/robustness/<id>.json`, plus `<id>.csv` when a
  series exists. The JSON has a `fingerprint`: a hash of the check id, its parameters and
  the content hashes of the framework source, the harness source, `configs/training.yaml` and
  `configs/data_contract.yaml`. `run` skips a check whose file has the current fingerprint,
  unless `--force` is given. The git commit is recorded, but it is not part of the
  fingerprint, so committing unchanged code does not invalidate the results.
- **Fit cache.** `data/harness_cache/fits/<batch>_seed<seed>[_f<fraction>_s<seed>]_<key>/`
  (git-ignored) holds `booster.txt`, `category_state.json`, `feature_spec.json`, the B0
  table and `fit.json` (metrics, θ*, K*, search table, wall and CPU time of the fit). The key
  hashes the batch, the seed, the subsample, the training configuration and the source of the
  framework packages a fit depends on (`common`, `features`, `model`, `training`). A harness
  change therefore re-evaluates the checks but does not retrain. Delete a fit folder to force
  that fit again.
- **Scenario store.** `data/scenarios/<scenario>/features.parquet` with
  `data/scenarios/<scenario>/manifest.json` (scenario, source month, seed, parameters, row
  counts, content SHA-256), and an index `data/scenarios/manifest.json`. The content hash is
  computed from the column names, dtypes and row values, not from the Parquet bytes.
  `results.R5.manifests` keeps a copy of the R5 manifests in git.

## Base model M0

Batch 2023-12, seed 42: training window 2023-09..11 and validation month 2023-12, the
production `configs/training.yaml` (10-configuration search, 4 threads), variant (a) only. It is
fitted once and then loaded from the fit cache. Check `M0` stops every check that uses M0
(`ReferenceMismatchError`) unless:

- the MAE on 2023-12 equals the reference value 2.668716115371728 of the original training
  run (tolerance 1e-12), and
- the model reloaded from its three files reproduces the same MAE.

## The checks

Every result JSON has these fields: `check`, `title`, `fingerprint`, `created_at`, `git_commit`,
`git_dirty`, `framework_source_sha256`, `fit_code_sha256`, `harness_source_sha256`,
`training_config_sha256`, `contract_sha256`, `seed`, `wall_time_s`, `timing_note`,
`parameters`, `results`, `table` (the rows of the summary table) and `notes`.

| Id | What it does | What it shows | What it does not show |
|---|---|---|---|
| V1 | Rolling origin inside 2023: batches 2023-04..2023-12 (9 folds, window 3, seed 42); per fold the MAE of the model and of B0 on the validation month, the relative improvement 1 − MAE/MAE_B0 and K*; mean, sample std (ddof = 1), min and max over the folds | How stable the error and the gain over B0 are across seasons inside the reference year | Out-of-year behaviour; the folds share months, so they are not independent |
| V2 | Batch 2023-12 with seeds 42, 7, 123, 2024, 31337; MAE, RMSE, K* and θ* per seed; mean, std and range of the MAE | How much of a difference between two runs can come from the seed alone (the seed changes the sampled search configurations and every LightGBM random source) | Variance from data; only five seeds |
| R1 | Log-normal noise on `trip_distance` of 2023-12: factor exp(σZ), Z ~ N(0,1) per trip, σ = 0.05, 0.10, 0.20, one seed; inputs rebuilt with `build_serving_frame`; MAE of M0 and its change | Sensitivity to measurement noise in the main numeric input | Systematic (biased) distance errors; that is S1 |
| R2 | `passenger_count`, `RatecodeID`, `trip_type` set to missing: each alone, all three, and all three for a seeded 15.6 % of the trips (the highest share in the real stream, 2025-07..2026-08); MAE on all trips and on the affected trips | What a request without the optional fields costs. In serving, `missing_block` = 1 when passenger_count and RatecodeID are both null, so those cases switch the indicator on, as the serving path would | Missingness that is correlated with the trip (as in the real joint block) |
| R3 | (i) the 2023-12 trips whose zone pair M0 maps to `rare` (fewer than 30 trips in the window, or unseen) versus the other trips, for M0 and B0; (ii) for 1/5/20 % of trips the pick-up zone is replaced by a real lookup zone that never occurs in the window (if there is none: 264/265); MAE, non-finite share, share outside [1, 60] | How much worse the model is on rare pairs and on unseen zones, and whether unseen ids break prediction | New zone ids outside the shipped lookup; real trips from such zones |
| R4 | Retrain on a seeded 50/25/10 % of the window rows (each month the same fraction, validation month unchanged, full pipeline including the search); MAE on 2023-12, K*, training time | How the error grows with less data, and the training-time saving | Learning curves with repeats; the rare-pair threshold stays at 30, so less data also means more `rare` pairs |
| R5 | (i) Synthetic shifts of 2023-12 stored as scenario datasets: S1 covariate (distance × 1.2), S2 categorical (pick-ups in borough Queens over-represented by resampling), S3 temporal (night pick-ups over-represented), S4 concept (durations × 1.25 in the busiest pick-up zones, inputs unchanged); MAE of M0 and B0 and the change. (ii) M0 and the never-refitted B0 on 2024-01, 2024-07, 2025-01, 2025-07, 2026-01, 2026-08: MAE, relative improvement, rows, share of rare/unseen pairs, behaviour tests | Which shift types hurt M0 and B0, and a first look at how a never-retrained model ages | Drift detection (later milestone); the synthetic shifts are single, simple changes |
| R6 | A grid of 4,320 requests through `build_serving_frame` and M0: distance 0.01, 0.1, 1, 10, 50, 100 mi × 5 zone cases (busiest pair 74→75, same zone 74→74, JFK 132 → Times Sq 230, unknown 264→264 and 265→265) × 24 hours × weekday/weekend/holiday × optional fields present/missing; finite?, min/max raw prediction, share outside [1, 60] (clipped by serving), whether the mean prediction rises with distance | Whether extreme but valid requests produce finite, plausible raw predictions, and how often serving would clip | Accuracy (no ground truth for a synthetic request) |
| R7 | Twelve corrupted copies of the real raw 2023-12 file (plus an untouched control), each validated by `validate_month` in a temporary local store; expected verdict from the contract written down in `harness/corrupt.py` before the first run; actual verdict, checks that fired, routing | Whether the data contract rejects the faults of requirement FR2 and routes them to quarantine | Faults that are not in the list; combinations of faults |

### L0: the never-retrained first model on the whole stream (H3)

Check `L0` scores the reference fit M0 (batch 2023-12, seed 42, from the fit cache; its
validation MAE must equal 2.668716115371728, as for every check that uses M0) on every month
from 2024-01 to 2026-08 (32 months), on the stored feature table of the month, the same way R5
scores its later months. Per month one row: rows, MAE of variant (a) (the production model), MAE
of the baseline B0 and the relative improvement over B0, all from the same fit. Variant (b) is not
part of the harness fit (`fit_and_evaluate` runs with `variants=("a",)`), so it is not scored
here; it is compared in the replay analysis. Command and result folder:

```sh
uv run python -m harness --data-dir <data dir> --reports-dir reports/baseline-l0-20261209 run --only L0
```

The folder `reports/baseline-l0-20261209/` holds `L0.json`, `L0.csv`, the summary and the console
output. It does not overwrite any older result.

### Scenario definitions (R5)

- **S1, covariate shift.** Every `trip_distance` × 1.2, durations unchanged, inputs rebuilt
  through the feature library. Only `trip_distance` (and the analysis column
  `log_trip_distance`) change.
- **S2, categorical shift.** Rows of 2023-12 are resampled with replacement to the same row
  count. Trips picked up in the borough Queens (`pickup_borough == "Queens"`) get weight 3, all
  other trips weight 1. The result reports the share before and after and the number of
  distinct Queens trips. The stored dataset is `S2_categorical_queens_pickups`.
  The first definition (decision D10 replaced it) gave weight 50 to pick-ups in the airport
  zones 1 (EWR), 132 (JFK) and 138 (LaGuardia). Green taxis may not pick up street hails at
  the airports, so only 4 airport pick-ups fall in a 7-day window (12 in December 2023), and
  each one was repeated many times: the scenario was driven by very few trips (issue O11).
  The R5 results of the first run and of the re-run of 2026-12-07, and the stored dataset
  `S2_categorical_airport_pickups` under `data/scenarios/`, come from that first definition.
  The re-run of 2026-12-10 is the first with the new definition: it wrote
  `S2_categorical_queens_pickups` and did not overwrite the old dataset.
- **S3, temporal shift.** The same resampling, with weight 3 for pick-up hours 0-5 (the
  `night` band).
- **S4, concept shift.** The busiest pick-up zones are the smallest set of zones, in decreasing
  trip count, that covers at least 50 % of the trips. The durations of their trips are
  multiplied by 1.25, and every model input stays the same. Trips that go above 60 minutes would
  be removed by the record rule in production. The check reports how many there are, and the
  MAE with them and without them.

### Expected contract verdicts (R7, contract 1.0.0)

| Fault | Expected | Rule that should fire |
|---|---|---|
| F01 required column `trip_distance` dropped | fail | `required_columns` |
| F02 `PULocationID` renamed to `PUlocationID` | fail | `required_columns` (plus warn `unknown_columns`) |
| F03 `trip_distance` stored as text | fail | `column_types` |
| F04 pick-up and drop-off shifted one month later | fail | `outside_month` |
| F05 file cut to 15,000 rows | fail | `row_count` |
| F06 5 % exact duplicate rows | fail | `duplicates` |
| F07 2 % negative distances | fail | `negative_distance_or_null_timestamp` |
| F08 `trip_type` missing in 30 % of rows | fail | `trip_type_missing` |
| F09 `passenger_count` entirely missing | pass | none: no check covers one block column on its own |
| F10 distances × 1,000 | fail | `distance_over_100` |
| F11 empty file with the right columns | fail | `row_count` |
| F12 not a Parquet file | fail | `readable` (pipeline quarantines unreadable files) |

F04 shifts both timestamps, so the durations stay valid and only the month rule can catch the
fault. Shifting only the pick-up would also make most durations negative. F09 is expected to
*pass*: the contract counts the joint block only when all five columns are null together,
`passenger_count` is nullable, and an all-null column is accepted by the schema. Whether that
gap matters is a question for the contract, not for the harness. A mismatch between the
expected and the actual verdict is reported as a finding; the contract is not changed to make
it disappear.

Contract 1.1.0 (`negative_distance_or_null_timestamp` also counts a missing `trip_distance`,
`PULocationID` or `DOLocationID`) does not change any expected verdict in this table: none of
the twelve faults leaves a missing distance or zone id in a batch that reaches the share
checks (F01-F03 stop at the structural checks). This was checked by reading the builders, not
by a new run on real data; the recorded results below were produced with contract 1.0.0.

## Results (first run, 2026-11-12)

These are the results in `reports/robustness/`, the run on which the report text is based.

The main observations of the first run are below. Read them as preliminary: one model, one seed
per scenario, no repeats.

- **M0** reproduces the reference exactly: MAE 2.668716115371728 on 2023-12, with the same
  value after a reload from its files. K* = 2996.
- **V1** (9 folds): model MAE 2.683 ± 0.146 (min 2.519, max 2.984). B0 MAE 4.125 ± 0.175.
  Relative improvement 0.350 ± 0.013 (0.333-0.367). 8 of 9 folds end at the 3,000-tree cap.
  The behaviour test (iv) fails in 5 folds, each time because of a single raw prediction ≤ 0
  (see `docs/issues/robustness.md`).
- **V2** (5 seeds): MAE 2.6717 ± 0.0018, range 0.0049. K* ranges from 1,025 to 3,000, because
  different seeds select different configurations. So two runs that differ by less than about
  0.005 min of MAE cannot be told apart from seed noise.
- **R1**: σ = 0.05 / 0.10 / 0.20 raise the MAE by 1.8 % / 6.0 % / 19.5 %.
- **R2**: all three optional fields missing for all trips: +2.3 % (RatecodeID matters most,
  +2.0 % on its own). At the 15.6 % stream share: +0.3 % overall, +2.2 % on the affected trips.
- **R3**: the 9,850 rare/unseen-pair trips (16.7 %) have MAE 4.68 for M0 versus 2.27 on the
  other trips (B0: 7.79 versus 3.38). Unseen pick-up zones never produce non-finite
  predictions. At 20 % replaced trips the MAE rises by 3.4 %.
- **R4**: 50 / 25 / 10 % of the window gives MAE +0.060 / +0.123 / +0.223, with fit times of
  80 / 39 / 16 s against 301 s for the full window.
- **R5**: S1 (distance × 1.2) +24.7 % for M0, while B0 is unchanged; S4 (concept) +33.2 % for M0
  and +19.9 % for B0 (200 trips pass 60 min; without them +30.1 % and +17.4 %); S2 and S3
  change the MAE by less than 1 % for M0. On real later months the never-retrained M0 keeps a
  30-36 % gain over its never-refitted B0, but its MAE rises from 2.67 (2023-12) to 3.21
  (2026-01) and 3.05 (2026-08). The share of rare/unseen pairs grows from 16.7 % to 25.2 %.
- **R6**: all 4,320 raw predictions are finite, in 0.715-57.95 min. 1.1 % are below 1 min and
  would be clipped (very short trips in the same zone and in zone 265). The mean prediction
  never decreases with distance, but it is flat between 0.01 and 0.1 mi and between 50 and
  100 mi, because the trees have no split there.
- **R7**: 12 of 12 faults are handled as expected and the control passes. F09 (passenger_count
  entirely missing) passes, as the contract predicts. This is a gap in the contract.

The full numbers are in `reports/robustness/summary.md` (one table per check) and in the
per-check JSON/CSV files next to it. All wall times were measured on a shared laptop while
other engineers' jobs were running (CPU load near 100 % at times). Treat them as indicative
only.

## Re-run of 2026-12-07 (after the review fixes)

The whole harness was run again with `uv run python -m harness run --all` into a new folder,
`reports/robustness-20261207/`, at commit `94fdbf0` with a clean tree
(`git_commit` and `git_dirty` false in every check of `summary.json`). The first run
(`reports/robustness/`, commit `fcd185c`) is not changed.

- **Code hashes differ.** `fit_code_sha256`, `framework_source_sha256` and `contract_sha256`
  are different from those of the first run (`framework_source_sha256` `79b1335b...` against
  `55bc1bbd...`), while `harness_source_sha256` and `training_config_sha256` are equal. So no
  fit of the first run could be reused. M0 has `from_cache` false and a fit time of 189.6 s. The
  first run's M0 row was served from its cache (`from_cache` true).
- **Comparison with the first run.** The nine CSV files (R1-R7, V1, V2) were compared cell by
  cell: same header and same number of rows in each file, and 1,007 cells compared, of which
  0 differ. The columns `fit_wall_s` and `from_cache` (36 cells in `R4.csv`, `V1.csv` and
  `V2.csv`) were left out, because they hold times and cache states. M0 gives MAE
  2.668716115371728 in both runs (`equals_reference` true in the new run).
- **Wall time.** The sum of `wall_time_s` over the ten checks in `summary.json` is 2,898.4 s
  (M0 200.8, V1 1,629.4, V2 683.9, R1 48.7, R2 49.3, R3 29.4, R4 154.0, R5 100.9, R6 0.7,
  R7 1.4). The sum is computed here; `summary.json` has no total. The wall times of the first
  run (sum 922.8 s) are not comparable, because its fits came from the cache.
- **Result.** The CSV values behind the numbers listed under "Results (first run, 2026-11-12)" are reproduced with the
  changed code, the contract hash included. The new CSV files carry the same values.

## Re-run of 2026-12-10 (final state)

The harness was run again on 10 December with `run --all` and then `summary` into a new folder,
`reports/robustness-20261210/`, at commit `697e5a9` with a clean tree (`git_commit` and
`git_dirty` false in every check of `summary.json`). The console is
`reports/robustness-20261210/console.txt`: started 08:20:45, `harness run exit=127` at 09:02:48,
`harness summary exit=0` at 09:02:51. The runs of 12 November and 7 December are not changed.
The values compared below are those under `results` in each check's JSON file, without times
and cache states (`fit_wall_s`, `fit_cpu_s`, `fit_seconds`, `from_cache`, `fit_dir`).

- **Done and identical.** The ten checks M0, V1, V2 and R1 to R7 are `done`. Every result value
  of V2, R1, R2, R3, R4, R6 and R7 equals that of the re-run of 2026-12-07. M0 gives MAE
  2.668716115371728, equal to `reference_mae` and to the MAE after a reload, with 2,996 trees;
  its fit came from the fit cache (`from_cache` true, wall time 11.8 s). The MAEs of V1 and of
  R5, apart from the scenario S2, are unchanged.
- **Behaviour test (iv).** M0's behaviour result has two new fields, `non_positive_share` 0.0
  and `max_non_positive_share` 0.0001. In V1 the folds 2023-05 to 2023-09 now have
  `behaviour_passed` true; on 7 December each failed because of one raw prediction <= 0
  (minimum -0.3487, -0.1483, -0.1022, -0.0667, -0.0989). In R5 the later months 2024-01, 2025-01
  and 2026-01 now pass (2, 1 and 2 raw predictions <= 0, minimum -0.2006, -0.3543, -0.9222). The
  minimum raw predictions are the same in both runs; only these verdicts changed. Cause: pull
  request #12 (commit `d6592e8`, "Make the behaviour test share-based, redefine scenario S2,
  record O9 and O11 evidence") changed `training/gate.py` and `configs/training.yaml` after the
  run of 7 December: the positivity part of (iv) passes when at most
  `gate.behaviour.max_non_positive_share` (0.0001) of the raw predictions are <= 0, where before
  every raw prediction had to be > 0 (issue O8, `docs/issues/training.md`).
- **Scenario S2.** The same pull request #12 changed `harness/checks/shift.py`: S2 is now the
  Queens pick-ups with weight 3 (`S2_categorical_queens_pickups`) instead of the airport zones
  1, 132 and 138 with weight 50 (`S2_categorical_airport_pickups`; see "Scenario definitions").
  R5, row S2 (shares and percentages rounded):

| S2 | 7 December: airport zones, weight 50 | 10 December: Queens, weight 3 |
|---|---|---|
| Target rows before resampling | 12 | 15,262 |
| Share before -> after (expected after) | 0.000203 -> 0.010125 (0.010059) | 0.258411 -> 0.509372 (0.511090) |
| Distinct target rows after | 12 | 13,089 |
| M0 MAE (change) | 2.676299874631159 (+0.28 %) | 2.790170020834566 (+4.55 %) |
| B0 MAE (change) | 4.161179684281223 (+1.17 %) | 4.291210640975715 (+4.33 %) |

- **Stop during PR7A.** `run --all` runs every check of the harness in order, so after R7 it
  started PR7A; PR7B and L0 would have followed. These three were not part of the planned re-run:
  their results of record are `reports/detection-20261208/` (PR7A, PR7B, `docs/detection.md`)
  and `reports/baseline-l0-20261209/` (L0). The process was stopped by hand at 09:02:48, during
  the first fit of PR7A (last console lines: "champion of 2024-07: fit of batch 2024-06", then
  `harness run exit=127`). No PR7A file was written, and the summary lists PR7A, PR7B and L0 as
  `not run`. This is not the failure of a check.
- **Wall time.** The sum of `wall_time_s` over the ten checks in `summary.json` is 2,398.0 s
  (M0 11.8, V1 1,398.6, V2 625.7, R1 52.1, R2 55.2, R3 30.4, R4 118.6, R5 103.3, R6 0.8, R7 1.5),
  computed here, on a shared machine.

## Faulty model versions

Status: milestone M3 (decision D28). The automatic rollback of a canary release can only be
proven with a model version that really fails or really is slow. The harness registers such
versions in the MLflow registry. The framework, the model API and the images contain no
test code for this: a faulty version is an ordinary registered version whose model code comes
from the harness.

```sh
uv run python -m harness faults register --kind failing --from-version 1 [--alias challenger] [--model NAME]
uv run python -m harness faults register --kind slow --delay-ms 300 --from-version 1 --alias challenger
uv run python -m harness faults list
uv run python -m harness faults remove --version 5
```

- `register` copies version N into a new version: the same booster, category state and feature
  specification, the same signature and requirements. It uses the MLflow store of the framework
  settings (`MLOPS_MLFLOW_TRACKING_URI`; the model name defaults to `registered_model_name`) and
  prints one JSON document (model, new version, kind, source version, run id, alias).
- `failing`: every `predict` call raises `FaultInjectedError`. The model API answers 500 and
  counts it (`model_api_http_requests_total{status="500"}`, `model_api_prediction_errors_total{stage="model"}`);
  `/ready` stays true.
- `slow`: every `predict` call waits `--delay-ms` (default 300) and then answers exactly as
  version N.
- Tags: `harness_fault`, `fault_source_version`, `fault_delay_ms` (slow only),
  `registered_by=harness`. No gate or lineage tag of version N is copied, so the version does
  not look like a trained one. The MLflow run lives in the experiment `<experiment>-harness-faults`,
  never in the training experiment, so the cool-down rule (finished training runs) is unaffected.
- `--alias challenger` sets `@challenger` (the promotion path only accepts a challenger). The
  command never touches `@champion`. `remove` deletes only versions that carry `harness_fault`
  and are not the champion, and removes their `@challenger` alias first.
- Why the version loads without the harness: the wrapper is logged as model code
  (`mlflow.pyfunc.log_model(python_model=<file>)`, "models from code"). MLflow stores
  `harness/model_code/faulty_duration_model.py` inside the model and executes it at load time.
  It imports only the standard library, `mlflow` and `mlops_framework.model`, so the model API
  image loads it. The kind and the delay are read from the stored `model_config`.
  `tests/harness/test_faults.py` proves this in a separate Python process in which `harness`
  cannot be imported.
- The faulty version has no input example (MLflow would call `predict` on it while logging).
