# Pipeline DAGs

The four pipeline DAGs of milestone M3 (brief 3.8): `ingestion`, `training`, `monitoring` and
`promotion`. They run in the Airflow of the kind cluster (namespace `mlops-core`), which git-sync
fills from the folder `dags/` of the branch that the Argo CD Application `airflow` tracks.
`cluster_smoke` stays as it was; the Compose smoke DAG `platform_smoke` was removed with the
Compose Airflow (work package P3a, decision D31).

## Rules that every DAG file follows

- Module level imports only Airflow, the standard library and the two light modules
  `dags/pipeline_constants.py` and `dags/pipeline_logic.py`. Every heavy step runs in a pod of the
  pipeline image through `dags/mlops_pod.py::mlops_task`; the DAG check fails a DAG file that
  imports a heavy library at module level.
- `pipeline_constants.py` holds the values that mirror the framework (month pattern, TLC address,
  seed 42, promotion mode `auto`, merge and rollout time limits, cron expressions).
  `tests/dags/test_pipeline_constants.py` compares each value with its source in
  `configs/*.yaml`, `common/` or `scripts/publish_mirror.py`, so a change on one side fails the
  offline tests.
- `pipeline_logic.py` holds the pure functions: parameter checks, branch decisions, the payloads
  of the triggered runs. They raise `ParameterError` or `DocumentError`; the tasks turn these
  into `AirflowFailException`, so a bad parameter or a missing or malformed pod result fails the
  task at once and without retries.
- Every run checks its parameters in an Airflow task (`resolve_*`) before the first pod. Values
  reach the pods only as command arguments (templated from the result of `resolve_*`) or as
  environment variables; there is no shell string.
- A pod writes the JSON document of its `mlops` command to XCom. A branch reads this document and
  fails clearly when it is missing or has no expected field.
- Only `train_lightgbm` uses the resource class `training`; every other pod uses `small`.
- A task that waits for a long time has a time limit (`execution_timeout`) and no retry:
  `wait_merge` 86 400 + 900 s, `wait_rollout` 2 400 + 900 s.

## ingestion

Schedule: on the first day of every month at 00:00 UTC (`CronDataIntervalTimetable`,
`catchup=False`, one active run). Parameters: `month` (`YYYY-MM`, empty = the month of the data
interval), `source` (http or https address of a TLC mirror, empty = the TLC portal), `as_of`
(`YYYY-MM-DD`, passed on to the asset event), `pointer` (`publish` or `skip`).

| Task | Kind | What it does |
|---|---|---|
| `resolve_month` | Python | checks the parameters; decides whether the run waits for new data (only a scheduled run without a named month waits) |
| `check_new_data` | sensor, `reschedule` mode | HEAD request for the month's file every 6 h, at most 75 days; between pokes the task holds no worker slot |
| `ingest_raw` | pod | `mlops ingestion ingest --month --source --json` |
| `pointer_mode` | short circuit | continues to `publish_pointer` only with `pointer=publish` |
| `publish_pointer` | pod | `mlops ingestion publish-pointer --month` (pull request of the DVC pointer) |
| `validate_contract` | pod | `mlops validation run --month --json --exit-zero-on-fail` |
| `route_batch` | branch | `build_features` when the batch passed, `quarantine_and_alert` when it failed the contract |
| `quarantine_and_alert` | Python | fails the run with the failed checks of the contract; the failed run raises the alert `AirflowDagRunFailed` (e-mail through Mailpit) |
| `build_features` | pod | `mlops features build --month` |
| `publish_asset` | Python, outlet | sends an event of the asset `validated-batch` with `extra = {month, as_of}` |

A quarantined batch sends no asset event, so neither `training` nor `monitoring` starts.

## training

Schedule: the asset `validated-batch`, or a run triggered by `monitoring` or by hand. Parameters:
`batch` (`YYYY-MM`, empty = the month of the latest asset event), `reason` (free text), `as_of`,
`seed` (default 42 as in `configs/training.yaml`).

`resolve_batch` → `decide_retrain` (pod, `mlops training decide`) → `choose_path`:

- `skip_and_log` when the decision is not to retrain (the run ends in success);
- otherwise `temporal_split` (pod, starts the MLflow run and returns its `run_id`) →
  `check_split` → `train_baseline` and `train_lightgbm` (class `training`) →
  `evaluate_vs_champion` → `quality_gate` → `register_challenger` → `choose_promotion` →
  `trigger_promotion` (starts `promotion` with the registered version) or `no_promotion`.

The `run_id` of `temporal_split` is the only link between the stages: every later pod gets it as
`--run-id`. `check_abort` (trigger rule `all_done`) reads the states of the stage tasks of the
run; when one of them failed after `temporal_split`, `abort_run` (pod, `mlops training abort
--run-id --reason`) marks the MLflow run `FAILED`, and the Airflow run still ends failed.

## monitoring

Schedule: every day at 02:00 UTC or on an event of `validated-batch`
(`AssetOrTimeSchedule`). Parameters: `date` (`YYYY-MM-DD`, empty = `as_of` of the run, of the
asset event, or the run day), `as_of`.

`resolve_date` → `plan` (pod, `mlops monitoring plan --date`) → `read_plan` (branch to the checks
that the plan lists) → `drift`, `performance`, `service_health` (pods, `mlops monitoring drift`,
`performance`, `health`) → `decide_trigger` (trigger rule `none_failed`) → `trigger_training`
(starts `training` with `batch`, `reason`, `as_of`) or `no_trigger`.

`mlops monitoring health` reads `/ready` and `/version` of the model API
(`health.model_api_url` in `configs/monitoring.yaml`, environment variable
`MLOPS_MODEL_API_URL`), compares the served version with `@champion` and pushes the gauges of job
`mlops_monitoring_health` to the Pushgateway. Its `status` is one of `ok`, `version_mismatch`,
`no_champion`, `not_ready`, `unreachable`; the command exits 0 in every case, so the result
reaches the decision.

## promotion

Schedule: none (started by `training` or by hand). Parameters: `version` (registered model
version, integer), `mode` (`auto` or `manual`, default `auto` as in `configs/promotion.yaml`).

`resolve_version` → `open_pull_request` (pod, `mlops promotion open --version
--check-deployed-first`) → `after_open`:

- `already_deployed` when the values file on `main` already serves the version (the run ends in
  success; no pull request);
- otherwise `wait_merge` → `after_merge` → `not_merged` (fails the run) or `wait_rollout` →
  `after_rollout` (trigger rule `all_done`) → `finalize` or `revert` → `release_failed` (fails the
  run after a revert).

## Options added to existing commands for the DAGs

| Command | Option or field | Effect |
|---|---|---|
| `mlops validation run` | `--json` | one JSON document on stdout: per month `status`, `contract_failed`, `routed_to`, `reasons` (check, kind, count, share, limits) and output keys |
| `mlops validation run` | `--exit-zero-on-fail` | a batch that fails the contract ends with exit code 0 (field `exit_zero_on_fail: true`); a missing raw file still exits 1 |
| `mlops promotion open` | `--check-deployed-first` | when the values file already holds the version, returns `status: already_deployed` (field `checked_before_registry: true`) before the registry is read |
| `mlops monitoring health` | new command | see above |

## Shape check

`tests/dags/check_dags.py` runs in the pinned Airflow image (CI stage `dag-integrity`). Besides
the import and cycle checks it compares every pipeline DAG with `tests/dags/expected_dags.json`:
tasks, operator, downstream tasks, trigger rule, retries, resource class, schedule,
`max_active_runs` and parameters. `--dump` prints the current shape for a deliberate update of
the file.

## Time schedules switched off in the test cluster (decision D44)

The DAG files read the environment variable `MLOPS_DAG_TIME_SCHEDULES` when they are parsed
(`dags/pipeline_logic.py::time_schedules_enabled`). Unset, empty or `on`: the schedules as
described above (the default for real operation). `off`: `ingestion` has no schedule and
`monitoring` runs only on the asset event `validated-batch`; `training` and `promotion` are
unchanged, and manual runs work as before. Any other value is an import error of the DAG file.
`deploy/kind/airflow-values.yaml` sets `off` in the global `env` list of the chart, which reaches
the scheduler, the DAG processor and the API server, and sets `[core]
dags_are_paused_at_creation = False`, so that the DAGs of a rebuilt cluster start unpaused
(DAGs already known to the database keep their pause state).

The DAG check (`tests/dags/check_dags.py`, CI stage `dag-integrity`) parses the folder twice:
with the variable unset against `tests/dags/expected_dags.json` (the schedules as designed), and
with `off`, where `ingestion` must have `NullTimetable`, `monitoring` `AssetTriggeredTimetable
assets=['validated-batch']`, and every other part of every DAG must equal the default parse.

The schedules themselves were seen to work on 2026-12-08, before the switch: unpausing the DAGs
created the scheduled `ingestion` run of the interval 2026-11
(`reports/cluster/ingestion-scheduled-wait-m3p2b-20261208.json`, sensor in reschedule mode) and
the scheduled `monitoring` run of 02:00 UTC (`reports/cluster/monitoring-scheduled-run-m3p2b-20261208.json`).
After the switch (commit `f4dcb18`) the API listed `ingestion` as "Never, external triggers
only" and `monitoring` as "Triggered by assets".

## Operator notes

- With the time schedules on: unpausing `ingestion` creates at once the scheduled run of the
  latest complete month (`catchup=False`). Its sensor waits for that month's file on the TLC portal for up to 75 days,
  and with `max_active_runs=1` a manual run queues behind it. To start a manual run first, set
  `check_new_data` of that run to `skipped` (REST API or UI); the run then ends in success with
  every later task skipped. Unpausing `monitoring` likewise starts the run of the latest 02:00
  UTC time point.
- A scheduled `ingestion` run uses `pointer=publish`, so a new month leads to a pull request of
  its DVC pointer through the GitHub App.
- `scripts/cluster_smoke.py dag-run --dag-id <dag> --conf '<json>' [--follow <dag>]
  [--memory-task <task>] [--mail-limit <s>] --out <file>` starts a run through the REST API and
  records task states and durations, return values, asset events, the runs of followed DAGs that
  start after it, pod timings, `memory.peak` of the pods (cgroup v2 of the kind node, polled every
  second, so a lower bound for pods that end within seconds) and, for a failed run, the
  `AirflowDagRunFailed` e-mail. A followed `training` run that chooses `temporal_split` is marked
  failed before `train_lightgbm`.

## Cluster runs of 2026-12-08 (work package P2b; shared machine)

Timings come from a shared machine while other work packages used the same Docker Desktop and
cluster; they show the order of magnitude, not a benchmark. Every pipeline pod ran the training
image built from this branch (`mlops-training@sha256:8b967dd9...`, see
`docs/issues/airflow.md`); raw results are in `reports/cluster/*-m3p2b-20261208.json`.

Seed by hand (`seed-m3p2b-20261208.json`): the functions of the new seed step stored 2023-09..2023-12
from the local mirror in the cluster's buckets (60.17 s for the four months; each month passed
the contract: 60 336, 60 797, 58 917 and 59 061 rows in the feature tables), then `mlops registry
bootstrap-champion --version 1 --force` (5.27 s) published the reference data
`nyc-green-duration/v1/reference.parquet` and left `@champion` on version 1. A second call of
the data seed found all four months and ran nothing (0.02 s). No training ran.

| Run | Result | Trigger to final state |
|---|---|---|
| `ingestion` 2024-01, `pointer=skip` (`dag-run-ingestion-2024-01-skip-...`) | success; contract pass (56 551 rows), feature table, asset event; `training` (asset) chose `skip_and_log` (reasons `no_condition`, drift `insufficient_data`); `monitoring` (asset) ran plan, drift, performance (2024-01) and health (`ok`, served 1 = champion 1), `no_trigger` | 34.39 s |
| pointer check (`pointer-compare-2024-01-...`) | pointer stored by `ingest_raw` and the file committed in Git byte-identical (113 bytes, sha256 `664bb15a...`) | |
| `ingestion` 2024-01, `pointer=publish` (`dag-run-ingestion-2024-01-publish-...`) | success; raw `unchanged`, DVC `nothing to push`; `publish_pointer` -> `unchanged` (no pull request); `training` again `skip_and_log` (performance now `not_degraded`); `monitoring` success | 34.58 s |
| `monitoring` date 2024-01-08 (`dag-run-monitoring-2024-01-08-...`) | success; plan without a performance month; drift `insufficient_data` (no prediction log in the window 2024-01-01..2024-01-08); health `ok`; `no_trigger` | 36.62 s |
| `ingestion` 2031-01, contract-failing synthetic file, `pointer=skip` (`dag-run-ingestion-2031-01-quarantine-...`) | failed at `quarantine_and_alert`: `joint_missing` and `trip_type_missing` share 0.30 > 0.25; batch in `quarantine`, not in `validated`; no asset event, no `training` or `monitoring` run; e-mail `[FIRING:1] AirflowDagRunFailed (ingestion ...)` 52.96 s after the end of the run | 41.0 s |
| `promotion` version 1 (`dag-run-promotion-v1-...`) | success; `open_pull_request` -> `already_deployed` (values file on `main` at `6bfe945` holds version 1), run ended at `already_deployed` | 20.39 s |

Pod task durations: `ingest_raw` 8.09-14.41 s, `validate_contract` 8.03-12.03 s,
`build_features` 7.29-7.80 s, `publish_pointer` 8.58 s, `plan` 8.35-21.33 s, `drift`
13.16-17.55 s, `performance` 85.13 s, `service_health` 9.49-12.12 s, `decide_retrain`
9.43-19.85 s, `open_pull_request` 9.08 s (Airflow task durations; each includes the pod start,
0-3 s from creation to the start of the base container with the image already on the node).

Highest `memory.peak` seen (MiB, pod / base container): `validate_contract` 240.6 / 238.1,
`build_features` 247.2 / 246.5, `ingest_raw` 211.4 / 207.9, `drift` 280.6 / 279.9, `plan`
192.3 / 174.8, `service_health` 135.3 / 134.6, `publish_pointer` 120.7 / 119.7,
`open_pull_request` 101.5 / 100.7. `performance` was not sampled; its own report gives a peak RSS
of 488.3 MB. All are below the 1 GiB limit of class `small`, so the monthly validation and
feature steps fit it; the validation and feature peaks are close to its 256 MiB request.

The scheduled runs that the first unpause created are recorded too:
`ingestion-scheduled-wait-m3p2b-20261208.json` (sensor `up_for_reschedule` with no pool slot
occupied, then skipped by hand) and `monitoring-scheduled-run-m3p2b-20261208.json` (date
2026-12-08, performance of 2023-12 `ok`, `no_trigger`). After the runs the test month was removed
from the bucket `tlc-mirror` (`publish-mirror-remove-2031-01-...`); its raw and quarantine objects
stay in the cluster as evidence. The four pipeline DAGs were paused again at the end.

## First trial of the replay driver against these DAGs (2026-12-08; shared machine)

With the time schedules off, the DAGs unpaused and the pipeline image of this branch, the
replay driver of `harness/replay/` (`docs/replay.md`) worked against the real services without
a change:

- `python -m harness replay dag-run --dag monitoring --conf '{"date": "2024-01-08", "as_of":
  "2024-01-08"}' --wait` (`reports/replay/trial-m3p2b-20261208-dag-run/`): run success in 28.5 s,
  `drift` `insufficient_data` with `window.rows` 0, `no_trigger`; the driver read task states and
  the result documents of `resolve_date`, `plan`, `drift` and `service_health`.
- `python -m harness replay run --months 2024-01 --days 1 1` (`reports/replay/trial-m3p2b-20261208/`,
  with the driver's stdout and log): 1 189 trips of 2024-01-01 in 24 requests, 1 129 accepted by
  model version 1, 60 refused by request validation (`trip_distance` above the limit 58,
  not above 0 twice); the `monitoring` run for 2024-01-02 found 1 129 live rows in the drift
  window, equal to the accepted trips (`counts_match: true`), drift `ok`, `no_trigger`. Month
  end: upload `unchanged`, `ingestion` with `pointer=publish` success, `publish_pointer`
  `unchanged` (no pull request), asset event `{month: 2024-01, as_of: 2024-02-01}`, then
  `training` `skip_and_log` (`no_condition`) and `monitoring` (date 2024-02-01,
  `insufficient_data`). Step times: send 1.86 s, monitor 47.95 s, publish 0.57 s, ingest 62.32 s.
