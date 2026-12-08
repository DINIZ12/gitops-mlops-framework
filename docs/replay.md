# Replay driver and model-version reset — operator notes

Milestone M3 (brief 3.9, D15, D18, D32, D35). `python -m harness replay` replays TLC months day
by day against the kind cluster, through public interfaces only: the model API, the Airflow
REST API, the object store and the harness's own scenario functions. `scripts/reset_model_version.py`
sets `model.version` on `main` back after a loop run.

**State: tested offline** (fakes of the model API, Airflow and the object store,
`tests/harness/test_replay_driver.py`, `tests/deploy/test_reset_model_version.py`) **and tried
once against the cluster** on 8 December 2026: one `replay dag-run` of `monitoring` and one
`replay run` of a single day of 2024-01 with its month-end step, both without a correction of the
driver (`reports/replay/trial-m3p2b-20261208-dag-run/`, `reports/replay/trial-m3p2b-20261208/`;
see `docs/dags.md`). No retraining, promotion or rollback has gone through the driver yet, and
the reset script has not called GitHub. The pipeline DAGs (`ingestion`, `training`, `monitoring`,
`promotion`) were not on `main` when the driver was written; DAG ids, parameters and task ids
follow brief 3.8.

## What `replay run` does

For every month `t` (in the order given) and every calendar day `d` of `t`:

1. **send** — the trips of the month's file whose pick-up date (New York local time, as in the
   file) is `d` go to `POST /v1/predict` in pick-up order, `--trips-per-request` trips per
   request, header `X-Traffic-Class: live`. Trips of the file with a pick-up date outside the
   month are counted (`outside_month_in_file`) and never sent. A request answered with 422 is
   sent again without the trips the API named in its error body; those trips are counted as
   refused with the reason `field:type`. A 503 (model not ready) is tried again up to three
   times. Any other server error, a time-out or a connection error stops the replay. The day
   row records trips, requests, accepted, refused (with reasons), seconds and the model
   version(s) that answered. Two versions within one day stop the replay unless a `promotion`
   run is queued or running (rollout).
2. **monitor** — after `--settle-seconds` (default 12 s; the API flushes its prediction log
   every 5 s) a `monitoring` run starts with `date` = `as_of` = `d + 1`. The driver waits for
   it, then until no `training` or `promotion` run is queued or running in two polls in a row,
   and records every run that started in the period. The drift window's live row count
   (`window.rows` of the result document of the task `drift`) is compared with the trips the
   API accepted for the replayed dates of `[d - 6, d]`, across months of the same replay. A
   mismatch is a warning (`counts_warning` in the day row, `warnings` in the summary); with
   `--strict-counts` it stops the replay.

After the last day of `t`:

3. **publish** — the month's file (the shifted file for the scenario month) is uploaded to the
   bucket `tlc-mirror` at `trip-data/green_tripdata_<t>.parquet`, with its sha256 as metadata;
   an object with the same size and sha256 is not uploaded again.
4. **ingest** — an `ingestion` run with `month` = `t`, `source` = `--source-in-cluster`,
   `as_of` = first day of `t + 1`, `pointer` = `publish` (unchanged month) or `skip` (scenario
   month: a shifted file never gets a pointer in Git). After it, when its task `publish_asset`
   succeeded, the driver waits up to `--asset-wait` seconds for a `training` and a
   `monitoring` run of the asset event (a warning if one does not appear), then until
   `training`, `monitoring` and `promotion` are quiet, and records every run of the period.

**Failed runs.** A failed `ingestion`, `monitoring` or `training` run stops the replay with exit
code 1. A failed `promotion` run whose task `revert` succeeded is the expected automatic
rollback: it is recorded (`expected_rollback: true`) and the replay goes on. Any other failed
`promotion` run stops the replay. A paused pipeline DAG stops the replay before a run is
started (a run of a paused DAG would stay queued).

**Background load.** While a `promotion` run has its task `wait_rollout` running, a thread sends
one-trip requests with `X-Traffic-Class: warmup` at `--background-rate` requests per second,
built from valid trips (record rules, zone range) of `--background-month` (default 2023-12)
of the mirror. It stops when the task ends, on an error that stops the replay and on Ctrl-C;
requests sent and failed are recorded per promotion run.

**Scenario.** `--scenario <id>@<YYYY-MM>` applies one shift scenario of the check R5
(`harness/checks/shift.py`, same functions and parameters) **once to the month's raw TLC
file**. The shifted file is written to `<out>/files/` and is both what is published and what
the requests are built from. Ids: `S1` (`S1_covariate_distance_x1.2`: raw `trip_distance` ×
1.2), `S2` (`S2_categorical_queens_pickups`) and `S3` (`S3_temporal_night`): resampling of raw
records, `S4` (`S4_concept_busiest_zones_x1.25`: drop-off moved so that the duration of trips
from the busiest pick-up zones is × 1.25; request fields unchanged). S2 and S3 are refused
before anything is sent: resampling with replacement repeats records exactly (41.8 % and
38.6 % exact duplicates for 2024-02), the contract fails a batch above 1 % and
de-duplication would undo the shift (`docs/issues/robustness.md`).

## Options

| Option | Default | Meaning |
|---|---|---|
| `--months` | required | months in calendar order |
| `--scenario` | none | `ID@YYYY-MM` (ID `S1`, `S4` or the full id) |
| `--mirror` | required | local TLC mirror (`trip-data/green_tripdata_YYYY-MM.parquet`) |
| `--api`, `--airflow`, `--object-store` | `http://127.0.0.1:18000`, `:18081`, `:18333` | host ports of the kind cluster |
| `--source-in-cluster` | `http://seaweedfs.mlops-core.svc.cluster.local:8333/tlc-mirror` | `source` of the ingestion runs |
| `--env-file` | `deploy/.env` | `AIRFLOW_ADMIN_USER`, `AIRFLOW_ADMIN_PASSWORD`, `S3_ACCESS_KEY_ID`, `S3_SECRET_ACCESS_KEY`, `S3_REGION`; never printed or written |
| `--out` | `reports/replay/<UTC stamp>` | new folder; an existing one is refused unless `--resume` |
| `--resume` | off | continue the replay in `--out` |
| `--days FIRST LAST` | all | replay only these days of each month (short tests) |
| `--trips-per-request` | 100 | at most the API limit (100) |
| `--background-month`, `--background-rate` | 2023-12, 5 | warm-up load during a rollout |
| `--run-limit`, `--wait-limit` | 3600 s, 10800 s | time limit of one DAG run and of one waiting period |
| `--poll` | 10 s | poll interval of Airflow |
| `--settle-seconds` | 12 | wait between a day's requests and its monitoring run |
| `--asset-wait` | 180 s | wait for the runs of the asset event |
| `--strict-counts` | off | stop on a drift-window count mismatch |

Exit codes: 0 finished, 1 stopped (resumable), 2 bad options, 130 Ctrl-C (resumable).

## Result files (in `--out`)

| File | Content |
|---|---|
| `timeline.json`, `.csv` | every step with start, end (UTC), seconds, status and details |
| `days.json`, `.csv` | one row per replayed day: trips, requests, accepted, refused (reasons), seconds, versions, monitoring run, drift status, significant drift, drifted features, scores, trigger, window rows reported and expected, runs of the period |
| `dag_runs.json`, `.csv` | every DAG run: DAG id, run id, parameters, state, seconds, task states, result documents (JSON only) |
| `summary.json` | finished or stopped (with reason), scenario and files, retraining decisions, trainings, gate verdicts, promotions, rollbacks, serving version per day, background load, warnings, seconds |
| `state.json`, `records.json` | resume state and the raw records |
| `files/` | the shifted month file of a scenario |

Every JSON file has the framework version and source hash, the harness source hash, the git
commit, the options (without secrets) and UTC times. Credentials, tokens and keys are removed
from every error text before it is logged or written.

## Resume

After every finished step `state.json` is replaced atomically (temporary file, then rename).
A send step also stores its progress after every answered request, so `--resume` continues
with the next unsent request and never sends a request of a day again that the API answered.
A request that failed without an answer (time-out, connection error, 5xx) is sent again on
resume; a 5xx or a missing answer means that the API logged nothing, except for a time-out
after the server had answered, which cannot be told apart. Each DAG run of a step gets a run
id chosen by the driver and stored before the run is started; a resumed step waits for that
run instead of starting a second one. When a run failed, the step is not done and a resume
starts a new run for it. A resume refuses other months, scenario, days or trips per request.

```sh
uv run python -m harness replay run --months 2024-01 2024-02 --scenario S4@2024-02 \
  --mirror "../tlc-mirror" --out reports/replay/m3-loop
uv run python -m harness replay run --months 2024-01 2024-02 --scenario S4@2024-02 \
  --mirror "../tlc-mirror" --out reports/replay/m3-loop --resume
```

## `replay dag-run`

`python -m harness replay dag-run --dag <id> --conf '<json>' [--wait]` starts one run through
the REST API with the same client. With `--wait` it waits for the run and then until
`training`, `monitoring` and `promotion` are quiet, and prints the records of every run that
started (same fields as `dag_runs.json`). With `--mirror` the warm-up load runs during a
rollout. Exit code 1 when a run failed (an expected rollback is not a failure).

```sh
uv run python -m harness replay dag-run --dag promotion --conf '{"version": 3}' --wait \
  --mirror "../tlc-mirror"
```

## `scripts/reset_model_version.py` (D35)

```sh
uv run python scripts/reset_model_version.py --to 1 --dry-run
uv run python scripts/reset_model_version.py --to 1
```

With the operator's `gh` it reads the head of `main` and the values file there; when the file
already holds the version it prints `unchanged` and stops. Otherwise it creates the branch
`reset/model-v<N>` from that commit, commits the file with only `model.version` changed
(`mlops_framework.promotion.values.replace_int`, every other byte kept), opens a pull request,
polls the check run `CI result` of the branch head (default limit 1 h), squash-merges and
prints `pull_request`, `merge_commit`, `previous_version`, `new_version`. A failed check stops
it without a merge. No attribution lines go into the commit message or the pull-request text.
`--dry-run` reads the local checkout and prints the commands and the changed line.
