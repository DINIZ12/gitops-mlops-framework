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
see `docs/dags.md`). The closed-loop run of 8 and 9 December 2026 replayed 2024-01 and 2024-02
through the driver with two retrainings (gate rejection, then a pass); the promotion it started
failed because the checks of its pull request failed, and the promotion of version 2, a rollback
test and a manual-approval test then ran through `replay dag-run`. The reset script ran once and
found version 1 already on `main` (`docs/loop-run.md`).
The pipeline DAGs (`ingestion`, `training`, `monitoring`,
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
On Windows another program can hold an output file open for a moment, so a failed rename is
tried again every 0.1 s for at most 5 s (a warning names the number of tries). When the
driver stops between an answered request and the saving of its progress, a resume sends that
one request again (at most `--trips-per-request` trips, 100 by default); this happened once on
8 December 2026, for a request of 2024-01-22 in `reports/replay/m3-loop-20261208`.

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

## Collecting the evidence

`python -m harness replay collect` saves, read-only, what the cluster holds about a run into the
run's folder, so that the cluster can be destroyed afterwards and every number of the report can
still be traced (`harness/replay/collect.py`).

```sh
uv run python -m harness replay collect --run reports/replay/m3-loop
uv run python -m harness replay collect --run <folder> --since 2026-12-08T00:00:00Z \
  [--env-file deploy/.env] [--object-store URL] [--mlflow URL] [--airflow URL] \
  [--mailpit URL] [--prometheus URL] [--repo OWNER/NAME] [--skip PART ...] [--keep-predictions] [--keep-models]
```

Defaults: the host ports of the kind cluster (`http://127.0.0.1:18333`, `:15000`, `:18081`,
`:18025`, `:19090`), the repository `DINIZ12/gitops-mlops-framework`, the `kubectl` context
`kind-mlops`. `--since` defaults to `started_utc` of the run's `state.json` (else
`summary.json`); a folder without a replay needs `--since`. `--env-file` gives the object-store
keys and the Airflow login; every value of a key that contains `PASSWORD`, `SECRET`, `KEY`,
`TOKEN`, `JWT` or `FERNET`, and the Airflow token, is replaced by `***` in every file written
(after all parts a last pass also cleans files written before the token was known). Credentials
are never written, printed or put into the manifest.

| Part | Read from | Files in `collected-<UTC stamp>/<part>/` |
|---|---|---|
| `monitoring` | bucket `monitoring` (list, get) | `objects/<key>` as stored (drift, performance, decision documents), `index.csv` (key, size, sha256, last modified, redacted) |
| `reference` | bucket `reference` | `objects/<key>` of every `reference_meta.json` (no parquet), `index.csv` of all keys |
| `predictions` | bucket `predictions` | `index.csv` of all objects; `counts.csv` (records per pick-up date of `inputs.pickup_datetime`, model version, traffic class), read from every object; the objects themselves only with `--keep-predictions` |
| `stores` | buckets `raw`, `validated`, `quarantine`, `features`, `tlc-mirror` | `<bucket>.csv` (key, size, last modified, ETag) |
| `mlflow` | MLflow search calls (`prepare_mlflow_client_env()` first; no artefact download) | `runs.json` (every run of every experiment, also deleted ones: id, experiment, status, start, end, params, metrics, tags), `versions.json` (every version of every registered model: run id, times, status, tags, aliases) |
| `models` | MLflow artefacts of the training run of every registered version (download only) | `mlflow/models/index.csv` (version, run id, variant `a`/`b`/`b0`, file, size, sha256, LF-normalised model text hash of a booster, the logged `booster_sha256`, model URI, note; a version without a run id gets one row with that note) and `mlflow/models/v<version>/stage_fit.json` (the run's stage record `stages/fit.json`, which names the logged models of both variants and their `booster_sha256`); with `--keep-models` also `v<version>/a/`, `v<version>/b/` (`booster.txt`, `category_state.json`, `feature_spec.json`: variant (a) is the registered model, variant (b) the logged model of the same run) and `v<version>/b0/b0_table.parquet` |
| `airflow` | Airflow REST API, GET only (the driver's client) | `dag_runs.json` (runs of `ingestion`, `training`, `monitoring`, `promotion` with `run_after` since `--since`: run id, run type, state, logical date, start, end, conf, `triggered_by`, upstream asset events of an asset-triggered run), `task_instances.json` (per run: task id, state, start, end, duration, try number, XCom `return_value` of every successful task) |
| `mail` | Mailpit `/api/v1/messages` and `/api/v1/message/<id>/raw` | `messages.json` (since `--since`, oldest first: id, time, from, to, subject, text body up to 4,000 characters). The raw endpoint does not mark a message as read. |
| `alerts` | Prometheus `query_range` of `ALERTS`, step 30 s | `query_range.json` (answers as returned, in chunks of at most 10,000 points per series), `alerts.csv` (one row per firing series: name, first and last firing sample, samples, labels) |
| `github` | `gh pr list --state all --json ...` (read only) | `pull_requests.json`: pull requests created since `--since` whose head branch starts with `promote/`, `revert/`, `data/pointer-` or `reset/`, and every pull request whose title starts with `Deploy model-api` (`since_match` tells whether it was created since `--since`): number, title, head branch, author, created, merged, closed, state, merge commit, changed files |
| `cluster` | `kubectl --context kind-mlops get ... -o json` | `rollout-model-api`, `analysisruns-serving`, `replicasets-serving`, `hpa-serving`, `applications-argocd`, `pods-all`, `events-serving`, `events-mlops-core` (`.json`), each a fixed projection (below). Kubernetes keeps events for about one hour only. |

**Cluster projections.** Full objects are never stored: annotations (the Airflow chart puts
`checksum/...-secret` hashes there, which the secret scan reports), env values, volumes, args
and Helm values can carry configuration. Kept: for a pod the namespace, name, phase, node,
creation and start time, owners, labels and per container name, image, image id, ready,
restart count, state, requests and limits; for the Rollout the name, labels, generation,
replicas, selector, canary steps, per container name, image, the names of the env variables
and the values of `MODEL_NAME` and `MODEL_VERSION` only, and the whole status; for ReplicaSets,
AnalysisRuns (with their measurements) and the autoscaler the metadata (name, namespace, labels,
creation time, owners), the spec without any annotations, env values (names kept), pod-template
volumes, args, command and volume mounts, and the status; for an Application the name, per
source the repository URL, path, chart, target revision and Helm parameters (name, value), the
sync and health status, the operation state and the history (never `values` or
`valuesObject`); for an event the type, reason, message, count, times, involved object and
source.

`manifest.json`: per part `state` (`ok`, `failed`, `skipped`), `seconds`, `counts`, `files`,
`redacted_objects` and, for a failed part, the redacted `error`; the start and end time, the
options (no secrets), the framework version and source hash, the harness source hash and the git
commit (as the driver records them). The JSON summary also goes to stdout.

Every part is independent: a failed part is recorded and the others still run; files a failed
part wrote before its error (for example the other buckets of `stores`) are kept. Exit code 0
when every part that was not skipped succeeded, 1 when a part failed, 2 for bad options or when
the output folder exists. A new `collected-<stamp>` folder is created for every call; an existing
one is never written into.

**Local-only files.** A booster is about 33 MB and the prediction log of a month several MB, so the
files kept by the two options stay in the local run folder and are not committed:
`collected-*/predictions/objects/` and `collected-*/mlflow/models/v*/a/`, `.../v*/b/`,
`.../v*/b0/`. The indexes, `stage_fit.json` and every other file are small and can be
committed.

**Read-only.** Only S3 list and get calls, MLflow search and artefact download calls, Airflow GET requests (plus the
token login), Mailpit and Prometheus GET requests, `gh pr list` and `kubectl get` are used.

**Trial against the kind cluster (2026-12-08).** `--run reports/replay/collect-trial-20261208
--since 2026-12-08T00:00:00Z`, while other work used the cluster (release drills, DAG runs);
folder `collected-20261208T175359Z`. 20.76 s by the manifest (23.7 s wall time with the start
of Python); every part `ok`: 9 monitoring objects, 2 reference keys (1 meta file), 2,220
prediction objects with 109,698 records (9.99 s, the longest part), 43 store keys, 21 MLflow
runs and 1 version (`champion` = 1), 15 DAG runs with 163 task instances and 69 return values,
30 messages, 23 `ALERTS` series (7 firing), 8 pull requests, 8 cluster snapshots; 1.3 MB in
all. No value of the secret keys of `deploy/.env` occurs in any file written, and gitleaks
(`dir` mode, repository configuration) reports no leak in the folder. Two earlier calls were
discarded and are not kept: the first lacked the aliases (`docs/issues/robustness.md`), and
both stored full pod objects whose annotations the secret scan reported (see the issue log).

## Analysing a run

`python -m harness replay analyse` computes the evaluation of a replay (M4 brief 7) offline from
the run folder (`harness/replay/analyse.py`). Nothing is trained and nothing is tuned; the only
folder written is a new `analysis-<UTC stamp>/` in the run folder.

```sh
uv run python -m harness replay analyse --run reports/replay/m3-loop-20261208 \
  --data-dir "<main checkout>/data" [--collected <run>/collected-<stamp>]
```

Inputs: the driver's `state.json` and `records.json` (and `summary.json`); the newest
`collected-*` folder (or `--collected`), which must have been taken with `--keep-predictions`
and `--keep-models` (else exit 2); the stored data of the main checkout (`--data-dir`, the same
meaning as the harness option). Exit code 0, 1 when a month or a version could not be used (the
reason is in `manifest.json` and on stderr), 2 for missing or inconsistent inputs.

| Item | Definition in the code |
|---|---|
| Replayed months | months of `plan.months` whose step `<month>/ingest` is in `done`; the others are cut off, listed, and left out of every statistic (also of PR4, PR5, PR6, PR11, PR12 and the events; PR12, and the runs that the driver did not record in PR5, PR6 and PR11, end at the end of the step `<last replayed month>/ingest`) |
| Labels | unchanged month: the stored feature table, used only if `features_meta.json` names the sha256 of the stored raw file and the md5 of that file equals the cluster's ETag in `stores/raw.csv` (a multipart ETag is recorded as not comparable). Scenario month (`plan.scenario_month`): the shifted file in `<run>/files/` (sha256 checked against `records.json`), validated and turned into a feature table with the framework's `validate_month` and `features_month` in a temporary store |
| Evaluation rows | the label rows that `monitoring.performance.online_error` pairs with a live record of the kept prediction log of the month (`read_prediction_log`, pick-up dates of the month); the pairing is repeated with the same functions to keep row numbers and checked against `online_error` (count and MAE) |
| `E` | `online_error(...)["mae"]`: MAE of the served (clipped) predictions |
| `E_B`, `E_b` | B0 and variant (b) of the training run of the version that served each row, clipped to the serving range of `configs/serving.yaml`; empty for a month in which a serving version could not be used |
| `E_0` | variant (a) of registered version 1 (L0), clipped; its logged `val_mae` must be 2.668716115371728 |
| Report value | `online.mae` of the collected performance report of the month; `report_difference = E - report value` |
| Effect sizes | `rho_B = 1 - sum E / sum E_B`, `rho_L = 1 - sum E / sum E_0` over the months with both values |
| Tests | `scipy.stats.wilcoxon(x, y, alternative="less", zero_method="wilcox", method="auto")` for `E_b < E_B`, `E < E_b`, `E < E_0`; recorded: pairs, zero differences, pairs with a non-zero difference (`nonzero_pairs`), statistic, p, the method SciPy chose (its rule for `auto`), SciPy version. Holm adjustment written out (`holm`), family-wise level 0.05; fewer than 6 pairs with a non-zero difference (the test drops zero differences): computed and marked "cannot reach significance"; no non-zero difference: not computable (p empty, not counted by Holm) |

**Models.** The models are the ones the cluster trained, from `collected-*/mlflow/models/`. A
version is used only if (i) the LF-normalised text hash (`common.lineage.model_text_sha256`)
of the collected booster equals the `booster_sha256` of the run's `stages/fit.json`, for
variant (a) and (b), and (ii) variant (a), variant (b) and B0, scored on the validation month of
their training with the labels defined above, give the logged `val_mae`,
`variant_b_val_mae` and `b0_val_mae` (`training.pipeline.evaluate_predictions`). Exact equality
is the primary result (`reproduction: "exact"`). The models are trained in the Linux container
and scored on the Windows host, so a version whose scored and logged values differ by a
relative difference of at most 1e-12 (`REPRODUCTION_REL_TOL`, decision of 9 December 2026) is
still used and recorded as `reproduction: "within_tolerance"`, with both floats, the
difference and the relative difference per model (`val_mae_a`, `val_mae_b`, `val_mae_b0`); the
hash check (i) stays exact. A larger difference stops the version. `manifest.json`
(`serving_fit_reproduction`), `analysis.md` and the command's output give the counts of
`exact`, `within_tolerance` and `not_used`. B0 is
the run's `b0/b0_table.parquet`; without it, B0 is fitted again with `fit_baseline` on the
window's feature tables (a group median). A version that fails is not used, and the message is
in `manifest.json` (`serving_fits`). A copy registered by the fault drills (tag
`harness_fault`) is never used.

**Requirements** (`requirements.json`, every value behind each figure):

- PR4: per replayed ingestion run, the first `training` run of the same batch (`resolve_batch`
  result, else `conf.batch`, else the month of the upstream asset event) that started after it;
  minutes from the start of the ingestion run to the end of `register_challenger` when its result
  holds a `registered_version`, else to the end of `quality_gate` (after a gate rejection both
  tasks succeed and `register_challenger` returns `registered_version: null`). Target 30 minutes.
  The analysis sets no verdict rule beyond this; each value also carries the facts for one:
  `ingestion_end`, `ingestion_seconds`; `direct_training` (that first training run: run id,
  `run_type`, `triggered_by`, `trigger`, start, end, seconds, `decision` `retrain` or `skip`
  with its reasons, `outcome` `registered`, `gate_verdict`, `skipped` or `no_gate_verdict`, the
  task and time of the outcome, the gate verdict, the registered version); `deferred_training`
  (same fields) when the first run did not decide `retrain` and a later training run of the
  batch did, before the next ingestion run of the month (for example a run that the
  `monitoring` DAG started on drift days later); `deferred_sum_seconds` and
  `deferred_sum_minutes` (the ingestion run's duration plus the deferred training run's
  duration); `path` (`direct`, `deferred`, `skipped`, `not_trained`), counted in `paths`.
- PR5: per `promotion` run whose `finalize` succeeded, minutes from `merged_at` of the
  `wait_merge` result (else the merge time of the pull request in `github/pull_requests.json`)
  to the end of `wait_rollout`. Target 30 minutes.
- PR6: per `promotion` run whose `revert` succeeded, two values. `abort_to_stable_seconds`
  (compared with the target of 300 s): from the last `RolloutAborted` event of the Rollout
  (`cluster/events-serving.json`, `firstTimestamp`) between the start of `wait_rollout` and 60 s
  after the abort it observed, to the last `SuccessfulDelete` event ("Deleted pod") of the
  canary ReplicaSet after it; the canary is the ReplicaSet of the Rollout in
  `cluster/replicasets-serving.json` whose label `mlops-framework/model-version` is the promoted
  version and whose `status.replicas` is 0. Timestamps have one-second resolution; Kubernetes
  keeps events for about one hour, so the collector must run within that hour; an event that
  Kubernetes combined (`count` > 1) is not used. When the data do not give both times the field
  is empty and `abort_to_stable_reason` says why. `git_revert_seconds`: the duration of the task
  `revert` (revert pull request opened, merged and rolled out); this is not the automatic
  rollback. Checked on the collector trial of 2026-12-08 (three aborted canaries of the release
  drills, not a replay): 11, 10 and 10 s.
- PR11: collected runs of `ingestion`, `training`, `monitoring`, `promotion` by DAG and state.
  Success, or a designed failure (an `ingestion` run whose only failed task is
  `quarantine_and_alert`; a `promotion` run whose `wait_rollout` succeeded with result `aborted`
  and whose `revert` succeeded), counts as finished without manual help. Every other failed run
  is a real fault and is listed with its failed tasks, among them a failed or timed-out
  `wait_rollout` followed by `revert`, and a promotion pull request not merged because its checks
  failed (`not_merged` failed; reason `not_merged: checks_failed` from the `wait_merge` result).
  Runs not final are listed apart. Manual interventions: `stopped` and `interrupted` entries of the driver's
  timeline and every resume. Target at least 95 %.
- Runs counted in PR5, PR6 and PR11 (`RunScope`): a run of the driver's record
  (`records.json`; also the run the driver had started for its current step, `state.pending`)
  counts when the month of its step is replayed; otherwise it is left out with the reason
  `month cut off`. A run that the driver did not record (started by hand, or by an event the
  driver did not wait for) is left out with the reason `outside the time window` when it
  started (else was due or queued) before the start of the replay or after its end (the end of
  the step `<last replayed month>/ingest` when months are cut off, as for PR12); inside the
  window it counts as before, with `in_driver_record: false` and the reason
  `not in the driver's record`. Added to `requirements.json`: `time_window`, `excluded_runs`
  (run, DAG, month, state, times, `triggered_by`, reason) and `excluded_counts` in PR5, PR6 and
  PR11; in PR11 also `not_in_driver_record` (run ids, final runs, runs without manual help) and
  `driver_record_only` (final runs, runs without manual help, share, met).
- PR12: MLflow runs with tag `role=challenger` (training) or `monitoring` = `drift` or
  `performance`, started between the start and the end of the replay; share with
  `cost_cpu_time_s`, `cost_peak_rss_mb` and `cost_energy_kwh`, sums of CPU time and energy.
  Target 100 %.

**Repeated trips in the log.** A resumed driver can send a request twice. Per month,
`monthly.csv` gives `log_records_repeated_key` (live records whose trip key, the join key of
`monitoring.performance`, occurs more than once in the log), `label_rows_repeated_key` (label
rows with such a key), `log_records_beyond_labels` (records left over when each label row is
paired once), and the framework's `unmatched_log` and `excluded_keys`. `E` is exactly
`online_error`: it pairs the n-th log record of a key (log order `ts`, `request_id`,
`trip_index`) with the n-th label row of that key, so a trip sent twice is paired once (first
record) and the repeat is counted in `unmatched_log`; it does not enter `E`, so no second MAE
is needed. `analysis.md` states this.

**Outputs.** `monthly.csv` (rows, versions that served, `E`, `E_B`, `E_b`, `E_0`, report
value and difference, the repeated-trip counts, trainings, promotions, rollbacks), `tests.json`, `events.csv` (decisions,
trainings, gate verdicts with the failing conditions, registered challengers, promotions,
rollbacks, the serving version by date), `requirements.json`, `slices.csv`, `analysis.md`
(definitions and tables, no interpretation) and `manifest.json` (inputs with sha256, label
checks, model checks, git commit and source hashes).

**Slices.** Per replayed month, on the evaluation rows, the MAE per pick-up borough and per hour
band of the loop (served predictions, `E`) and of L0 (`E_0`), with the framework's slice
definitions, minimum count and function (`training.evaluation.evaluate` through
`training.pipeline.evaluate_predictions`, `configs/training.yaml` `evaluation.slices` and
`min_slice_size`), the same as the training evaluation and the gate use. `slices.csv`: month,
series (`loop`, `l0`), slice kind, slice value, rows, MAE, eligible. These are online slices
computed by the analysis, not values of the stored performance reports (which hold no slices);
`analysis.md` says so.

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
