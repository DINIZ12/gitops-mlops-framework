# Monitoring (Sub-system 2: drift, performance, reference data)

The component `mlops_framework.monitoring` computes the monitoring inputs of the retraining
rule (report Section 5, Eqs. 9, 10 and 12; M3 brief sections 2 and 3): the reference data of a
model version, the daily input drift against the champion's reference data, and the monthly
performance of the champion, with the online error of the served predictions. It does not
trigger training and has no Airflow DAG; a later work package calls these commands from DAG
pods and reads their reports.

Configuration: `configs/monitoring.yaml` (frozen Pydantic models with `extra="forbid"`,
`common/config.py::MonitoringConfig`). Every monitored feature must be a model input of
variant (a), and its kind must match `features/columns.py` (categorical = in
`CATEGORICAL_FEATURES`); the loader refuses anything else. `MLOPS_PUSHGATEWAY_URL` overrides
`pushgateway.url` (`EnvOverrides`).

| Key | Value | Meaning |
|---|---|---|
| `drift.window_days` | 7 | window of day d = pick-up dates in [d - 7 days, d) |
| `drift.threshold` | 0.1 | a feature is drifted when its score >= 0.1 |
| `drift.persistence_days` | 2 | significant drift = the same feature drifted in 2 daily runs in a row (runs with status `ok` against the same champion) |
| `drift.min_window_rows` | 1000 | fewer live requests -> status `insufficient_data`, nothing counts as drifted |
| `drift.features` | 5 categorical, 3 numerical | `PULocationID`, `DOLocationID`, `RatecodeID`, `trip_type`, `VendorID`; `trip_distance`, `pickup_hour`, `passenger_count` |
| `performance.margin` | 0.10 | kappa of Eq. (12) |
| `prediction_log.prefix` | `green` | first key segment of the prediction log |
| `tracking.experiment_name` | `nyc-green-duration-monitoring` | MLflow experiment of the monitoring runs |
| `pushgateway.url` | `null` | no push unless `MLOPS_PUSHGATEWAY_URL` is set |

## Commands

Each prints one JSON document on stdout (logs on stderr). `drift` and `performance` take
`--no-energy` (skip the CodeCarbon estimate, as in training) and `--output <file>`.

```sh
uv run mlops monitoring publish-reference --version 1
uv run mlops monitoring drift --date 2024-02-08
uv run mlops monitoring performance --month 2024-01
```

They need the MLflow server (champion lookup, runs) and the data store of
`configs/base.yaml` with the `MLOPS_*` overrides. Two new `DataStore` stages exist:
`predictions` (written by the model API) and `monitoring` (written here); on S3 each is a bucket
of the same name. Creating these buckets in Compose and in the cluster is not part of this
component.

### `publish-reference --version N`

Reads the registered version (run id, lineage tag `train_window`), loads the feature tables of
those months from the stage `features`, keeps the monitored columns (the feature table already
holds the model-input representation) and writes to the stage `reference`:

- `nyc-green-duration/v<N>/reference.parquet`: every row of the window, months in order,
  table order kept, columns in configuration order;
- `nyc-green-duration/v<N>/reference_meta.json`: `model`, `version`, `run_id`, `train_window`,
  `months`, `rows`, `columns` (name, kind, dtype), `feature_set_version` (from the months'
  `features_meta.json`), `content_sha256` (SHA-256 of the Parquet bytes), `source_tables`
  (SHA-256 of each feature table), `created` (UTC).

stdout: `model, version, months, rows, columns, key, meta_key, content_sha256, written`.

Idempotence: the Parquet bytes are produced in memory with fixed writer settings (pyarrow, no
index, snappy); pyarrow writes no time into the file, so the same input gives the same bytes and
the same `content_sha256`. When the stored file and meta already carry this hash, nothing is
written (`written: false`) and the meta keeps its `created` time. Decision D20 says the
reference data are written at promotion and by `bootstrap-champion` for version 1; this
component provides the command, the calls from promotion and bootstrap belong to those packages.

### `drift --date D`

1. Champion: the version holding `@champion` at run time (`no_champion` if none).
2. Reference: `reference/nyc-green-duration/v<champion>/` (`no_reference` if missing).
3. Window: the prediction-log partitions `green/dt=<day>/` for the 7 days before D. The
   partition date is the pick-up date as sent by the client. Warm-up records are left out;
   duplicate records are dropped (see "Prediction log").
4. The logged inputs go through `build_serving_frame` (the serving code path; the zone tables
   ship with the package, as in the API image).
5. Per feature: score with the statistic of its kind, `drifted = score >= 0.1` (only with status
   `ok`). `persistent` = drifted now and drifted in the stored reports of the previous
   `persistence_days - 1` days. A previous day's report counts only when its status is `ok`
   and it was computed for the same champion version as today (compared as text); otherwise
   that day counts as "not drifted", so after a champion change the first day against the new
   reference is a first reading and significant drift needs a second day. Each entry of
   `previous_reports` says whether the day counts (`counts`) and, when not, why (`reason`:
   `missing`, the day's status such as `insufficient_data` or `no_reference` (`unknown` when
   the report has none), or `other_champion`). `drifted_previous_days` lists only the days
   that count.
   `significant_drift` = at least one persistent feature.
6. Status `insufficient_data` when the window has fewer than 1,000 live requests: the scores are
   still computed when both samples are non-empty, but no feature counts as drifted.

Report: stage `monitoring`, key `drift/dt=<D>/report.json` (a re-run overwrites it). Fields:
`date`, `generated_at`, `window` {`start`, `end`, `rows` (live records), `warmup_rows_excluded`,
`objects`, `unparsed_records`, `unreadable_objects`, `duplicates_dropped`}, `champion_version`,
`reference` {`key`, `rows`, `months`}, `parameters`, `features` [{`name`, `kind`, `statistic`,
`score`, `threshold`, `drifted`, `drifted_previous_days` (dates), `persistent`, `n_reference`,
`n_current` (usable values after missing values are dropped), `error`}], `drifted_features`,
`persistent_features`, `significant_drift`, `status`, `previous_reports` [{`date`, `found`,
`counts`, `reason`}],
plus `tracking` {`experiment`, `run_id`}, `cost` and `pushgateway` {`pushed`, `job`, `reason`}.
A feature whose window has no usable value (for example `passenger_count` when no request
carried it) gets `score: null`, `drifted: false` and the reason in `error`.

### `performance --month M`

- Champion version h with its tags `reference_mae` and `reference_validation_month` (set when
  the version becomes champion). A champion without `reference_mae` is an error.
- `no_labels` when the feature table of M does not exist (nothing else is computed).
- Offline: `champion_mae` = MAE of version h on the feature table of M through
  `training/offline.py::evaluate_version` (the `training evaluate` code path), `rows` its row
  count, `ratio = champion_mae / reference_mae`,
  `performance_condition = champion_mae > (1 + margin) * reference_mae` (strictly greater).
- Online (M3 brief 3.5): live log records of the partitions of M joined to the rows of the
  feature table. Key: `pickup_datetime` (New York local time, parsed as serving parses it),
  `PULocationID`, `DOLocationID`, `trip_distance`, `VendorID`, `passenger_count`, `RatecodeID`,
  `trip_type`, all in model-input representation; missing values compare equal. Within a key,
  log records ordered by `ts`, `request_id`, `trip_index` (numeric) pair with label rows in
  table order. A key with more than one pair whose paired log records come from more than one
  model version is left out: `excluded_keys`, and its log records in `excluded_records` (its
  label rows are not counted as unmatched). `matched + unmatched_log + excluded_records` equals
  the live records. `mae` is the MAE of the served (clipped) `prediction`, overall and in
  `per_version` {version: {`mae`, `matched`}}.
- `no_predictions` when the month has no live record; the offline part is still computed.

Report: stage `monitoring`, key `performance/<M>/report.json`. Fields: `month`, `generated_at`,
`champion_version`, `reference_mae`, `reference_validation_month`, `champion_mae`, `ratio`,
`margin`, `performance_condition`, `rows`, `online` {`mae`, `per_version`, `matched`,
`unmatched_log`, `unmatched_labels`, `excluded_keys`, `excluded_records`}, `prediction_log`
(read counts, including `duplicates_dropped`), `status`, plus `tracking`, `cost`, `pushgateway`.

`monitoring.runs.performance_for_month(month)` returns the stored report when it was computed
for the current champion version and its status is neither `no_champion` nor `no_labels`
(`reused: true`); otherwise it runs `performance` and stores the new report (`reused: false`).
The retraining decision (`mlops training decide`) does not call it: it only reads the stored
reports (D30 point 5). `mlops monitoring plan` uses the same reuse rule to choose the month.

### `plan --date D`

Tells a monitoring DAG run what to do on day D (M3 brief D30 points 3 and 4). It only reads:
no MLflow run or experiment is created, nothing is written, no metric is pushed. Fields:

- `date`, `champion_version` (the version holding `@champion`, or `null`);
- `newest_batch`: the newest month with a feature table (`features/green/<YYYY-MM>/features.parquet`),
  or `null`;
- `performance_month`: `newest_batch` when no stored performance report of that month is
  reusable for the current champion (the rule of `performance_for_month`: same champion
  version, status not `no_champion` or `no_labels`); otherwise `null`. Without a champion no
  report is reusable, so it is `newest_batch` (a performance run then records `no_champion`);
- `drift_report_exists`: whether `drift/dt=<D>/report.json` is already stored.

The retraining decision that reads these reports is `mlops training decide`
(`docs/training.md`).

### `health`

The service check of the monitoring DAG (task `service_health`, brief 3.8). It reads `/ready`
and `/version` of the model API at `health.model_api_url` of `configs/monitoring.yaml` (in the
cluster `http://model-api.serving.svc.cluster.local:8000`; the environment variable
`MLOPS_MODEL_API_URL` overrides it, with the same `http(s)://` check), waits at most
`health.timeout_seconds` (5 s) per request, and compares the served version with the version
holding `@champion`. `status` is the first that applies of `unreachable` (no answer),
`not_ready` (`/ready` not 200), `no_champion`, `version_mismatch`, `ok`. Other fields: `ready`,
`served_version`, `champion_version`, `model_api_url`, `ready_http_status`,
`version_http_status`, `error`, `checked_at`, `pushgateway`, `warnings`. It pushes the gauges
`mlops_service_ready`, `mlops_service_health_ok`, `mlops_service_health_status{status}`,
`mlops_service_served_version`, `mlops_service_champion_version` and
`mlops_service_health_last_run_timestamp_seconds` as job `mlops_monitoring_health`; a failed push
becomes a warning. The command exits 0 for every status (non-zero only when the configuration or the registry cannot be read),
so an unhealthy service is a result that the DAG records, not a failed task.

## Prediction log

Layout (M3 brief 3.2, written by the API):
`predictions/green/dt=<pick-up date>/model_version=<v>/<writer>-<UTC stamp>-<seq>.jsonl.gz`,
gzip JSON lines. `monitoring/predictions.py::read_prediction_log` lists the partitions of a date
range and returns the live records with the counts `objects`, `records`, `live_records`,
`warmup_records_excluded`, `unparsed_records`, `unreadable_objects`, `duplicates_dropped`.

- `traffic_class == "warmup"` (any case) is left out; a record without the field is live.
- A line that is not a JSON object with an `inputs` object (with `pickup_datetime`), a numeric
  `prediction` and a `model_version` is unparsed; an object that is not gzip is unreadable.
- The log is written at least once: after an upload with an unclear outcome the same batch can
  be stored under two keys. Records with the same (`writer_id`, `request_id`, `trip_index`), or
  (`request_id`, `trip_index`) without `writer_id`, are kept once (the first in key order).

## Metrics and tracking

Pushgateway (only when a URL is configured; a failed push is logged and reported as
`pushed: false` with the reason, the command does not fail). All gauges, no other labels:

| Job | Gauges |
|---|---|
| `mlops_monitoring_drift` | `mlops_drift_score{feature}`, `mlops_drift_feature_drifted{feature}`, `mlops_drift_significant`, `mlops_drift_window_rows`, `mlops_drift_last_run_timestamp_seconds` |
| `mlops_monitoring_performance` | `mlops_performance_champion_mae`, `mlops_performance_reference_mae`, `mlops_performance_ratio`, `mlops_performance_condition`, `mlops_online_mae`, `mlops_online_matched_rows`, `mlops_performance_last_run_timestamp_seconds` |

A gauge without a value (no score, no online MAE) is not pushed. A push replaces every metric of
its job on the gateway.

Alert (requirement FR13): `ModelInputDriftSignificant` (`monitoring/rules/drift.yaml`, severity
`warning`, no `for`) fires while `max(mlops_drift_significant) == 1`, that is while the last
daily drift run reported significant drift (the same feature drifted, score >= 0.1, in 2 daily
runs in a row against the champion's reference data). The drifted features are in
`mlops_drift_feature_drifted` and in the run's report. The Pushgateway keeps the last pushed
value, so the alert stays until a later daily run reports no significant drift; Alertmanager
e-mails it like every other alert (`docs/monitoring-stack.md`). The rule was added on
9 December 2026, after the M3 closed-loop run, so that run has no e-mail of this alert.

MLflow: every drift and performance run is a run in `nyc-green-duration-monitoring`
(`drift-<date>`, `performance-<month>`), with tags `monitoring`, `status`, `champion_version`
and the date or month; metrics (scores and flags per feature, window rows; MAEs, ratio,
condition and join counts) and the cost of the computation measured with
`training/cost.py::CostTracker` (`cost_wall_time_s`, `cost_cpu_time_s`, `cost_peak_rss_mb`,
`cost_process_peak_rss_mb`, and `cost_energy_kwh` unless `--no-energy`; requirement PR12);
artefacts `drift/report.json` or `performance/report.json` and `cost/cost_report.json`.

## Statistics and the check against Evidently

`monitoring/stats.py` implements the two statistics with NumPy and SciPy only, as Evidently
0.7.23 computes them (decision D14):

- numerical, `wasserstein_distance_normed`: `scipy.stats.wasserstein_distance(ref, cur) /
  max(np.std(ref), 0.001)` (Evidently `legacy/calculations/stattests/wasserstein_distance_norm.py::_wasserstein_distance_norm`);
- categorical, `jensen_shannon_distance`: shares `count / n` over the union of the categories of
  both samples, 0 for a category missing on one side, no smoothing, then
  `scipy.spatial.distance.jensenshannon(p, q)` with the natural logarithm (Evidently
  `stattests/jensenshannon.py::_jensenshannon` with `stattests/utils.py::get_binned_data`,
  `feel_zeroes=False`);
- both: missing values and +-inf are dropped on each side first (Evidently
  `legacy/calculations/data_drift.py::get_one_column_drift`); an empty side is an error.

Evidently is not a dependency: 0.7.23 (the newest release on 2026-12-08) fails to import with
pandas 3.1.1, the version in `uv.lock` (`ImportError: cannot import name
'infer_dtype_from_object'`, Evidently issue 1974; research note
`report_build/m3/research_platform_20261208.md`, section 6), and it would bring a large
dependency tree into the training image. Instead CI runs `scripts/check_drift_reference.py` in a
separate environment pinned with hashes (`tests/monitoring/evidently-requirements.txt`, from
`evidently==0.7.23`, `pandas==3.0.6`, `numpy==2.5.4` with `uv pip compile --generate-hashes
--universal --python-version 3.13`). The script loads `stats.py` by file path, builds fixed
seeded samples (seed 20261208, 5,000 reference and 2,000 current rows, so Evidently uses its
methods for a reference of more than 1,000 rows), runs `Report([DataDriftPreset()])` with
explicit column kinds and default methods, and fails unless every score agrees within a relative
1e-9 and Evidently chose the same statistic. Samples: numerical without shift, with a shift,
with missing values and +-inf, integer hours, a constant reference (norm at 0.001); categorical
without shift, with a shift, with categories on one side only, with missing values and an
`unknown` category.

Result on 2026-12-08 (Windows, Python 3.13.15, evidently 0.7.23, pandas 3.0.6, numpy 2.5.4,
scipy 1.18.1; raw output `reports/monitoring/drift-reference-check-20261208-run1.json` and
`-run2.json`): 9 of 9 columns agree, status `pass`; the numerical scores are bit-identical, the
largest relative difference of a categorical score is 1.28e-16 in both stored runs. The
difference comes from the order in which the categories are summed and varies between processes
(see `docs/issues/monitoring.md`).

Limit: Evidently's automatic choice switches a numerical column with five or fewer distinct
values (reference and current together) to Jensen-Shannon. The framework always uses the
statistic of the configured kind, so for such a column (possible for `passenger_count`, whose
valid values are 1-6) its score is not the one Evidently's default would report.
