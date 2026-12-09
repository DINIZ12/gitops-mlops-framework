# Issue log — monitoring (drift statistics, reference data, prediction log, performance)

### Evidently's Jensen-Shannon score changes in the last bits from run to run
- Stage: implementation / check against Evidently (`scripts/check_drift_reference.py`)
- Detected: runs of the check on the same samples on 2026-12-08 gave different largest relative differences for the categorical columns: 1.64e-16 (first direct run), 1.22e-16 (run through `ci_local.py --stages drift-reference`) and 1.28e-16 (the two stored runs, `reports/monitoring/drift-reference-check-20261208-run1.json`, `-run2.json`). The numerical scores were bit-identical in every run.
- Cause: Evidently builds the category list as a Python `set` (`stattests/utils.py::get_unique_not_nan_values_list_from_series`), whose order for strings depends on the per-process hash seed, and the Jensen-Shannon sum is then taken in that order. `monitoring/stats.py` sorts the categories, so its own result is the same in every process; Evidently's last bits are not.
- Resolution: none needed in the framework. The check compares with a relative tolerance of 1e-9, many orders of magnitude above the observed differences, and the docs state the observed range.
- Verification: every run passed with 9 of 9 columns compared; the two stored runs are under `reports/monitoring/`.

### Evidently 0.7.23 cannot be installed next to the project's pandas
- Stage: design / drift statistics (decision D14)
- Detected: the import failure with pandas 3.1.1 was recorded in `report_build/m3/research_platform_20261208.md`, section 6 (`ImportError: cannot import name 'infer_dtype_from_object' from 'pandas.core.dtypes.common'`). In this package an environment with `evidently==0.7.23`, `pandas==3.0.6`, `numpy==2.5.4` on Python 3.13 imported Evidently and ran `DataDriftPreset` without error.
- Cause: pandas 3.1.0 removed a private function that Evidently imports at module level (Evidently issue 1974, fix not released).
- Resolution: the statistics are implemented in `monitoring/stats.py` with NumPy and SciPy; Evidently runs only in a separate, hash-pinned environment (`tests/monitoring/evidently-requirements.txt`) in the CI job `drift-reference` and the local stage of the same name.
- Verification: `uv run --isolated --no-project --python 3.13 --with-requirements tests/monitoring/evidently-requirements.txt python scripts/check_drift_reference.py` prints `"status":"pass"`; `uv run python scripts/ci_local.py --stages drift-reference` passes.

### The health test expected an upper-case letter in a Windows error text
- Stage: implementation / tests (`tests/monitoring/test_health.py::test_http_get_json`, P2b)
- Detected: the full offline run failed with `AssertionError: Regex pattern did not match` for `pytest.raises(OSError, match=r"S")`.
- Cause: the test assumed the text of the connection error; on Windows the text of a refused connection differs from the one the test was written against.
- Resolution: the test only requires a non-empty message (`match=r".+"`); the status `unreachable` is tested separately.
- Verification: `uv run pytest -q tests/monitoring/test_health.py` -> `12 passed`.

### The drift rule raises false alarms on unchanged data, mostly on `PULocationID` (PR7A)
- Stage: experiment / monitoring.drift, harness check PR7A (M4, 2026-12-08)
- Detected: `reports/detection-20261208/PR7A.json`: on the held-out halves of the champions' own training months the rule (limit 0.1, same feature drifted in two daily runs in a row, 7-day window) reports significant drift in 130 of 427 runs (30.4 %; per champion 8.1 % to 56.5 %), target at most 5 %. `PULocationID` alone is the persistent feature in 97 of the 130. Its median daily Jensen-Shannon distance on held-out data is 0.088 to 0.104 per champion, at the limit; `DOLocationID` is at 0.077 to 0.085. In every test month the unchanged control is significant at k = 1 and on 23 to 31 of 31 daily runs, so none of the 15 shifted runs is attributable (all have k\* = 1).
- Cause: not confirmed by a separate test. Probable: for a categorical feature with about 260 zones, a 7-day window of about 10,000 to 12,000 requests gives a Jensen-Shannon distance near 0.1 even when the window and the reference come from the same months (sampling noise of many small categories). The configured limit 0.1 sits at that noise level. Not changed: the limit and the rule are design values (report Section 5).
- Resolution: none in the code. The result is reported as measured (target not met). As decided by the owner (D43), PR7A also reports a sensitivity analysis after the fact (limits 0.10 to 0.30, with and without the two zone features), labelled as not the test of record; no variant meets both PR7a targets.
- Verification: the post-processing of the sensitivity analysis reproduces the framework's verdicts on all 1,067 daily runs (0 mismatches, `results.sensitivity_after_the_fact.reproduction_check`).

### The 2025-06 champion fails the performance condition on the unchanged July 2025 (PR7B)
- Stage: experiment / monitoring.performance, harness check PR7B
- Detected: `reports/detection-20261208/PR7B.json`, row 2025-07 control: champion MAE 4.2466 against reference MAE 2.9304 (ratio 1.449, limit 3.2235), so the paired control meets the condition and the S4 detection of 2025-07 is not attributable to S4. The other four controls have ratios 0.924 to 1.082.
- Cause: not investigated (outside this work package); the unchanged data of July 2025 are harder for the model of batch 2025-06 than its validation month June 2025.
- Resolution: none; reported as measured. PR7B still counts 5 of 5 months detected, as the definition (condition at the first check) asks.
- Verification: the repeat of PR7B (`reports/detection-20261208/repeat-pr7b/`) gives the same row.

### No alert rule covered drift alarms
- Stage: check of the report's commitments against the repository, 9 December 2026
- Detected: the report promises (requirement FR13, sub-system requirement SR2.7) that Prometheus alert rules cover drift alarms and that Alertmanager sends them by e-mail. The 11 alert rules under `monitoring/rules/` covered the model API, Airflow, the platform and releases, but none covered drift. The daily drift run already pushed the gauge `mlops_drift_significant` (1 when significant drift was reported, else 0) through the Pushgateway (`src/mlops_framework/monitoring/metrics.py`, `docs/monitoring.md`).
- Cause: the rule was not part of the monitoring package of M3.
- Resolution: new PrometheusRule `drift` (`monitoring/rules/drift.yaml`) with the alert `ModelInputDriftSignificant` (`max(mlops_drift_significant) == 1`, severity `warning`, no `for`), deployed through `monitoring/kustomization.yaml`; promtool tests in `monitoring/tests/drift.test.yaml`; `tests/deploy/test_monitoring.py` expects the new alert; `docs/monitoring.md` and `docs/monitoring-stack.md` describe it. Added after the M3 closed-loop run, so that run has no e-mail of this alert.
- Verification: `uv run pytest -q -m integration tests/deploy/test_monitoring.py::test_promtool_rules` (promtool check and test of all five rule files in the pinned Prometheus image) -> `1 passed`; a copy of the rule with `== 0` instead of `== 1` fails the drift test file; `uv run pytest -q tests/deploy tests/ci` -> `250 passed, 1 deselected`; `uv run ruff check .` and `uv run ruff format --check .` pass; `kubectl kustomize monitoring` renders five PrometheusRules, among them `drift`.
