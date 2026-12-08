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
