# Issue log — foundation (repository scaffold and `mlops_framework.common`)

### Nullable int64 code columns of the 2025/2026 files arrive in pandas as float64
- Stage: data / common.schema
- Detected: on `green_tripdata_2025-07.parquet` the Arrow schema shows `RatecodeID`, `passenger_count`, `payment_type`, `trip_type` as `int64`, but `pd.read_parquet(...)` returns them as `float64`; the schema notes of `enforce_schema` list `RatecodeID: float64 -> Int64` for both 2023-01 and 2025-07.
- Cause: PyArrow's default Arrow-to-pandas conversion turns an integer column that contains nulls into `float64` (the joint missing block puts nulls in these columns). The "physical" type drift of brief 4.2 is therefore only partly visible to pandas code, and a frame read with `dtype_backend="pyarrow"` or built in memory shows yet other dtypes (`int64[pyarrow]`, nullable `Int64`).
- Resolution: `enforce_schema` accepts every integer dtype (numpy, nullable, Arrow) and float dtypes whose non-null values are integral and within range, and casts them to nullable `Int64`/`Int32`, recording a `coerced` note; non-integral values are an `incompatible_type` failure. `tests/synth.py` produces nullable `Int64` for the 2025/2026 eras and `write_raw_parquet` writes the exact Arrow schema of each era, so tests cover both the in-memory and the read-back path.
- Verification: `uv run pytest -q tests/common/test_schema.py` (all eras, from memory, from physical Parquet and with `dtype_backend="pyarrow"`) passes; `uv run pytest -q -m integration` with `TLC_MIRROR` set passes on 2023-01, 2025-07 and 2026-08.

### `ehail_fee` of the 2023 files is the Arrow null type and reads as an all-None object column
- Stage: data / common.schema
- Detected: `pq.read_schema` of `green_tripdata_2023-01.parquet` shows `ehail_fee: null`; `pd.read_parquet` returns it as dtype `object` (all `None`), while the 2025/2026 files store it as `double`.
- Cause: the column is entirely null in 2023, so the producer wrote it with the Arrow `null` type.
- Resolution: in `enforce_schema` any column that is entirely null is accepted whatever its dtype and cast to its canonical dtype (`ehail_fee` -> `float64`) with a `coerced` note (`object -> float64`).
- Verification: `test_notes_for_2023_era` and `test_all_null_column_of_any_type_is_accepted` pass; the integration test on 2023-01 asserts every column has its canonical dtype.

### Optional `ehail_fee` would raise a contract warning on every 2023 reference batch
- Stage: data / configs.data_contract
- Detected: running `enforce_schema` on 2023-01 lists `ehail_fee` as an `optional_column` note. Brief 5.2 says "unknown / new optional column present -> warn", which, applied to all optional columns, would put every reference month into `warn`.
- Cause: `ehail_fee` is optional because it is all-null, not because it is new; only `cbd_congestion_fee` (2025) and `request_source` (2026) are new relative to the 2023 reference (report Table 16 names exactly these two).
- Resolution: the contract has a separate list `columns.new_optional: [cbd_congestion_fee, request_source]` (validated as a subset of `optional`). The validation component warns on presence of `new_optional` columns and on any `unknown_column` note, not on `ehail_fee`.
- Verification: `test_contract_matches_schema_and_rules` asserts `new_optional == {cbd_congestion_fee, request_source}`; the integration test asserts the optional-column notes of each real month.

### Ruff 0.17 rejects `dtype == object` comparisons and no longer knows rule PD901
- Stage: implementation / tooling
- Detected: `uv run ruff check .` reported `E721 Use is and is not for type comparisons` on three `dtype == object` / `dtype != object` checks in `common/schema.py`, and warned `The following rules have been removed and ignoring them has no effect: PD901`.
- Cause: E721 treats a comparison with the builtin `object` as a type comparison; PD901 was removed from ruff before 0.17.4 (the version resolved in `uv.lock`).
- Resolution: replaced the comparisons with `pandas.api.types.is_object_dtype` inside one helper `_is_text`; removed PD901 from the ignore list in `pyproject.toml`.
- Verification: `uv run ruff check .` -> "All checks passed!"; `uv run pytest -q` -> 130 passed.

### `DataStore._write` removed the existing object before the rename
- Stage: implementation / common.storage
- Detected: independent review. Writing an object again with `fs.mv` raising `PermissionError` ("[WinError 32] file is being used by another process") left no object at all (`object still exists after the failed write: False`), although `write_bytes` was documented as atomic.
- Cause: on local and in-memory file systems `_write` did `fs.rm(path)` and then `fs.mv(tmp, path)`, so a failed or interrupted rename lost both the old and the new content.
- Resolution: on the local file system the temporary file replaces the object with `os.replace` (atomic; the old object stays when the replace fails, and the temporary file is removed). Remove-then-move is kept only for fsspec's in-memory file system (tests), which has no atomic replace. S3 writes are unchanged.
- Verification: `tests/common/test_storage.py::test_local_overwrite_never_removes_the_old_object_first` and `::test_failed_local_replace_keeps_the_old_object` fail on the old code and pass now.
