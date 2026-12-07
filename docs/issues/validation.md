# Issue log — validation (data contract, FR2)

### Pandera reports a wrong dtype of a string column as one failure per row
- Stage: implementation / validation.contract
- Detected: `test_optional_columns_are_checked_when_present` (a float `request_source` column in a canonical frame) failed with `assert [] == ['request_source']`: the dtype failure was not reported. Printing `SchemaErrors.failure_cases` showed one failure case per row, each with a row `index`, for the dtype check of the `str` column.
- Cause: the first version of `_summarise` treated every failure case with a non-null `index` as a row-level domain-rule violation and every failure case without one as a schema-level failure. Pandera 0.34 reports the dtype check of a pandas string column element-wise (with row indices), so the failure was counted under a rule name that the report does not list and was silently lost.
- Resolution: a failure case counts as a domain rule only if its (column, check number) maps to one of the rules built for that column (or to `not_nullable` on a non-nullable column). Every other failure, whether or not it carries a row index, is a schema failure that fails the `contract_schema` check, with the number of failing rows and up to three example values.
- Verification: `uv run pytest -q tests/validation` -> 62 passed (including the `request_source` and `float32 trip_distance` dtype cases).

### Pandera's built-in checks ignore the `name` argument
- Stage: implementation / validation.contract
- Detected: `pa.Check.in_range(1, 5, name="a_range")` still showed `in_range(1, 5)` in the `check` column of `failure_cases`, so failures could not be matched to rule names by check name.
- Cause: in pandera 0.34 the built-in check factories set their own name, and `failure_cases` shows that name.
- Resolution: the rule for each failure is found from the column and the check's position (`check_number`) in the list that `build_contract_schema` builds for that column (`_rule_checks`). The not-null rule is found from Pandera's fixed `not_nullable` check name.
- Verification: `test_row_level_failures_are_counted_lazily` passes: it asserts exact per-rule counts on five columns that break different rules.

### Log lines mixed into the CLI table in CliRunner output
- Stage: implementation / validation.cli
- Detected: `test_run_range_exits_non_zero_when_a_batch_fails` failed because `result.output.splitlines()[1]` was `... INFO mlops_framework.validation.pipeline: validated 2024-03: pass -> validated ...` and not the table row.
- Cause: the root `mlops` callback configures logging to stderr, and the installed Click test runner's `result.output` contains stdout and stderr interleaved.
- Resolution: the tests read the table from `result.stdout`. The command still prints the table on stdout and logs on stderr.
- Verification: `uv run pytest -q tests/validation/test_cli.py` passes.

### Real months from 2025-07 on also warn on trip_type_missing, not only on the joint block
- Stage: data / validation
- Detected: the real run of all 44 mirror months (`validate_month` per month) shows `trip_type_missing` in warn for exactly the months where `joint_missing` warns (2025-07 .. 2026-08). For example, 2026-08 has joint 15.52 % and trip_type_missing 15.52 %, and 2025-07 has 10.76 % for both.
- Cause: in the real files `trip_type` is null in the same records as the joint missing block (the trip_type share is at most 0.02 percentage points above the joint share in every month). The two checks therefore cross the 10 % warn limit together. The contract gives `trip_type_missing` its own limits (brief 5.2), so this is the expected behaviour of the contract and not a defect. The expectation "months from mid-2025 warn on the joint missing block" just does not mention it.
- Resolution: no change to the limits. The double warning is reported as observed, and the integration test asserts the observed joint-warn months.
- Verification: `TLC_MIRROR=... uv run pytest -q -m integration tests/validation/test_real_months.py` passes. The per-month table is in the final report.

### A batch with missing distances or zone ids could never fail the contract
- Stage: implementation / common.stats, configs/data_contract.yaml
- Detected: independent review. Synthetic 25,000-row batches with 40 % and 100 % null `trip_distance`, an all-null text `trip_distance` column, and 100 % null `PULocationID` all ended with `status=warn` (only `domain.<column>.not_null` warned) and were routed to `validated`; the 100 % case gave a feature table with 0 rows.
- Cause: `negative_distance_or_null_timestamp` counted only negative distances and missing timestamps, no other share check counted a missing distance or zone id, and the not-null domain rules have only a warn limit.
- Resolution: the check `negative_distance_or_null_timestamp` (fail above 0.1 %) also counts a record whose `trip_distance`, `PULocationID` or `DOLocationID` is missing. The check id and the number of checks in a report are unchanged; the profile label now reads "Negative or missing distance, missing zone id or missing timestamp". `contract_version` is `1.1.0`, with a change note in the header of `configs/data_contract.yaml`. The count is computed in `common/stats.py`, the single source shared by profiling and validation. The expected verdicts of harness check R7 do not change (see `docs/robustness.md`).
- Verification: `tests/validation/test_evaluate.py::test_missing_core_fields_are_rejected` (30 % and 100 % missing distance, 0.2 % missing pick-up or drop-off zone: all `fail`), `test_missing_distance_below_the_limit_is_not_rejected` and `tests/common/test_stats.py::test_missing_distance_or_zone_counts_as_a_core_field_failure` fail on the old code and pass now.

### `mlops validation run` with `--to` before `--from` validated nothing and exited 0
- Stage: implementation / validation.cli
- Detected: independent review. `mlops --log-level WARNING validation run --from 2024-03 --to 2024-01` printed only the table header and exited 0.
- Cause: the command did not check for an empty month range, unlike the ingestion, features and profiling commands.
- Resolution: an empty range raises `typer.BadParameter("--to is before --from")` (exit 2).
- Verification: `tests/validation/test_cli.py::test_bad_arguments` has the swapped range as a new case; it fails on the old code (exit 0) and passes now.
