# Issue log — features (shared feature library, zone reference)

### The TLC shapefile has one record per zone, but 23 zones are multi-part polygons
- Stage: data / scripts.build_zone_reference
- Detected: inspecting `misc/taxi_zones.zip` from the mirror with pyshp: 263 records, LocationIDs 1-263 each exactly once (no zone with several records, which the brief expected), but 23 records are MultiPolygons (e.g. 2 Jamaica Bay with 33 parts, 184 Pelham Bay Park with 15). For 46 City Island the shapely centroid of the multi-part shape lies outside the shape.
- Cause: islands and detached pieces of a zone are stored as parts of one record in this release; older releases of the file had repeated LocationIDs instead.
- Resolution: `build_zone_reference.py` groups all records by LocationID, merges them with `shapely.union_all` and uses the area-weighted centroid of the union. This handles both layouts the same way. A centroid outside its zone is accepted, because it is only used as a distance proxy. The script also records `n_records` and `n_polygons` per zone and the multi-part list in `zone_reference.json`.
- Verification: `tests/features/test_zone_reference_script.py` checks the area-weighted centroid on a synthetic shapefile with a two-record zone and a two-part zone. `test_shipped_centroids_are_reproducible` (integration, mirror) rebuilds the shipped `zone_centroids.csv` from the mirror zip and finds it identical. JFK (132) to Times Sq (230) gives 12.98 miles.

### `Shape_Area` in the shapefile attributes does not match the geometry units
- Stage: data / scripts.build_zone_reference
- Detected: comparing `shape.area` with the DBF field `Shape_Area` for every zone. For example, zone 1 has a geometry area of 79,039,526 sq ft but `Shape_Area` = 0.000782, so all 263 zones differ.
- Cause: the attribute was computed in geographic degrees, while the geometry is in NY State Plane Long Island feet, as `.prj` says (`..._FIPS_3104_Feet`).
- Resolution: the script ignores the area and length attributes, computes everything from the geometry, and checks that the `.prj` names the NY State Plane feet projection (otherwise it raises).
- Verification: `test_rejects_unexpected_projection` passes; centroid distances between neighbouring zones are below 1.5 miles (`test_centroid_distance_is_in_miles`).

### pandas 3 deprecation warnings in the feature code
- Stage: implementation / features
- Detected: the first `uv run pytest -q tests/features` run gave 124 warnings, including `Pandas4Warning: Series.dt.dayofweek is deprecated ... Use Series.dt.day_of_week instead` and `Pandas4Warning: The 'verify_integrity' keyword in DataFrame.set_index is deprecated`.
- Cause: pandas 3.x deprecates these spellings, and they will be removed in pandas 4.
- Resolution: switched to `Series.dt.day_of_week`. The zone loaders now check `index.is_unique` explicitly instead of passing `verify_integrity=True`.
- Verification: `uv run pytest -q tests/features` gives 73 passed with no warnings summary.

### Serving cannot see the full joint missing block (possible training/serving skew)
- Stage: implementation / features
- Detected: while designing `missing_block`, I found that the training indicator is defined on five raw columns (passenger_count, RatecodeID, payment_type, store_and_fwd_flag, congestion_surcharge). A prediction request carries only passenger_count and RatecodeID; the other three are not known before the trip.
- Cause: three of the five block columns are post-trip or back-office fields and are not request inputs.
- Resolution: both entry points call one function, `joint_missing_indicator(frame, columns)`. Training passes the contract's five columns and serving passes the two request columns (`SERVING_MISSING_BLOCK`). The two indicators differ only for a record where passenger_count and RatecodeID are both null but the rest of the block is not. `test_partial_block_is_the_documented_parity_gap` pins this behaviour.
- Verification: on the real mirror, I counted retained records with that partial pattern in all 44 months (2023-01 … 2026-08): 0 (the block columns are always null together; 158,286 retained records are in the full block). `test_real_month_parity` (integration) confirms that training and serving give identical model inputs on 2023-01, 2025-07 and 2026-08.

### A quarantined batch still got a feature table (raw fallback, stale table kept)
- Stage: implementation / features.pipeline, validation.pipeline
- Detected: independent review. With a synthetic batch with 5 % non-positive durations, `validate_month` routed the month to quarantine, and `features_month` then logged "no validated batch ...; building features from the raw file" and wrote a feature table from the raw file. A month that was featurised before and then re-published with a failing batch kept its old feature table.
- Cause: `find_input_batch` fell back to the raw file when no validated batch existed and never looked at the quarantine stage; `validate_month` removed only the other stage's batch and report, never `features/<month>/`.
- Resolution: `find_input_batch` returns a validated batch only (the raw fallback is removed). A month in quarantine raises `FeatureInputError` ("rejected by the data contract"); a month without a validated batch raises `FeatureInputError` ("validation must run first"). When `validate_month` routes a month to quarantine it deletes `features.parquet` and `features_meta.json` of that month and logs a warning.
- Verification: `tests/features/test_pipeline.py::test_quarantined_batch_gets_no_feature_table`, `test_quarantine_removes_an_earlier_feature_table` and `test_missing_validated_batch_never_falls_back_to_raw` fail on the old code and pass now.

### Features were rebuilt from a stale validated batch after the raw file changed
- Stage: implementation / features.pipeline
- Detected: independent review. A month was ingested, validated and featurised; the mirror file was then replaced and ingested again (status `updated`), and `features_month` rebuilt the table from the old validated batch (`rows_in 25000`, the new file has 30,000 rows), while the raw `ingest_meta.json`, the source of the `data_hashes` lineage tag, already described the new file.
- Cause: `find_input_batch` returned the validated batch whenever it existed; nothing compared the validation report's `source_sha256` with the current raw file, and `features_meta.json` recorded no hash of the file it was built from.
- Resolution: `features_month` reads the month's validation report and fails with `FeatureInputError` when it is missing, has status `fail`, or its `source_sha256` differs from `store.sha256("raw", ...)` of the current raw file; the message says to run validation again. `features_meta.json` has two new fields: `source_sha256` (copied from the validation report) and `validation_status` (`pass` or `warn`).
- Verification: `tests/features/test_pipeline.py::test_features_refuse_a_validated_batch_of_another_raw_file` and `test_features_need_a_passing_validation_report` fail on the old code and pass now; `test_features_month_from_the_validated_batch` asserts the two new fields.

### `build_serving_frame` rejected a batch of pick-up strings with mixed ISO-8601 forms or offsets
- Stage: implementation / features.transform
- Detected: independent review. A batch with `2026-08-14T08:30:00` and `2026-08-14T08:30:00.500000` (what `datetime.isoformat()` writes) raised `ValueError: pickup_datetime: unparseable timestamp (unconverted data remains ...)`; an EST and an EDT offset in one batch raised "Mixed timezones detected"; naive plus `Z` failed too. Each string alone was accepted.
- Cause: `_naive_local` called `pd.to_datetime(raw)` on the whole column without `format="ISO8601"`, so pandas inferred one strptime format from the first element and refused mixed offsets.
- Resolution: a non-datetime column is parsed element by element; strings as ISO 8601 (`format="ISO8601"`). A value with an offset is converted to New York local time, a naive value is taken as New York time. Datetime columns (the API path) are handled as before.
- Verification: `tests/features/test_serving.py::test_mixed_precision_and_offsets_in_one_batch` (whole and fractional seconds, `Z`, -05:00/-04:00 around the DST change, +01:00) fails on the old code and passes now; the parity tests pass unchanged.

### The leakage test could not see the post-trip dependency of `missing_block`
- Stage: test / features
- Detected: independent review. Filling the nulls of `payment_type` and `congestion_surcharge` only (both in `POST_TRIP_FIELDS`) changed `missing_block` in 184 of 2,723 rows, while `test_model_inputs_do_not_depend_on_post_trip_fields` passed, because it kept the null pattern of every perturbed column.
- Cause: the test perturbed values only; `missing_block` depends on the null pattern of the joint block, which includes post-trip fields (the documented gap above).
- Resolution: no change to the feature definition. The test is renamed `test_model_inputs_do_not_depend_on_post_trip_values_for_a_fixed_null_pattern` and its docstring states the limitation. It now also changes the null pattern of `payment_type` and `congestion_surcharge`, asserts that `missing_block` changes, and asserts that every other model input of variants (a) and (b) is unchanged.
- Verification: `uv run pytest -q tests/features/test_serving.py` passes.

### The shipped `taxi_zone_lookup.csv` was committed with LF line endings
- Stage: repository / features data
- Detected: independent review. `git ls-files --eol` showed `i/lf w/crlf attr/text=auto` for the file; the committed blob hashed to `5e8f5ff1...`, while `zone_reference.json` records the TLC original `1a99e105...` (CRLF), which only the CRLF working copy of a Windows checkout with `core.autocrlf=true` reproduced.
- Cause: `.gitattributes` has `* text=auto` and no rule for this file, so git normalised the CRLF original to LF on commit.
- Resolution: `.gitattributes` has `src/mlops_framework/features/data/taxi_zone_lookup.csv -text`, and the file was re-added so that the committed blob is the unchanged TLC file.
- Verification: `git ls-files --eol` now shows `i/crlf w/crlf attr/-text`; `git cat-file -p :src/mlops_framework/features/data/taxi_zone_lookup.csv | sha256sum` gives `1a99e105092230f8620f301edcca7f80d3080642ff404d28ed957d3fa222c8ed`. `tests/features/test_zones.py::test_shipped_lookup_bytes_match_the_recorded_source_hash` checks the packaged bytes against `zone_reference.json` on every checkout.

### `centroid_distance` used `np.hypot`, which rounds differently on Windows and Linux
- Stage: implementation / features.zones
- Detected: the e2e `s3-parity` step found `centroid_distance` differing by 1 ulp between host (Windows) and container (Linux) feature tables (`docs/issues/integration.md`); listed as open issue O10 in the report.
- Cause: `np.hypot` calls the platform C library's `hypot`, and glibc and the Windows C runtime round differently.
- Resolution: `centroid_distance_miles` computes `np.sqrt(dx * dx + dy * dy) / 5280` with explicit NumPy operations (multiplication, addition and square root are correctly rounded IEEE operations). The distances are not stored anywhere (only the centroids in `zone_centroids.csv`), so no reference file had to be regenerated. `FEATURE_SET_VERSION` is `1.0.1`. Variant (a) and B0 do not use this column.
- Verification: `tests/features/test_zones.py::test_centroid_distance_is_bit_identical_to_sqrt_per_row` compares all 263 x 263 zone pairs byte for byte with `math.sqrt(dx*dx + dy*dy) / 5280` computed per row; `test_centroid_distance_does_not_call_hypot` fails on the old code. A rerun of the e2e parity step on Linux has not been done.
