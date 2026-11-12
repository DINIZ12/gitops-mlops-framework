# Issue log — training (model wrapper, training pipeline, gate, registry)

### pandas `read_json` turns zone-pair strings into integers, and the MLflow signature rejects them
- Stage: implementation / model.DurationModel
- Detected: probe of the pyfunc round-trip. I serialised 50 model-input rows with `to_json(orient="split")` and read them back with `pd.read_json`. The dtypes came back as `PULocationID int64`, `VendorID int64` and also `zone_pair int64`: `"7_7"` was parsed as the integer 77, because Python numeric literals allow `_`. `loaded.predict(...)` then failed with `MlflowException: Incompatible input types for column PULocationID. Can not safely convert int64 to <U0.`
- Cause: pandas' default dtype inference in `read_json` treats digit strings, and digit strings with an underscore, as numbers. MLflow's schema enforcement correctly refuses int64 for a `string` column. For `zone_pair` the inference is also lossy (`"7_7"` and `"77"` collide).
- Resolution: the signature keeps the categoricals as `string`, so a client must send zone ids and the pair as strings, which is what the feature library produces. When the wrapper is called directly (no signature enforcement), it accepts integer and integral-float codes and turns them into the same strings (`as_category_strings`). The tests read JSON with `dtype=False`, so strings stay strings. This is a note for the serving engineer: request JSON must not be re-parsed with default dtype inference before it reaches the model.
- Verification: `tests/model/test_predictor.py::test_json_round_trip_dtypes_give_identical_predictions`, `::test_numeric_codes_are_accepted` and `::test_pyfunc_save_load_round_trip` pass. In the last one the model goes through MLflow schema enforcement with feature-library dtypes, a shuffled column order and the JSON-style input example.

### MLflow 3.17 refuses the file-system tracking store
- Stage: implementation / training.tracking
- Detected: a probe with tracking URI `file:///.../mlruns` raised `MlflowException: The filesystem tracking backend (e.g., './mlruns') is in maintenance mode and will not receive further updates. ... set MLFLOW_ALLOW_FILE_STORE=true to opt out`.
- Cause: MLflow 3.17 deprecates the file store and only allows it behind an opt-out environment variable.
- Resolution: I use only SQLite stores: `sqlite:///mlruns/mlflow.db` with artefacts under `mlartifacts/` for the local real runs, and a temporary SQLite file in the tests. A new experiment takes its artefact root from `MLOPS_MLFLOW_ARTIFACT_LOCATION`. A local path there is turned into a `file://` URI (`Path.as_uri()`), which also handles the spaces in the repository path.
- Verification: `tests/training/test_cli.py::test_run_then_evaluate` checks that `booster.txt` lands under the configured `mlartifacts/` and that no `./mlruns` is created. A probe with `sqlite:///mlruns/probe.db` and the relative artefact location in the real repository path wrote to `file:///C:/Users/MSI/Desktop/Special%20Topics%201/mlops-framework/mlartifacts_probe` without errors.

### Creating a fresh MLflow SQLite store takes 5-17 s on this machine
- Stage: implementation / tests (training, registry)
- Detected: timing probes. `mlflow.set_experiment` on a new `sqlite:///.../m.db` took 4.7 s. In a cProfile run of the synthetic smoke script, 17.5 s out of 31.2 s were in `_initialize_tables` (`create_all` 12.6 s, alembic `upgrade` 4.9 s), almost all of it in `sqlite3.Cursor.execute`. An earlier smoke run took 89 s, but I did not profile that one.
- Cause: MLflow creates its tables and then runs all alembic migrations on every new database, and each DDL statement is a separate SQLite transaction with a file sync on Windows.
- Resolution: the test fixtures create one empty template database per session (`mlflow_template_db`, `_template_db`) and copy the file for every module or test that needs a fresh store.
- Verification: `uv run pytest -q tests/training` gives 51 passed in 17.09 s, and that includes six full `train_batch` runs against the store.

### `ModelVersion.version` is an `int` with the SQLite registry
- Stage: implementation / registry
- Detected: the first run of `tests/training/test_pipeline.py::test_initial_batch_is_registered_as_challenger` failed with `AssertionError: assert 1 == '1'` (on `MlflowClient().get_model_version_by_alias(...).version`).
- Cause: in MLflow 3.17 the SQLAlchemy registry store returns the version number as an integer. The entity documents it as a string.
- Resolution: the pipeline, the offline evaluation, `registry_overview` and `bootstrap_champion` convert it with `str(...)` before they return or compare a version. The tests compare `str(mv.version)`.
- Verification: `uv run pytest -q tests/training tests/registry` passes (version numbers are compared as strings throughout).

### `LocalArtifactDatasetSource` cannot be imported, and a bare path matches several dataset sources
- Stage: implementation / training.tracking.log_dataset
- Detected: (1) `mlflow.data.from_pandas(frame, source=<local path>)` warned `UserWarning: The specified dataset source can be interpreted in multiple ways`. (2) My fix `from mlflow.data.artifact_dataset_sources import LocalArtifactDatasetSource` failed with `ImportError: cannot import name 'LocalArtifactDatasetSource'`.
- Cause: MLflow creates the artefact dataset-source classes at runtime (`register_artifact_dataset_sources`), so the class is not a module attribute. In addition, two classes with that name are registered.
- Resolution: the path is resolved to a `file://` URI. The source class is picked from `get_registered_sources()` by name and passed as the only candidate to `resolve_dataset_source`. MLflow's integer-column schema hint is suppressed only around `from_pandas`, because the datasets are recorded for lineage only.
- Verification: `test_initial_batch_is_registered_as_challenger` asserts 4 dataset inputs on the run. The warning no longer appears in the pytest warnings summary.

### Raw predictions above 60 min make the behaviour test fail on synthetic data
- Stage: model / training.gate (behaviour test iv)
- Detected: `test_forced_better_challenger_is_promoted`, which originally trained on synthetic batch 2024-05, was rejected: `(iv) FAILED: behaviour tests on raw predictions -- only 99.8898% of raw predictions lie in [1.0, 60.0] (required 99.90%)`. A sweep over synthetic batches 2024-04/05/06 and max_trees 40/100/300 gave shares within range from 99.853 % to 99.963 %, and the maximum raw prediction was 60.4-63.4 min. Only 2024-04 with 40 trees passed.
- Cause: the target is truncated at 60 min by the record rules, while the L1 model extrapolates slightly above 60 min for the longest synthetic trips. Two or three trips out of about 2,700 are then enough to fall below the 99.9 % threshold. The minimum raw prediction was about 3 min, so the < 1 min side never caused a failure.
- Resolution: none in the gate; its thresholds are configuration and I did not change them. The end-to-end gate tests use synthetic batch 2024-04 (deterministic seed 42), where the challenger passes (iv), so the forced-better and forced-worse scenarios test conditions (i)-(iii). I watched this condition in the real runs (results below).
- Verification: `uv run pytest -q tests/training` gives 51 passed. On the real data, (iv) passed for both registered-candidate runs: in batch 2023-12, 99.976 % of raw predictions were within [1, 60] and the max was 61.11; in batch 2024-01, 99.981 % were within and the max was 59.62. See the next entry for the negative raw predictions.

### The initial champion gives negative raw predictions on the out-of-time month 2024-01
- Stage: model / training.offline (out-of-time evaluation)
- Detected: `mlops training evaluate --version 1 --month 2024-01` returned `behaviour.passed = false` with `"2 raw predictions are <= 0 (min -0.2006)"`. The MAE was 2.4666 against 3.7255 for B0. On its own validation month 2023-12 the same model passed (iv) with a minimum raw prediction of 0.458.
- Cause: the L1 model has no lower bound. For the shortest trips (distance decile 1 is 0.01-0.80 mi) a few leaf sums go below zero on data from a later month. Test (iv) requires all raw predictions to be > 0, so a single trip is enough to fail it.
- Resolution: none. This is a finding, and I did not tune the model or the gate. Serving clips to [1, 60] (brief section 8), so no negative value reaches a user. The gate evaluates (iv) only on month t, so it would not have seen this. For the 2024-01 challenger, (iv) passed (minimum raw prediction 0.031).
- Verification: the evaluation JSON (`eval_v1_2024-01.json` in my scratchpad) reports `n_non_positive = 2`, `min_prediction = -0.2006` and `share_within_range = 0.99977`.

### The search's `stopped_early` flag was wrong, and the selected trials end at the 3,000-tree cap
- Stage: implementation / training.search; model / search budget
- Detected: in the first real batch-2023-12 run (later discarded and rerun), trial 3 of the search table had `best_iteration = 2996` with `stopped_early = True`. With patience 100 and a cap of 3,000 trees, early stopping cannot fire for a best iteration above 2,900.
- Cause: `lgb.train` with early stopping returns a booster truncated to `best_iteration` (it reloads `model_to_string()`, which defaults to the best iteration). As a result `booster.current_iteration() < max_trees` was true whenever the best iteration was below the cap.
- Resolution: `stopped_early = best_iteration + early_stopping_rounds <= max_trees`. On the corrected real runs, the selected variant (a) configuration was capped in both batches (2023-12: K* = 2996; 2024-01: K* = 3000, `stopped_early = false`). Its learning rate was 0.0221. So K* for variant (a) is bound by the configured budget, not by early stopping. I did not change the budget.
- Verification: `tests/training/test_pipeline.py::test_search_reports_whether_early_stopping_fired` passes (cap 3 means no trial stopped early; cap 2000 means every trial did). `uv run pytest -q tests/model tests/training tests/registry` gives 88 passed.

### Batch 2024-01 challenger rejected by condition (i) by 0.07 % of the champion MAE
- Stage: experiment / training.gate on real data
- Detected: `mlops training run --batch 2024-01`. The challenger MAE was 2.44366 and the champion (v1) MAE was 2.46659 on 2024-01. The limit is (1 - 0.01) x 2.46659 = 2.44192, so the margin was -0.00174. The challenger is 0.93 % better, below the required 1 %. Conditions (ii), (iii) and (iv) passed (minimum slice margin 0.096).
- Cause: the champion's window (2023-09..11) and the challenger's window (2023-10..12) share two months and use the same selected hyper-parameters, so the two models are close.
- Resolution: none. The rejection is the gate working as specified. The run is logged with `gate_verdict=reject` and `rejection_reasons`, and it is not registered.
- Verification: `mlops registry show` lists only version 1 (`@champion`). The run `3f7c3ac055d845129147114e8bf4ad93` has the gate report artefact `gate/gate_report.json`.

### CodeCarbon country cannot go into `training.yaml`
- Stage: implementation / training.cost
- Detected: `TrainingConfig` (owned by `common/config.py`) has `extra="forbid"`. A `cost:` section in `configs/training.yaml` would make `load_training_config` (and `tests/common/test_config.py`) fail.
- Cause: the shared config schema has no field for the cost tracker.
- Resolution: `CostTracker` takes the ISO code from `$MLOPS_CODECARBON_COUNTRY`, default `TUR` (the machine is in Turkey; the report cites KVKK). The code is recorded in every cost report (`country_iso_code`). I asked the orchestrator to add a `cost.country_iso_code` field to `TrainingConfig`. The kWh estimate does not depend on it; only the CO2 estimate does.
- Verification: `tests/training/test_units.py::test_cost_tracker_country_from_environment` passes.

### `git_dirty` does not see uncommitted new modules
- Stage: implementation / training lineage
- Detected: `git status --porcelain --untracked-files=no` (used by `common.lineage.git_info`) was empty while all of `src/mlops_framework/{model,training,registry}` was new and untracked, so `git_dirty` would be `false` for code that is not in the recorded commit.
- Cause: `git_info` deliberately ignores untracked files.
- Resolution: every run and model version also gets `source_sha256`, a SHA-256 over all `.py/.csv/.json` files of the `mlops_framework` package (relative path + content, CRLF normalised). It gets `training_config_sha256` as well. `scripts/check_reproducibility.py` compares both with the current checkout before it retrains.
- Verification: `tests/training/test_cli.py::test_reproducibility_script_end_to_end` reports no lineage mismatch for an unchanged tree.
