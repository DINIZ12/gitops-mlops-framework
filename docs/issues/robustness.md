# Issue log — robustness (evaluation harness, scenario generator, preliminary checks)

### Fits were slow under shared load and the training checks went past the 45-minute budget
- Stage: experiment / harness.fits (compute budget)
- Detected: the first M0 fit (`fit_and_evaluate(..., variants=("a",))`, batch 2023-12, 4 threads) logged `fit_wall_s = 300.96`. The reference run fitted both variants in 278 s. `Get-CimInstance Win32_Processor` showed `LoadPercentage 99` at the same time. The 16 fits that the specified checks need (M0, 8 more V1 folds, 4 more V2 seeds, 3 R4 fractions) took 3,573 s of wall time in total (59.6 min; 153-362 s per full-window fit).
- Cause: the machine is shared, and other engineers' jobs (Docker builds and services, test runs) used the CPU while the fits ran. Not confirmed in more detail. Variant (a) also ends at the 3,000-tree cap in most folds (see `docs/issues/training.md`).
- Resolution: one fit at a time, in priority order (M0, R4, V1, V2). Every fit is cached under `data/harness_cache/fits/`, so no fit was repeated (M0 is reused as fold 2023-12 of V1 and as seed 42 of V2). I did not drop any fold or seed to stay inside the budget. The overrun (about 15 min) is reported to the orchestrator.
- Verification: the `fit.json` of each of the 16 fits records `fit_wall_s` (sum 3,573.0 s). A second `uv run python -m harness run --all` loaded all fits from the cache (V1, V2 and R4 took 0.0 s).

### The gate's behaviour test fails on single negative raw predictions in 5 of 9 rolling-origin folds
- Stage: model / training.gate behaviour test (iv), seen through harness check V1
- Detected: `reports/robustness/V1.json`: `behaviour_passed = false` for batches 2023-05, 2023-06, 2023-07, 2023-08 and 2023-09, each time with `1 raw predictions are <= 0` (minimum -0.3487, -0.1483, -0.1022, -0.0667, -0.0989). The same thing happens for M0 on later months in R5: 2024-01 (2 non-positive, min -0.2006), 2025-01 (1, min -0.3543) and 2026-01 (2, min -0.9222). It also happens in R3 when 20 % of the pick-up zones are replaced by unseen zones (min -0.6243).
- Cause: the L1 LightGBM model has no lower bound, and a few very short trips get a leaf sum below zero. Condition (iv) requires every raw prediction to be > 0, so one trip out of about 60,000 is enough to reject a challenger that is 33-37 % better than B0. The training engineer found the same mechanism on 2024-01.
- Resolution: none. This is a finding about the gate threshold and the model, not about the harness, and I changed neither. Serving clips to [1, 60], so no negative value reaches a client. As things stand, 5 of the 9 reference-year batches would have been rejected by the gate. The orchestrator and the report should decide whether (iv) "all > 0" is the intended rule.
- Verification: `uv run python -m harness run --only V1 --force` gives the same per-fold `behaviour_reasons` (the fits come from the cache).
- Outcome (O8, M3): pull request #12 made the positivity part of (iv) share-based (`docs/issues/training.md`, block "The initial champion gives negative raw predictions on the out-of-time month 2024-01"). In the harness re-run of 2026-12-10 (`reports/robustness-20261210/`, commit `697e5a9`) the five V1 folds 2023-05 to 2023-09 and the R5 months 2024-01, 2025-01 and 2026-01 have `behaviour_passed` true, with the same minimum raw predictions as before. R3 records no behaviour verdict (only `min_prediction`), and its values are unchanged.

### The contract does not notice a column of the joint block that is missing on its own
- Stage: data / validation contract (FR2), harness check R7
- Detected: R7 fault F09 (`passenger_count` null in every row of the real 2023-12 file) gives `actual_status = pass`, routed to `validated`, with no warning. Its `null_counts` show the column 100 % null.
- Cause: `joint_missing` counts a row only when all five block columns are null together; `passenger_count` is nullable; `enforce_schema` accepts an all-null column of any type. This verdict was the expected one, written down from the contract before the run, so it is a gap in the contract and not a defect in the validator.
- Resolution: none (the contract is not mine to change). The other 11 faults were rejected by exactly the expected rule and quarantined. Possible fix for the contract owner: a per-column null-share check on the request fields (passenger_count, RatecodeID, trip_type) or on every required column.
- Verification: `uv run python -m harness run --only R7 --force`: `12 of 12 faults handled as expected`; F09 `pass` / `validated`.

### Only 12 airport pick-ups in 2023-12, so the categorical-shift scenario S2 rests on 12 trips
- Stage: data / harness.scenarios S2
- Detected: `R5.json` S2 row: `target_rows_before = 12` (share 0.0203 %). With weight 50, the share becomes 1.013 % (expected 1.006 %), but `distinct_target_rows_after = 12`.
- Cause: green (boro) taxis may not pick up street hails at the airports. Pick-ups in zones 1, 132 and 138 are therefore very rare in this data set.
- Resolution: S2 is kept as specified (pick-ups, airport zones 1/132/138, weight 50). `docs/robustness.md` and the R5 notes state that the scenario rests on 12 distinct trips, so its MAE change (+0.28 % for M0) should not be read as a general result.
- Verification: `data/scenarios/S2_categorical_airport_pickups/manifest.json` records `target_rows_before: 12` and `distinct_target_rows_after: 12`.
- Outcome (O11, M3, 2026-12-08): S2 has a new definition, pick-ups in borough Queens with sampling weight 3 (stored as `S2_categorical_queens_pickups`; the old dataset `S2_categorical_airport_pickups` is not overwritten). Reason: in a 7-day window only 4 airport pick-ups exist (12 in the whole of December 2023), so the airport scenario was driven by a handful of repeated trips (`reports/scenarios/o11-zone-facts-20261208/summary.md`). The recorded R5 results of 2026-11/12 come from the old definition; no run with the new definition has been made yet.
- Verification of the new definition (harness re-run of 2026-12-10, `reports/robustness-20261210/R5.json`, commit `697e5a9`): the S2 row is `S2_categorical_queens_pickups` with 15,262 target rows before resampling (share 0.2584107956180898), share after 0.5093716665820084 (expected 0.51109002623207) and 13,089 distinct target rows after, against 12 and 12 for the airport definition. M0 MAE +4.551023796171757 %, B0 MAE +4.328750941296061 %. The old dataset `S2_categorical_airport_pickups` is still under `data/scenarios/` next to the new one (`docs/robustness.md`, "Re-run of 2026-12-10").

### A second, concurrent `run --all` rewrote result files while mine was running
- Stage: implementation / harness.results (shared working tree)
- Detected: `run --all` printed `R6: up to date (use --force to recompute), wall time 2.8 s`, although I had never run R6 myself. The file had `created_at 18:48:29Z`, which is while my run was still in R5 (R5 started at 18:48:20Z and wrote its file at 18:53:38Z).
- Cause: not confirmed. A second `python -m harness run --all`, which I did not start, ran on the shared machine about two minutes behind mine, with the same code and configuration (same fingerprints). It also rewrote R1 (18:45:44Z, wall 225.0 s), R2 (18:48:26Z) and R5 (18:54:46Z) after my run had written them. The harness has no lock, so two concurrent runs both write the same files and the `data/scenarios/manifest.json` index.
- Resolution: I recomputed R6 myself with `--force` and got identical numbers (4,320 requests, min 0.71537, max 57.94999, 1.111 % would be clipped). The R1/R2/R5 numbers in the rewritten files equal the values my own run produced (for example R1 σ = 0.10 MAE 2.828464, R5 S1 MAE 3.329067). Only `created_at` and `wall_time_s` differ. I checked the scenario store after both runs. No lock was added: one run at a time is the documented usage.
- Verification: a script recomputed `content_hash` of all 15 `data/scenarios/*/features.parquet` and compared it with each manifest and with the index: 15 entries, 0 mismatches.

### `uv run ruff check .` is red because of `scripts/ci_local.py` (another engineer's file)
- Stage: implementation / repository lint
- Detected: `uv run ruff check .` reported `E501` at `scripts/ci_local.py:10`, `:332`, `:612`, `:871` and `RUF005` at `:99`. `uv run ruff check harness tests/harness` gives `All checks passed!`.
- Cause: a file that is not mine, and that changed while I was working.
- Resolution: none from me (not my file). The owner fixed it while I was working.
- Verification: at the end of my work, `uv run ruff check .` gives `All checks passed!`, `uv run ruff format --check .` gives `171 files already formatted`, and `uv run pytest -q -p no:cacheprovider` gives `669 passed, 11 deselected`.

### Resampling scenarios S2 and S3 cannot be replayed through ingestion
- Stage: implementation / harness.replay (M3, replay driver)
- Detected: 2026-12-08, while applying the R5 scenarios to the raw file of 2024-02 for the replay (the published file must carry the shift, so the scenario is applied to raw records). `resample_rows` with weight 3 gave 41.8 % (S2, Queens pick-ups) and 38.6 % (S3, night hours) exact duplicates on the contract's duplicate key; S1 and S4 gave 0 %.
- Cause: S2 and S3 resample rows with replacement. The data contract fails a batch with more than 1 % exact duplicates (`checks.duplicates.fail: 0.01`), and the record rules drop exact duplicates (keep first), which would undo the over-representation even if the batch passed.
- Resolution: the replay driver refuses a scenario whose shifted file is above the contract's duplicate limit, before anything is sent or uploaded (`trips.check_contract_duplicates`). S1 and S4 work at raw level. Making S2/S3 replayable would need a change of the scenario (for example copies that differ in a field of the duplicate key); this is an open question for the owner.
- Verification: `tests/harness/test_replay_driver.py::test_resampling_scenario_is_refused`; on the real 2024-02 file a one-off script with `harness.replay.trips` printed the two shares above and refused S2 and S3.

### `search_model_versions` returns versions without their aliases
- Stage: implementation / harness.replay.collect (M4, evidence collector)
- Detected: 2026-12-08, first trial of `python -m harness replay collect` against the kind cluster (output discarded, see the next issue; `mlflow/versions.json`): version 1 of `nyc-green-duration` had `"aliases": []`, although `MlflowClient.get_model_version("nyc-green-duration", "1").aliases` gave `['champion']` and `search_registered_models()` gave `{'champion': '1'}`.
- Cause: with the MLflow 3.18 client against the tracking server, `search_model_versions` fills `ModelVersion.aliases` with an empty list; the aliases come only with `get_model_version` or with the registered model.
- Resolution: the collector takes the aliases from `search_registered_models()` (alias -> version) and joins them to the versions; no extra call per version.
- Verification: trial `reports/replay/collect-trial-20261208/collected-20261208T175359Z`: manifest count `aliases: {"champion": "1"}`; `tests/harness/test_replay_collect.py::test_mlflow_reader_pages_and_aliases`.

### Full `kubectl` objects in the collector output fail the secret scan
- Stage: implementation / harness.replay.collect (M4, evidence collector)
- Detected: 2026-12-08, by the orchestrator: the repository's secret scan (gitleaks, rule `generic-api-key`) gave 20 findings in `cluster/pods-all.json` of the first two trial folders of `python -m harness replay collect`, in the pod annotations `checksum/extra-secrets`, `checksum/metadata-secret` and `checksum/pgbouncer-config-secret` of the Airflow chart. The commit was local only and never pushed.
- Cause: the `cluster` part stored the full objects of `kubectl get -o json`. Annotations, env values, volumes and Helm values can carry configuration and secret-like strings that the redactor does not know (it only knows the values of `deploy/.env` and the Airflow token).
- Resolution: the `cluster` part stores a fixed projection per kind with an explicit list of kept fields (docs/replay.md, "Cluster projections"); annotations, env values (except `MODEL_NAME` and `MODEL_VERSION` of the Rollout), volumes, args, command and Helm `values`/`valuesObject` are dropped. The local commit with the old output was removed from the branch and the trial was repeated into a new folder.
- Verification: `tests/harness/test_replay_collect.py::test_cluster_projection_drops_annotations_and_env_values`; gitleaks `dir` scan of the new trial folder: `no leaks found`; `scripts/ci_local.py --stages secrets` in the main checkout (result in the hand-back of the work package).

### A git worktree has no `data/`, so the harness could not reach the stored data and the fit cache
- Stage: implementation / harness.env (detection checks PR7A, PR7B, M4)
- Detected: `HarnessContext.default()` built its store, fit cache and scenario store from `<repository>/data`. In the worktree `.claude/worktrees/m4-detection-tests` that folder does not exist (it is git-ignored and lives only in the main checkout), so every check would have read an empty store.
- Cause: the harness assumed that it runs in the checkout that holds `data/`; the M3/M4 work rules require work in a worktree.
- Resolution: new global option `--data-dir` of `python -m harness` (and `data_dir` of `HarnessContext.default`); the default stays `<repository>/data`. The real runs used `--data-dir` pointing at the main checkout's `data/`. Nothing under `data/` was moved or rewritten; new fits were added to `data/harness_cache/fits/` by the harness's own cache code.
- Verification: `uv run python -m harness --data-dir <main>/data list` lists the checks; the PR7A/PR7B results record the fit folders under the main checkout's cache.

### The cached reference fit of batch 2023-12 no longer matched the fit-cache key
- Stage: experiment / harness.fits (PR7A, PR7B champions)
- Detected: the cache folder for batch 2023-12, seed 42 under the current code is `2023-12_seed42_54206cfe81de`; it did not exist. The cache held `2023-12_seed42_c3fe765ed894` and `2023-12_seed42_c5ad7aeed6a7` from earlier code states.
- Cause: the cache key hashes the source of `common`, `features`, `model` and `training`; the M3 merges changed these packages, so every earlier fit is stale by design.
- Resolution: the five champions (batches 2023-12, 2024-06, 2024-12, 2025-06, 2025-12) were fitted again through `harness.fits.fit`, one at a time, with the repository's 4 threads, after `kubectl --context kind-mlops -n serving get rollout model-api` showed `Healthy` (it showed `Progressing` at 19:52 and 19:58 local time, `Healthy` at 20:02). The 2023-12 refit gave MAE 2.668716115371728, the reference value, so M0's assertion held.
- Verification: `fit.json` of each new folder records the key, the MAE and `fit_wall_s`; `PR7A.json` lists them under `champions`.

### The secret scan reads the champions' fit-cache keys in the PR7A/PR7B results as API keys
- Stage: integration / CI stage "secrets" (gitleaks), harness checks PR7A and PR7B
- Detected: a scan of all local branches by another worker reported 15 findings of rule `generic-api-key` in `reports/detection-20261208/PR7A.json`, `PR7B.json` and `repeat-pr7b/PR7B.json`: the field `"fit_key": "<64 hex characters>"` of the five champions, three times each.
- Cause: the values are the harness fit-cache keys (sha256 of the fit request), not credentials; the rule matches a 64-character hex value after a name that ends in "key".
- Resolution: the result files of record are not rewritten. `.gitleaks.toml` has one allowlist entry for exactly these three files and the five exact values. `harness/checks/detection.py` names the field `fit_cache_entry` for later runs (test `test_champion_summary_names_the_fit_cache_entry`); no code reads the field from stored results.
- Verification: `uv run python scripts/ci_local.py --stages secrets --no-report` in the main checkout after the change (result in the hand-back of the integration).

### The replay driver stopped when the replace of its state file was refused (WinError 5)
- Stage: experiment / harness.replay driver (M3 closed-loop run, `reports/replay/m3-loop-20261208`)
- Detected: 2026-12-08, the driver stopped with `PermissionError: [WinError 5] Access is denied: '...\\.state.json.tmp' -> '...\\state.json'` in `harness/replay/driver.py::write_atomic` (`os.replace`); the run was resumed at 19:02:13 UTC (`state.json`, `resumed`).
- Cause: on Windows another program held `state.json` open for a moment, and `os.replace` onto a file that is open fails at once; the driver had no retry.
- Resolution: one helper `harness/replay/fileops.py::replace_file` for `write_atomic` and the two replaces in `harness/replay/output.py`: on `PermissionError` it tries again every 0.1 s for at most 5 s, then raises the last error; other errors are not retried; one warning names the number of tries. `docs/replay.md` ("Resume") also says that a resume sends again the one request whose progress was not saved.
- Verification: `tests/harness/test_replay_fileops.py` (succeeds after 3 failures with one warning; raises after 51 tries and 50 waits of 0.1 s; `FileNotFoundError` is not retried); `uv run pytest -q tests/promotion tests/deploy tests/ci tests/harness` -> 436 passed.

### The replay summary marked a rejected training run as registered
- Stage: experiment / harness.replay output (M3 closed-loop run, `reports/replay/m3-loop-20261208`)
- Detected: 2026-12-08, `summary.json` of the run gives `"registered": true` for training run `manual__2026-12-08T19:16:21.013396+00:00` (batch 2024-01), whose gate rejected the challenger (condition (i) failed) and whose `register_challenger` result in `records.json` has `registered_version: None`.
- Cause: `harness/replay/output.py::training_summary` set the flag from the task state of `register_challenger` alone; in the training DAG that task also succeeds after a rejection and then returns no version.
- Resolution: the flag is true only when `register_challenger` succeeded and its result holds a `registered_version` that is not `None`. The `summary.json` of the run of 8 December 2026 was written again at the end of the run (22:01:55 UTC, after the last resume, at commit `62ff64b`, which contains the correction) and gives `registered: false` for that run, in agreement with the `register_challenger` result in `records.json` of the same folder (`registered_version: None`).
- Verification: `tests/harness/test_replay_fileops.py::test_rejected_run_is_not_registered` and `::test_registered_only_with_a_version`; `tests/harness/test_replay_driver.py::test_waits_for_triggered_runs` (a registered run gives `registered: true`).

### A model version from `search_model_versions` has no `model_id`
- Stage: implementation / harness.replay.collect (M4, part `models`)
- Detected: 2026-12-08, probing the kind cluster's MLflow before writing the part: `MlflowClient.get_logged_model(mv.model_id)` for version 1 of `nyc-green-duration` raised `MlflowException: model_id must be a non-empty string, but got None`; `mv.source` was `models:/m-9284163ed719489a8914cbdf3d0af76a`.
- Cause: with the MLflow 3.18 client against the tracking server, the model versions returned by `search_model_versions` carry the logged model only in `source`, not in `model_id`.
- Resolution: the part takes the model URIs of both variants from the run's stage record `stages/fit.json` (`variants.<v>.model_uri`), falls back to `source` for variant (a), and reads the logged model id from the URI (`models:/m-<id>`).
- Verification: read-only trial of the part alone against the kind cluster (`--skip` of all other parts, `--keep-models`, output in a scratch folder, not kept): 1 version, 7 files, 56,034,787 bytes, `boosters_matching_logged_sha256: 2`. Scored on the stored table of 2023-12, the collected variant (a), variant (b) and B0 table gave 2.668716115371728, 3.384195994803117 and 4.113162097943934, equal to the run's `val_mae`, `variant_b_val_mae` and `b0_val_mae`. Test: `tests/harness/test_replay_collect.py::test_keep_models_stores_the_files`.

### The runbook registered the faulty version without the alias `challenger`
- Stage: rollback test through the promotion DAG after the closed-loop run of M3 (9 December 2026).
- Detected: the promotion run for version 3 failed at `open_pull_request` after three tries: "version 3 of nyc-green-duration does not carry @challenger (aliases: none)" (`reports/replay/m3-rollback-20261209/dag-run.json`).
- Cause: the operator's command `harness faults register --kind failing --from-version 2` lacked `--alias challenger`, which `docs/robustness.md` names as required for the promotion path. The promotion refuses a version that is not the challenger, as designed.
- Resolution: version 3 removed; version 4 registered with `--alias challenger`; the runbook corrected.
- Verification: the promotion run for version 4 opened pull request #41 and ended as an expected rollback (`reports/replay/m3-rollback-20261209/dag-run-run2.json`).

### The host-side watcher of the manual-approval run was stopped; its result file is empty
- Stage: manual-approval test after the closed-loop run of M3 (9 December 2026, promotion run `replay__promotion__20261208T221837Z_d4e35b`).
- Detected: at about 22:27Z (01:27 local time) the tool that ran the operator's commands stopped two background commands because the workstation was critically low on memory; one of them was `harness replay dag-run --wait` for this run. 4.0 GB of 31.7 GB were free afterwards; the WSL machine of Docker Desktop held 15.8 GB. The command's result file `dag-run.json` was left with 0 bytes (it is not kept in the repository), and the background client load of that command ended with it.
- Cause: `replay dag-run --wait` writes its result document only when the wait ends, so a stopped command leaves an empty file. The memory shortage came from other programs on the workstation next to the cluster; it was not investigated further.
- Resolution: none in the code. The DAG run is independent of the watcher and went on in the cluster: it ended with success at 22:34:08Z. Its record is taken from the collected Airflow data instead of the watcher's file. No statistics of the background client load exist for this run; the request rates per pod are in `reports/replay/m3-manual-approval-20261209/prometheus-request-rate-2218Z-2300Z.json`.
- Verification: `collected-20261209T063658Z/airflow/dag_runs.json` (run state `success`, configuration `mode: manual`, `version: 1`); `smoke-after-promotion.json` of the same folder (32 checks passed, version 1, run at 06:34Z on 9 December).

### The replay analysis counted DAG runs from after the replay in PR5, PR6 and PR11
- Stage: implementation / harness.replay.analyse (M4, before the analysis of the final replay)
- Detected: 2026-12-09, review of `harness/replay/analyse.py` (finding A8 of the audit of 9 December), reproduced with a test: a `promotion` run that the driver did not record and that started 30 minutes after the end of the last replayed month was counted in PR11 (`runs` gave `t-mar`, `p-late` instead of `t-mar`) and in PR5. In the M3 loop run (`reports/replay/m3-loop-20261208`), three hand-started promotion runs began after the driver had finished (22:02, 22:06 and 22:18 UTC; `finished_utc` 22:01:55) and were counted in that run's PR11.
- Cause: `pr11()` and `pr5_pr6()` left out only runs of the driver's record whose month was cut off. A run with no month in the record (started by hand, by an event the driver did not record, or the driver's own run still pending when the driver was stopped) was always counted, whatever its time.
- Resolution: one rule (`RunScope`) for PR5, PR6 and PR11. The run that the driver had started for its current step (`state.pending`) gets the month of that step. A run not in the record that started before the start of the replay or after its end (the same end as PR12) is left out with the reason `outside the time window`; a run of a cut-off month with `month cut off`. A run not in the record inside the window counts as before and is marked `in_driver_record: false`. `requirements.json` lists the runs left out with the reason (`excluded_runs`, `excluded_counts`, `time_window`) and gives PR11 also over the driver's record only (`driver_record_only`, `not_in_driver_record`). Existing keys keep their names. The analysis of the M3 loop run is not recomputed.
- Verification: `tests/harness/test_replay_analyse.py::test_runs_outside_the_driver_record_are_listed_apart` and `::test_cut_off_month_is_left_out` (both fail on the code before the change); `uv run pytest -q tests/harness/test_replay_analyse.py` -> 20 passed.

### PR4 of the replay analysis held no facts for a batch whose training was deferred
- Stage: experiment / harness.replay.analyse (final replay, `reports/replay/final-20261209`, running)
- Detected: 2026-12-09, in the driver's records of the running final replay (finding A6 of the audit of 9 December): for batches 2024-01 and 2024-03 the training run started by the ingestion decided `skip` (reason `no_condition`), and the batch was trained later by a training run that the `monitoring` DAG started on drift (2024-01: 07:47:11 UTC, 425.9 s; 2024-03: 09:18:20 UTC, 372.5 s; both gates rejected the challenger). `pr4()` gave for these batches only `minutes: null` with the note "no gate verdict in this training run", so no rule for such batches could be computed from `requirements.json`.
- Cause: `pr4()` recorded only the first training run after the ingestion run and only its end at the registered challenger or the gate verdict; the decision of that run, the durations and any later training run of the batch were not recorded.
- Resolution: `pr4()` keeps `minutes` and every existing key with its meaning and adds per ingestion run: `ingestion_end`, `ingestion_seconds`, `direct_training` and `deferred_training` (trigger, start, end, seconds, decision, outcome with its time, gate verdict, registered version), `deferred_sum_seconds`/`deferred_sum_minutes` (ingestion run plus deferred training run) and `path` (`direct`, `deferred`, `skipped`, `not_trained`; counted in `paths`). The verdict rule is left to the report tools.
- Verification: `tests/harness/test_replay_analyse.py::test_pr4_records_a_deferred_training` (fails on the code before the change). A read-only check on the driver's records of the running replay (records.json used in place of the collected Airflow data, nothing written to the run folder) gave the paths `direct` 5, `deferred` 2 (2024-01, 2024-03), `skipped` 1 (the second ingestion run of 2024-06 after the resume, cooldown).

### The replay analysis marked a test with zero differences as able to reach significance
- Stage: implementation / harness.replay.analyse (M4, before the analysis of the final replay)
- Detected: 2026-12-09, review of `harness/replay/analyse.py` (item 4 of finding A10 of the audit of 9 December), reproduced: six monthly pairs of which two have a zero difference gave `cannot_reach_significance: false`, while the test returned p = 0.0625 (four differences remain, the smallest one-sided p is 1/16).
- Cause: `run_tests()` compared the number of pairs with the minimum of 6, but the Wilcoxon test of the same file (`zero_method="wilcox"`) drops zero differences before it ranks, so it uses fewer pairs.
- Resolution: the minimum of 6 is compared with the pairs that have a non-zero difference; `tests.json` records them as `nonzero_pairs`. `pairs` keeps its meaning.
- Verification: `tests/harness/test_replay_analyse.py::test_zero_differences_do_not_count_towards_the_minimum_pairs` (fails on the code before the change).

### The first merge command of the manual-approval test was malformed and merged nothing
- Stage: manual-approval test on the final system (10 December 2026, promotion run `replay__promotion__20261210T075811Z_8c454b`, task `wait_merge`, pull request #61).
- Detected: in the first merge command for pull request #61, typed by hand, the pull-request number and the commit hash were joined without a space. `gh` answered "no pull requests found for branch ..." and nothing was merged. The terminal output was seen in the working session; it is not kept under `reports/`.
- Cause: a typing error. Without the space the command had one argument instead of two, and `gh`, as its answer shows, looked for a pull request of a branch with that name.
- Resolution: none in the code. The command was typed again with the number and the full commit hash as two separate arguments, which the merge command needs, and pull request #61 was merged at 08:08:26Z. The 615.07 s of `wait_merge` include the malformed command and the second one.
- Verification: `reports/replay/final-manual-approval-20261210/pr-after-merge.json`: state `MERGED` at 08:08:26Z, merge commit `697e5a9`; `dag-run.json` of the same folder: `wait_merge` 615.07 s (07:58:27Z to 08:08:42Z), state `success`. The time of the malformed command is not recorded.
