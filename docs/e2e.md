# End-to-end check on the Compose platform

`scripts/e2e_compose.py` runs the whole M2 chain on the local Docker Compose stack (project
`mlops`) with one command. It covers raw month → data contract → features → LightGBM →
promotion gate → MLflow registry → FastAPI serving, and writes one JSON report with every
check and measurement: `reports/e2e/e2e-<UTC timestamp>.json`.

## Run it

MLflow runs with a login (`docs/platform.md`, "MLflow login"). The script reads the service
login from `compose/.env` and gives it only to its own MLflow client and, in the environment,
to the host processes it starts (`check_reproducibility.py`); the trainer and the model API get
it from the Compose file. Airflow is not part of the Compose stack any more (it runs in the
kind cluster).

From the repository root (Git Bash or PowerShell). The mirror is a directory with the TLC
layout (`trip-data/green_tripdata_YYYY-MM.parquet`). It is mounted read-only into the trainer
container.

```sh
uv sync --all-extras --all-packages
uv run python scripts/e2e_compose.py --mirror "<path to tlc_mirror>"
```

The exit code is 0 when every check passed and 1 otherwise. The report is rewritten after
every step, so a run that stops half-way still leaves a readable report. A new run should use
`--out-dir <new folder>` (and `--reference <host reference file>`, see "Host reference") so
that the result files of earlier runs are kept.

| Option | Meaning |
|---|---|
| `--steps a,b` / `--skip a,b` | run only / leave out some steps (always in the canonical order) |
| `--resume <folder>/e2e-<ts>.json` | continue that report; steps already `passed` are skipped (unless named in `--steps`); side files go to the report's folder unless `--out-dir` is given |
| `--mirror DIR` | TLC mirror (default `$TLC_MIRROR`); needed by the `pipeline` step only |
| `--reference FILE` | Windows host reference (default `reports/e2e/host_reference.json`) |
| `--seed`, `--parity-n`, `--latency-n`, `--warmup-n` | 42, 2000, 500, 50 |
| `--out-dir DIR` | where the report and its side files go (default: the folder of `--resume`, else `reports/e2e`) |

### Clean state

The script never deletes volumes. For the final numbers from a clean state, delete the
project's volumes first, then run the script. This removes all MLflow runs, MLflow users and
buckets of the project `mlops`, so only do it on purpose:

```sh
docker compose -f compose/docker-compose.yaml --profile serving --profile jobs down -v
uv run python scripts/e2e_compose.py --mirror "<path to tlc_mirror>"
```

The script also works on a stack that already ran the chain. When a registered version of
batch 2023-12 with the same seed already exists, `train-initial` reuses it, and does not
train a duplicate (the gate would compare the duplicate with itself). It then compares that
version's logged metrics with the host reference. When `@champion` already points at that
version, `bootstrap` repeats `registry bootstrap-champion` with `--force` (the alias does not
move), so that the reference data of the version are published to the bucket `reference`.
`reproducibility` then retrains a version that was trained at an older commit: mismatches of
`git_commit`, `source_sha256`, `lock_hash`, `training_config_sha256` and `git_dirty` are
recorded as `reused_version_from_other_commit` and the retrain runs with `--allow-mismatch`;
the metric comparison still decides. `train-second` always trains, so the footprint is always
measured during a real container training run.

## Steps

| Step | What it does | Main checks |
|---|---|---|
| `stack` | creates `compose/.env` from `.env.example` if it is missing; `up -d --wait` core (MLflow with login) | `postgres`, `seaweedfs`, `mlflow` `healthy`; `check-config`, `create-buckets`, `mlflow-init-users` exit 0 (its summary is recorded) |
| `build-trainer` | `docker compose build trainer` with `GIT_COMMIT` = full `git rev-parse HEAD` | image label `org.opencontainers.image.revision` = HEAD |
| `pipeline` | in the trainer container (S3 storage): `ingestion ingest --no-dvc` from the read-only mirror, `validation run`, `features build` for 2023-09 .. 2024-01 | exit codes, five feature tables |
| `s3-parity` | host side: sha256 of each raw object in S3 vs `data/raw`; S3 validated and feature tables vs `data/` (`$MLOPS_STORAGE_ROOT` when set) | sha256 equal; tables equal (see below) |
| `train-initial` | `training run --batch 2023-12 --seed 42` in the container, footprint sampled | gate `pass` without champion, new version `@challenger`, metrics vs host within 1 % |
| `bootstrap` | `registry bootstrap-champion --version <initial>` in the container (`--force` when the champion is already that version) | exit 0; `nyc-green-duration/v<initial>/reference.parquet` and `reference_meta.json` in bucket `reference` |
| `train-second` | `training run --batch 2024-01` in the container, footprint sampled | champion compared; same gate verdict as on the host; PR13 limits |
| `build-api` | `docker compose build model-api` with `GIT_COMMIT`, `IMAGE_TAG`, `BUILD_DATE` | revision label = HEAD |
| `serve` | `up -d --no-deps --force-recreate model-api` with `MODEL_VERSION=<initial>` | `/ready` 200; `/version` shows that version |
| `parity` | 2,000 seeded trips of the 2024-01 evaluation population → `POST /v1/predict` (batches of 100); `prediction_raw` from the prediction log vs the registered model offline on the stored feature rows | no difference above 1e-9 |
| `latency` | 50 warm-up + 500 sequential single-trip requests (one keep-alive client) | no errors; server histogram counted all 500 |
| `reproducibility` | `scripts/check_reproducibility.py --version <initial>` on the host (local `data/`, MLflow `http://127.0.0.1:5000`) | only expected lineage mismatches; PR10 (all metrics within 1 %) |
| `drills` | (a) stop MLflow while serving; (b) restart the API while MLflow is down, wait for `/ready` state `retrying`, start MLflow again and wait for `/ready` 200 without restarting the API container; (c) start the API with version 999 and poll `/ready` twice | (b) `/ready` 503 `retrying`, never `failed`; ready by itself, the seconds from MLflow start to `/ready` 200 are recorded, and a needed restart fails the check; (c) `/ready` 503 `retrying`, `attempts` grows between two polls, 0 container restarts, no `MODEL NOT LOADED` line |
| `restore` | core + model API with the initial version, all healthy | every container `healthy` |

How the trips of `parity` and `latency` are chosen: the validated 2024-01 batch is read
from S3 and cast to the canonical schema, and the record rules are applied
(`common.rules.apply_record_rules`). The retained rows are aligned one-to-one with the stored
feature table (the script checks that the counts and pick-up times match). Then
`numpy.random.default_rng(seed).choice` picks the sample. The request fields are the raw
values; missing optional fields are sent as `null`.

## Files written

- `reports/e2e/e2e-<ts>.json`: the report. It has a block per step with `status`, `checks`
  (name, passed, detail), `data` (measurements), times and `error`.
- `reports/e2e/train-<batch>-summary.json`: the JSON printed by `mlops training run` in
  the container. `train-<batch>-stderr.txt` has the last 200 kB of its log.
- `reports/e2e/footprint-train-<batch>-<ts>.json` / `.md`: the `docker stats` footprint
  during the training run, in the format of `scripts/measure_footprint.py`.
- `reports/e2e/repro-v<version>-host.json`: the output of `check_reproducibility.py`.
- `reports/e2e/host_reference.json`: the Windows host reference runs (input, not output; see
  "Host reference").

## Host reference

The steps `train-initial` and `train-second` compare the container training with a training of
the same batch on the Windows host. The host side is recorded once, before the run, with a
fresh local SQLite store (`<dir>` is any empty directory):

```sh
export MLOPS_MLFLOW_TRACKING_URI=sqlite:///<dir>/mlflow.db MLOPS_MLFLOW_ARTIFACT_LOCATION=<dir>
uv run mlops training run --batch 2023-12 --seed 42 --output <dir>/host-reference-run_2023-12.json
uv run mlops registry bootstrap-champion --version 1
uv run mlops training run --batch 2024-01 --seed 42 --output <dir>/host-reference-run_2024-01.json
```

The script does not read these summaries directly. It reads `host_reference.json`, which has a
`description` and a block `runs.<batch>` for each batch (`2023-12`, `2024-01`). Each block holds
these keys of the training summary unchanged: `booster_sha256`, `champion_version`, `cost`,
`lineage`, `metrics`, `model_size_bytes`, `n_trees`, `registered_version`, `rows`, `seed`. It
adds `gate_verdict` and `gate_reasons`, which are `gate.verdict` and `gate.reasons` of the
summary, and `source_file`, the name of the summary stored next to the reference. The script
reads the key `gate_verdict`; a reference that keeps the raw `gate.verdict` structure makes the
check `same_gate_verdict_as_host` fail (`docs/issues/integration.md`). `booster_sha256` is the
hash of the LF-normalised model text. The reference of 2026-12-08 is
`reports/e2e-20261208-run2/host_reference.json`.

## How to read some results

- **S3 vs local tables.** `equal` means bit-identical. `equal_within_tolerance` also accepts
  float columns whose relative difference is at most 1e-12. The check uses the second one,
  because `centroid_distance` differed in the last bit between Windows and Linux (`np.hypot`,
  see `docs/issues/integration.md`). `differing_columns` lists every column that is not
  bit-identical. Since feature-set version 1.0.1 the distance is computed without `hypot`
  (`docs/issues/features.md`). Run 2 (2026-12-08) shows the effect: for all five months the
  validated and the feature tables are `equal` (0 differing cells, `differing_columns` empty),
  so the tolerance was not needed.
- **Host vs container training.** The metrics are compared exactly and against PR10's 1 %.
  The `booster_sha256` fields are computed over the model text with CRLF and CR turned into
  LF (`common.lineage.model_text_sha256`), so a Windows host and a Linux container give the
  same value for the same model; the stored `booster.txt` is not changed. In run 2 the six
  metrics of both batches are bit-identical, and the booster hashes of variants (a) and (b) and
  the tree counts are identical for both batches (`boosters_identical` true). A host reference
  that holds the hash of the raw bytes (recorded before the LF normalisation) would differ by
  the CRLF bytes; the reference of 2026-12-08 was recorded after it.
- **Reproducibility lineage.** In S3 mode the raw months are ingested with `--no-dvc`, so the
  `data_hashes` tag of a version trained in the container has `dvc_md5: null`, while the
  host's local copy has a DVC md5. `check_reproducibility.py` compares only the recorded
  `sha256` with the hash recomputed from each raw file (and checks the chain raw file ->
  validated batch -> feature table), so a difference in `dvc_md5` alone is not a lineage
  mismatch. In run 2 `lineage_mismatches` is empty. `git_dirty` is `unknown` inside the image
  (no `.git`) and is reported, not compared.
- **Drills.** The report fields of drill (b) are `seconds_restart_to_retrying`,
  `seconds_mlflow_start_to_ready` (the clock starts when the MLflow container has been
  started), `recovered_without_restart` and the restart counts before and after; checks
  `b_ready_503_retrying_while_mlflow_down` and `b_recovers_without_restart`. Drill (c) records
  `attempts_first` and `attempts_second` (45 s apart); checks `c_retrying_503`,
  `c_attempts_grow`, `c_no_restarts` and `c_logged_retrying_not_final`. Behaviour of the loader
  since the review fix: temporary errors (including a missing version) are retried without
  limit and the state after 5 failures is `retrying`; only a configuration error ends in
  `failed` with the `MODEL NOT LOADED` line. Run 2 measured this (table below); the November
  run, taken before the fix, ended in `failed` and needed a restart.
- **Latency.** This is a smoke measurement only (one sequential client). Requirement PR1
  (load test at 50 requests/s) is later work.

## Results

See the newest report under `reports/e2e*/`. Three runs are recorded: the run with the MLflow
login of 2026-12-08 (existing volumes), run 2 of 2026-12-08 (the last one from a clean state)
and the run of 2026-11-12.

### Run of 2026-12-08 with the MLflow login: existing volumes, shared machine

Report: `reports/e2e-20261208-login/e2e-20261208T170209Z.json`. Started at commit `a37d2a9`
(clean tree) of the branch `m3-mlflow-login` (MLflow login, Compose without Airflow), on the
volumes of project `mlops` that run 2 had left (version 1 `@champion`). All 14 steps `passed`,
66 of 66 checks passed. The first pass failed `s3-parity`, `bootstrap`, `parity`, `latency`
(an outdated stage list in the script) and `reproducibility` (no local data in the git
worktree); after the fixes the failed steps were resumed into the same report, with
`MLOPS_STORAGE_ROOT` naming the main checkout's `data/` (`docs/issues/integration.md`). The
resumed steps ran with the fix not yet committed (`git_dirty` current `true`; it changed only
`scripts/e2e_compose.py`). Timings were taken on a shared machine (two other workers used the
kind cluster), so they are not comparable with run 2. Fewer checks than run 2 (71) because
`train-initial` reused version 1 and does not train.

| Item | Value | Source |
|---|---|---|
| Login | MLflow with `basic-auth`; `mlflow-init-users` exit 0, `user: unchanged`, 3 experiments and 1 model seen, 0 grants needed; trainer, model API and the host clients used `mlops-service` | report `stack` |
| Reference data | `bootstrap` repeated `bootstrap-champion --version 1 --force` (`@champion` already 1, did not move); bucket `reference`, keys `nyc-green-duration/v1/reference.parquet` and `nyc-green-duration/v1/reference_meta.json` present; `reference_mae` 2.668716115371728 | report `bootstrap` |
| Batch 2023-12 (version 1, reused) | MAE a 2.668716115371728, RMSE a 4.312259049044433, MAE b 3.384195994803117, MAE B0 4.113162097943934: identical to run 2 and to the host reference | report `train-initial` |
| Batch 2024-01 in the container | gate `reject` as in run 2 and on the host; six metrics bit-identical to the host, booster hashes (a) and (b) identical, trees 3000 / 2136 | report `train-second` |
| S3 vs local | raw sha256 equal 5/5; validated and feature tables equal 5/5 | report `s3-parity` |
| Training-serving parity | 2,000 trips, max abs difference 0.0; API MAE 2.5154 min (as run 2) | report `parity` |
| Reproducibility of v1 (PR10) | 39 of 40 metrics identical, largest relative difference 1.6e-16, val MAE 2.668716115371728; booster hash identical; lineage mismatches only `reused_version_from_other_commit` (`git_commit`, `lock_hash`, `training_config_sha256`, `source_sha256`: v1 was trained at `620d3a8`) | report `reproducibility`, `repro-v1-host.json` |
| Drills | (a) 20/20 predictions 200 while MLflow was down; (b) `retrying` after 102.3 s, `failed` never seen, ready by itself 31.5 s after MLflow start, 0 restarts; (c) `retrying`, 0 restarts | report `drills` |
| Times (shared machine) | train-second 1,011.8 s (wall 952.7 s in the container, run 2: 304.0 s); reproducibility retrain 603.4 s (run 2: 315.8 s); latency p50 40.3 ms, p95 66.7 ms (run 2: 25.6 / 30.9 ms) | report |
| Footprint during 2024-01 training | memory mean 1,629.7 MiB, peak 1,882.2 MiB; CPU mean 324.5 % (3.24 cores); no Airflow containers any more | `footprint-train-2024-01-20261208T172142Z.json` |

### Run of 2026-12-08 (run 2): clean stack, no other project workload

Report: `reports/e2e-20261208-run2/e2e-20261208T074450Z.json`. Commit `620d3a8`, clean tree.
The volumes of the project were deleted first, so `train-initial` trained batch 2023-12 on an
empty registry. All 14 steps `passed`, 71 of 71 checks passed, exit code 0. The machine had no
other project workload during the run (kind node stopped, no builds, no second training). The
CPU load of the whole machine just before the run, from its desktop applications, was 10.3 to
16.8 % in six samples of 5 s (`run-log.txt` in the same folder, the console log of the run). The
`note` field of the report
("timings were taken on a shared machine ...") is a fixed text of the script and does not apply
to this run. The host reference of this run is `host_reference.json` in the same folder.

| Item | Value | Source |
|---|---|---|
| Step times | stack 57.7 s, build-trainer 4.5 s, pipeline 17.7 s, s3-parity 2.5 s, train-initial 338.5 s, bootstrap 5.5 s, train-second 324.0 s, build-api 3.8 s, serve 7.7 s, parity 10.2 s, latency 15.7 s, reproducibility 315.9 s, drills 228.2 s, restore 19.5 s; sum 1,351.4 s | report, `steps.*.duration_s` (sum computed) |
| Pipeline in the container, 5 months (S3) | ingest 5.4 s, validation 6.2 s, features 6.1 s; all five months `pass` | report `pipeline` |
| S3 vs local | raw sha256 equal 5/5; validated tables equal 5/5; feature tables equal 5/5 (0 differing cells, no tolerance needed) | report `s3-parity` |
| Batch 2023-12 in the container (seed 42) | gate `pass` without champion (conditions (ii) and (iv)), version 1 `@challenger`; MAE a 2.668716115371728, RMSE a 4.312259049044433, MAE b 3.384195994803117, MAE B0 4.113162097943934; K* 2996 / 2029 | report `train-initial` |
| Host vs container, both batches | six metrics bit-identical for 2023-12 and for 2024-01; booster hashes (a) and (b) and tree counts identical | report `train-initial`, `train-second` (`host_vs_container`) |
| Cost, batch 2023-12 in the container | wall 315.4 s, CPU 1,244.6 s, peak RSS 811.4 MB (process 854.8 MB), 0.00185 kWh (CodeCarbon `cpu_load` mode, 10.8 W CPU) | `train-2023-12-summary.json` `cost` |
| Cost, batch 2024-01 in the container | wall 304.0 s, CPU 1,130.5 s, peak RSS 811.9 MB, 0.00173 kWh (10.3 W CPU) | `train-2024-01-summary.json` `cost` |
| Batch 2024-01 in the container | gate `reject`, same verdict as the host: (i) challenger MAE 2.443664 vs champion MAE 2.466589, limit 2.441923, margin -0.001741; (ii), (iii), (iv) pass; no new version | report `train-second` |
| Footprint of the stack during 2023-12 training (PR13: at most 12 GiB and 4 cores on average) | total memory mean 2,222.5 MiB, peak 2,592.6 MiB; CPU mean 398.2 % (3.98 cores), peak 507.6 % | `footprint-train-2023-12-20261208T075151Z.json` |
| Footprint of the stack during 2024-01 training (PR13) | total memory mean 2,603.4 MiB, peak 2,819.2 MiB; CPU mean 372.7 % (3.73 cores), peak 512.4 % | `footprint-train-2024-01-20261208T075720Z.json` |
| Footprint during the two trainings of run 1 (same day) | 2023-12: memory mean 2,248.9 MiB, peak 2,444.9 MiB, CPU mean 392.2 %, peak 505.9 %. 2024-01: memory mean 2,603.6 MiB, peak 2,832.3 MiB, CPU mean 360.6 %, peak 504.4 % | `reports/e2e-20261208/footprint-train-*.json` |
| Idle footprint, core + Airflow + model API | memory mean 1,953.6 MiB, peak 2,061.3 MiB; CPU mean 14.7 % of one core, peak 101.3 % (180 s, 37 sample rounds) | `reports/footprint/footprint-idle-core-airflow-serving-20261208T080836Z.json` |
| Serving start | up command to `/ready` 2.34 s; container start to model loaded 2.41 s; model load 1.52 s; memory 172.3 MiB after ready, 183.9 MiB after the tests (limit 1 GiB) | report `serve`, `latency` |
| Training-serving parity, 2,000 trips of 2024-01 | max abs difference 0.0; 0 above 1e-9 (2,000 identical); API MAE vs true durations 2.5154 min | report `parity` |
| Latency smoke (500 sequential single trips, 50 warm-up) | client p50 25.6 ms, p95 30.9 ms, p99 35.7 ms, mean 26.3 ms; server histogram mean 24.3 ms; 0 errors | report `latency` |
| Reproducibility of v1 from the host (PR10) | 39 of 40 metrics identical, largest relative difference 1.6e-16; booster hash identical to the recorded one; `lineage_mismatches` empty; `git_dirty` recorded `unknown`, current `false`; retraining 315.8 s | report `reproducibility`, `repro-v1-host.json` |
| Drill (a) MLflow down | 20/20 predictions 200 while MLflow was stopped, `/ready` 200, 0 restarts | report `drills` |
| Drill (b) API restart with MLflow down | `/health` 200, `/ready` 503 `loading`, then `retrying` after 100.3 s; state `failed` never seen; ready by itself 28.0 s after MLflow was started; 0 container restarts | report `drills` |
| Drill (c) version 999 | `/ready` 503 `retrying`; `attempts` 5 then 6 (45 s apart); 0 container restarts; log line `model load still failing, retrying`, no `MODEL NOT LOADED` line | report `drills` |

Run 1 of the same day (`reports/e2e-20261208/e2e-20261208T071650Z.json`, same commit and clean
tree) passed 12 of 14 steps. `train-initial` and `train-second` failed only on the check
`same_gate_verdict_as_host`: the new host reference had been stored as the raw training
summaries (`gate.verdict`), while the script reads `gate_verdict`, so the host value was
`null`. The verdicts themselves agreed (`pass` and `reject`). The reference was rewritten in the
expected format (see "Host reference") and the run was repeated from a clean state as run 2.
The issue is in `docs/issues/integration.md`.

### Run of 2026-11-12 on a shared machine, before the review fixes

This table is the run of 2026-11-12. It was measured on a shared machine while other
engineers' jobs were running, before the review fixes (feature-set version 1.0.1, LF-normalised
booster hash, new loader behaviour, MLflow 3.18.0). Where it differs from run 2, run 2 is the
current measurement.

<!-- results:start -->
Final report: `reports/e2e/e2e-20261112T183314Z.json` (all 14 steps `passed`, exit code 0).
It ran on the stack that had already run the chain once, so `train-initial` reused version 1
and `bootstrap` found `@champion` already on version 1. The first, from-scratch container
run of batch 2023-12 (empty registry) is kept in `reports/e2e/manual/`.

| Item | Value | Source |
|---|---|---|
| Training image `mlops-training:0.2.0` at `fcd185c` | first rebuild 70.8 s; no-cache 171.9 s; 376.6 MB content / 1.63-1.64 GB in `docker images` | `build-cold.json` |
| Model API image `mlops-model-api:0.2.0` | no-cache 201.4 s; 244.5 MB content / 1.05 GB | `build-cold.json` |
| Pipeline in the container, 5 months (S3) | ingest 9.6 s, validation 11.4 s, features 9.8 s (incl. `compose run` start-up) | report `pipeline` |
| S3 vs local | raw sha256 equal 5/5; validated tables identical 5/5; feature tables equal except `centroid_distance` (1 ulp, 3,867-4,974 cells per month) | report `s3-parity` |
| Batch 2023-12 in the container (seed 42) | gate pass without champion, version 1 `@challenger`; MAE a 2.668716115371728, RMSE a 4.312259049044433, MAE b 3.384195994803117, MAE B0 4.113162097943934; K* 2996 / 2029 | `manual/train_2023-12.json` |
| Host vs container, batch 2023-12 | all six metrics bit-identical; booster (a) differs only by 2 CR bytes, (b) also by 4,702 last-bit thresholds | `manual/booster_host_vs_container.json` |
| Cost, batch 2023-12 in the container | wall 442.8 s, CPU 1,741.9 s, peak RSS 817.8 MB (process 849.9 MB), 0.00259 kWh (CodeCarbon `cpu_load` mode, 10.9 W CPU; the host used `windows_emi`) | `manual/train_2023-12.json` |
| Batch 2024-01 in the container | gate `reject`: (i) challenger MAE 2.443664 vs limit 2.441923 (margin -0.00174); (ii)-(iv) pass; metrics bit-identical to the host | report `train-second` |
| Cost, batch 2024-01 | wall 739.9 s, CPU 2,344.4 s, peak RSS 726.5 MB, 0.00389 kWh | report `train-second` |
| Footprint during 2024-01 training (PR13) | total memory mean 2,608 MiB, peak 2,940 MiB; CPU mean 358 % (3.58 cores), peak 669 % | `footprint-train-2024-01-*.json` |
| Serving start | up → `/ready` 6.98 s; container start → model loaded 7.37 s; model load 4.11 s; memory 180.8 MiB, after the tests 196.4 MiB (limit 1 GiB) | report `serve` |
| Training-serving parity, 2,000 trips of 2024-01 | max abs difference 0.0; 0 above 1e-9 (2,000 identical); API MAE vs true durations 2.5154 min | report `parity` |
| Latency smoke (500 sequential single trips, 50 warm-up) | p50 74.8 ms, p95 138.9 ms, p99 184.5 ms; server histogram mean 77.8 ms | report `latency` |
| Reproducibility of v1 from the host (PR10) | 40/40 metrics identical (max relative difference 0); lineage: only `data_hashes` differs, and only in `dvc_md5`; `git_dirty` recorded `unknown`, current `true`; the host booster is `0b6bc313…` = the host reference | `repro-v1-host.json` |
| Drill (a) MLflow down | 20/20 predictions 200, `/ready` 200 | report `drills` |
| Drill (b) API restart with MLflow down | `/health` 200, `/ready` 503 `loading` then `failed` after 106 s; no self-recovery 60 s after MLflow returned; ready 3.1 s after a manual restart | report `drills` |
| Drill (c) version 999 | `/ready` 503 `failed` after 5 attempts (~35 s), 0 container restarts, log `MODEL NOT LOADED: service stays alive but /ready returns 503` | report `drills` |

All timings of this November run were taken on a shared machine while other engineers' jobs
were running; the latency numbers in particular vary between runs.
<!-- results:end -->
