# End-to-end check on the Compose platform

`scripts/e2e_compose.py` runs the whole M2 chain on the local Docker Compose stack (project
`mlops`) with one command. It covers raw month → data contract → features → LightGBM →
promotion gate → MLflow registry → FastAPI serving, and writes one JSON report with every
check and measurement: `reports/e2e/e2e-<UTC timestamp>.json`.

## Run it

From the repository root (Git Bash or PowerShell). The mirror is a directory with the TLC
layout (`trip-data/green_tripdata_YYYY-MM.parquet`). It is mounted read-only into the trainer
container.

```sh
uv sync --all-extras --all-packages
uv run python scripts/e2e_compose.py --mirror "<path to tlc_mirror>"
```

The exit code is 0 when every check passed and 1 otherwise. The report is rewritten after
every step, so a run that stops half-way still leaves a readable report.

| Option | Meaning |
|---|---|
| `--steps a,b` / `--skip a,b` | run only / leave out some steps (always in the canonical order) |
| `--resume reports/e2e/e2e-<ts>.json` | continue that report; steps already `passed` are skipped (unless named in `--steps`) |
| `--mirror DIR` | TLC mirror (default `$TLC_MIRROR`); needed by the `pipeline` step only |
| `--reference FILE` | Windows host reference (default `reports/e2e/host_reference.json`) |
| `--seed`, `--parity-n`, `--latency-n`, `--warmup-n` | 42, 2000, 500, 50 |
| `--out-dir DIR` | where the report and its side files go (default `reports/e2e`) |

### Clean state

The script never deletes volumes. For the final numbers from a clean state, delete the
project's volumes first, then run the script. This removes all MLflow runs, buckets and the
Airflow database of the project `mlops`, so only do it on purpose:

```sh
docker compose -f compose/docker-compose.yaml --profile airflow --profile serving --profile jobs down -v
uv run python scripts/e2e_compose.py --mirror "<path to tlc_mirror>"
```

The script also works on a stack that already ran the chain. When a registered version of
batch 2023-12 with the same seed already exists, `train-initial` reuses it, and does not
train a duplicate (the gate would compare the duplicate with itself). It then compares that
version's logged metrics with the host reference. `bootstrap` does nothing when `@champion`
already points at that version. `train-second` always trains, so the footprint is always
measured during a real container training run.

## Steps

| Step | What it does | Main checks |
|---|---|---|
| `stack` | creates `compose/.env` from `.env.example` if it is missing; `up -d --wait` core + Airflow profile | every container `healthy` |
| `build-trainer` | `docker compose build trainer` with `GIT_COMMIT` = full `git rev-parse HEAD` | image label `org.opencontainers.image.revision` = HEAD |
| `pipeline` | in the trainer container (S3 storage): `ingestion ingest --no-dvc` from the read-only mirror, `validation run`, `features build` for 2023-09 .. 2024-01 | exit codes, five feature tables |
| `s3-parity` | host side: sha256 of each raw object in S3 vs `data/raw`; S3 validated and feature tables vs `data/` | sha256 equal; tables equal (see below) |
| `train-initial` | `training run --batch 2023-12 --seed 42` in the container, footprint sampled | gate `pass` without champion, new version `@challenger`, metrics vs host within 1 % |
| `bootstrap` | `registry bootstrap-champion --version <initial>` in the container | exit 0 (or champion already on that version) |
| `train-second` | `training run --batch 2024-01` in the container, footprint sampled | champion compared; same gate verdict as on the host; PR13 limits |
| `build-api` | `docker compose build model-api` with `GIT_COMMIT`, `IMAGE_TAG`, `BUILD_DATE` | revision label = HEAD |
| `serve` | `up -d --no-deps --force-recreate model-api` with `MODEL_VERSION=<initial>` | `/ready` 200; `/version` shows that version |
| `parity` | 2,000 seeded trips of the 2024-01 evaluation population → `POST /v1/predict` (batches of 100); `prediction_raw` from the prediction log vs the registered model offline on the stored feature rows | no difference above 1e-9 |
| `latency` | 50 warm-up + 500 sequential single-trip requests (one keep-alive client) | no errors; server histogram counted all 500 |
| `reproducibility` | `scripts/check_reproducibility.py --version <initial>` on the host (local `data/`, MLflow `http://127.0.0.1:5000`) | only expected lineage mismatches; PR10 (all metrics within 1 %) |
| `drills` | (a) stop MLflow while serving; (b) restart the API while MLflow is down, wait for `/ready` state `retrying`, start MLflow again and wait for `/ready` 200 without restarting the API container; (c) start the API with version 999 and poll `/ready` twice | (b) `/ready` 503 `retrying`, never `failed`; ready by itself, the seconds from MLflow start to `/ready` 200 are recorded, and a needed restart fails the check; (c) `/ready` 503 `retrying`, `attempts` grows between two polls, 0 container restarts, no `MODEL NOT LOADED` line |
| `restore` | core + Airflow + model API with the initial version, all healthy | every container `healthy` |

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
- `reports/e2e/host_reference.json`: the Windows host reference runs (input, not output).

## How to read some results

- **S3 vs local feature tables.** `equal` means bit-identical. `equal_within_tolerance`
  also accepts float columns whose relative difference is at most 1e-12. The check uses
  the second one, because `centroid_distance` differed in the last bit between Windows and
  Linux (`np.hypot`, see `docs/issues/integration.md`). `differing_columns` lists every
  column that is not bit-identical. Since feature-set version 1.0.1 the distance is computed
  without `hypot` (`docs/issues/features.md`), so the tables are expected to be bit-identical;
  the recorded run below predates that change and has not been repeated.
- **Host vs container training.** The metrics are compared exactly and against PR10's 1 %.
  The `booster_sha256` fields are computed over the model text with CRLF and CR turned into
  LF (`common.lineage.model_text_sha256`), so a Windows host and a Linux container give the
  same value for the same model; the stored `booster.txt` is not changed. Host references
  recorded before this change hold the hash of the raw bytes: for such a reference the
  values differ by the CRLF bytes (see the issue log) until it is recorded again.
- **Reproducibility lineage.** In S3 mode the raw months are ingested with `--no-dvc`, so the
  `data_hashes` tag of a version trained in the container has `dvc_md5: null`, while the
  host's local copy has a DVC md5. The step accepts this mismatch only when sha256, rows
  and version are equal for every month (`dvc_md5_only`). `git_dirty` is `unknown` inside the
  image (no `.git`) and is reported, not compared. Since the data-path review fixes,
  `check_reproducibility.py` compares only the recorded `sha256` with the hash recomputed
  from each raw file (and checks the chain raw file -> validated batch -> feature table), so
  a difference in `dvc_md5` alone is no longer a lineage mismatch; the run recorded below
  predates that change.
- **Drills (current logic, not yet run).** The report fields of drill (b) are
  `seconds_restart_to_retrying`, `seconds_mlflow_start_to_ready` (clock starts when the
  MLflow container has been started), `recovered_without_restart` and the restart counts
  before and after; checks `b_ready_503_retrying_while_mlflow_down` and
  `b_recovers_without_restart`. Drill (c) records `attempts_first` and `attempts_second`
  (45 s apart); checks `c_retrying_503`, `c_attempts_grow`, `c_no_restarts` and
  `c_logged_retrying_not_final`. The paragraph and the table row below describe the
  measurements taken before the loader change; they have not been repeated.
- **Drills (measured before the loader change).** (a) The API keeps serving from memory when MLflow is down. (b) The API retries
  the model load (5 attempts, backoff 2-30 s) and then stays alive with `/ready` = 503 and
  state `failed`. It did not retry again after that, so it needed a restart once MLflow was
  back. (c) A missing version behaved like (b): no crash loop and no container restarts; the
  log line was `MODEL NOT LOADED: service stays alive but /ready returns 503`. These
  measurements predate the review fix: since then temporary errors (including a missing
  version) are retried without limit and the state after 5 failures is `retrying`; only a
  configuration error ends in `failed` with the `MODEL NOT LOADED` line.
- **Latency.** This is a smoke measurement only (one sequential client). Requirement PR1
  (load test at 50 requests/s) is later work.

## Results

See the newest `reports/e2e/e2e-<ts>.json`. The numbers of the M2 integration run are
summarised below; they were measured on a shared machine while other jobs were running.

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

All timings were taken on a shared machine while other engineers' jobs were running; the
latency numbers in particular vary between runs.
<!-- results:end -->
