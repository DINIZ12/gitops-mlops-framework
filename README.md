# mlops-framework

An end-to-end MLOps framework for continuous training, testing and deployment of a
trip-duration regression model on the NYC TLC **green-taxi** monthly data, using Airflow,
MLflow and Kubernetes (AIN4312 research project, milestone M2).

## Layout

```
configs/                 YAML configuration validated with Pydantic
  base.yaml              storage, data source, registry names, zones
  data_contract.yaml     versioned data contract (columns, record rules, tolerances)
  training.yaml          windows, search space, seeds, gate margins
  serving.yaml           API limits, clip range, prediction log
src/mlops_framework/
  common/                config, storage, months, hashing, lineage, schema, rules, stats, logging
  cli.py                 `mlops` entry point (component CLIs register themselves)
services/model-api/      FastAPI serving service (uv workspace member)
tests/                   unit tests (offline) + synthetic data generator (tests/synth.py)
docs/issues/             issue logs per component
data/                    working data, git-ignored (raw files tracked by DVC)
```

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13 (uv installs it if missing).

```sh
uv sync --all-extras --all-packages      # one .venv with the pipeline extra, model-api and dev tools
uv run pytest -q                         # offline unit tests
uv run mlops info                        # versions, config paths, storage root, git commit
```

Integration tests need real data and are skipped by default. Point `TLC_MIRROR` at a
directory with the TLC layout (`trip-data/green_tripdata_YYYY-MM.parquet`, `misc/...`):

```sh
TLC_MIRROR=/path/to/tlc_mirror uv run pytest -q -m integration
```

Quality checks: `uv run ruff check .`, `uv run ruff format --check .`,
`uv run pre-commit install` (ruff, hygiene hooks, gitleaks).

## Configuration

The config directory is `$MLOPS_CONFIG_DIR` or `<repo>/configs`. Storage and MLflow can be
overridden from the environment (credentials only come from the environment):

| Variable | Overrides |
|---|---|
| `MLOPS_STORAGE_KIND` | `storage.kind` (`local` or `s3`) |
| `MLOPS_STORAGE_ROOT` | `storage.root` (local data directory) |
| `MLOPS_S3_ENDPOINT_URL`, `MLOPS_S3_REGION` | S3 endpoint and region |
| `MLOPS_S3_ACCESS_KEY_ID`, `MLOPS_S3_SECRET_ACCESS_KEY` | S3 credentials |
| `MLOPS_MLFLOW_TRACKING_URI` | `mlflow.tracking_uri` |
| `MLOPS_LOG_LEVEL` | log level of the CLI |
| `MLOPS_GIT_COMMIT` | commit reported when no git repository is available (images) |

## Adding a component CLI

Create `src/mlops_framework/<name>/cli.py` with a Typer `app`, where `<name>` is one of
`ingestion, profiling, validation, features, training, registry`. It appears as
`mlops <name> ...` without editing `cli.py`. Keep heavy imports inside command functions.

## Data

Source: `https://d37ci6vzurychx.cloudfront.net/trip-data/green_tripdata_YYYY-MM.parquet`.
Reference year 2023; stream 2024-01 onwards. The physical schema drifts between years;
`mlops_framework.common.schema.enforce_schema` casts every batch to one canonical schema.

## Licence

Apache License 2.0, see `LICENSE`. The commits made before the public import have new
identifiers; `docs/commit-map.md` maps the identifiers named in older result files.
