# mlops-framework

An end-to-end MLOps framework for continuous training, testing and deployment of a
trip-duration regression model on the NYC TLC **green-taxi** monthly data, using Airflow,
MLflow and Kubernetes (AIN4312 research project). This page is the entry point; the details
are in `docs/`.

## Layout

```
.github/workflows/       ci.yml (lint, tests, image build and scan), release.yml (GHCR, digest pull request)
compose/                 Docker Compose platform: PostgreSQL, SeaweedFS (S3), MLflow; profiles serving, jobs
configs/                 YAML configuration validated with Pydantic
  base.yaml              storage, data source, registry names, zones
  data_contract.yaml     versioned data contract (columns, record rules, tolerances)
  training.yaml          windows, search space, seeds, gate margins
  serving.yaml           API limits, clip range, prediction log
  monitoring.yaml        drift and performance monitoring, tracking, metrics
  promotion.yaml         promotion through pull requests (branches, required check, values file)
dags/                    Airflow DAGs: ingestion, training, monitoring, promotion, cluster_smoke
deploy/                  kind cluster: core manifests (kustomize), Helm charts (model-api, mailpit),
                         Argo CD values and Applications, environment values files (deploy/kind)
docker/                  Dockerfiles of the training and MLflow images
docs/                    operator notes, issue logs per component (docs/issues)
harness/                 evaluation harness: scenario generator, robustness and detection checks,
                         faulty model versions, replay driver (not installed)
monitoring/              Prometheus alert rules with their tests, Grafana dashboards, scrape targets
reports/                 raw outputs of the executed runs that the docs cite
scripts/                 user-run scripts: local CI, platform and cluster bootstrap, smoke tests,
                         end-to-end run, load test, GitOps deployment watch, resource footprint,
                         reproducibility and drift-reference checks, publication of the TLC mirror to the cluster,
                         model-version reset
services/model-api/      FastAPI serving service (uv workspace member)
src/mlops_framework/
  common/                config, storage, months, hashing, lineage, schema, rules, stats, logging
  ingestion/ validation/ features/ profiling/    data path, one function of (month, store) per step
  model/                 category state, feature spec and booster behind one predictor
  training/ registry/    training pipeline, promotion gate, MLflow registry actions
  monitoring/ promotion/ drift and performance, promotion through pull requests
  cli.py                 `mlops` entry point (component CLIs register themselves)
tests/                   unit tests (offline) + synthetic data generator (tests/synth.py)
data/                    working data, git-ignored (raw files tracked by DVC)
```

## Platform and deployment

- **Compose stack** (PostgreSQL, S3 object store, MLflow with a login; optional serving API and
  trainer image): `docker compose -f compose/docker-compose.yaml up -d --wait`, see
  `docs/platform.md`. `uv run python scripts/e2e_compose.py --mirror <dir>` runs the whole chain
  on it (`docs/e2e.md`). Airflow is not part of the Compose stack.
- **Local Kubernetes**: `uv run python scripts/cluster_bootstrap.py` rebuilds the kind cluster
  `mlops` from nothing, including Argo CD (`docs/cluster.md`). Argo CD Applications under
  `deploy/argocd/apps` deploy Airflow, the model API, Argo Rollouts, metrics-server and the
  monitoring stack (Prometheus, Alertmanager, Grafana, Pushgateway, Mailpit for alert e-mails;
  `docs/monitoring-stack.md`). The cluster has one node and the web interfaces use plain HTTP
  on loopback NodePorts. Argo CD, Grafana, Airflow and the S3 gateway ask for credentials;
  MLflow, Prometheus, Mailpit and the model API in the cluster do not (endpoint table in
  `docs/cluster.md`).
- **Pipeline DAGs**: `ingestion`, `training`, `monitoring` and `promotion` run in the cluster's
  Airflow; every heavy step is a pod of the released training image (`docs/airflow.md`,
  `docs/dags.md`, `docs/training.md`).
- **Monitoring**: daily input drift, monthly performance and reference data
  (`docs/monitoring.md`); alert rules and dashboards in `monitoring/`
  (`docs/monitoring-stack.md`).
- **Promotion**: a promotion or revert is a pull request opened by a GitHub App that sets
  `model.version` in `deploy/kind/model-api-values.yaml`; `mlops promotion` has the steps
  (`docs/promotion.md`).
- **Releases of the model API**: Argo Rollouts canary with analysis and an autoscaler
  (`docs/releases.md`). Load test of the API: `scripts/load_test.py` (`docs/load-test.md`).
- **CI**: `.github/workflows/ci.yml` runs on every pull request and on `main`;
  `uv run python scripts/ci_local.py` runs the same stages locally (`docs/ci.md`).
- **Deployment (GitOps)**: a merge to `main` that changes an image input starts
  `release.yml`. It builds, scans and pushes the training and model-api images to GHCR, and a
  pull request writes the new model-api digest into `deploy/kind/model-api-values.yaml`. Argo CD
  in the cluster tracks `main` and rolls that digest out. The served model version is
  `model.version` in the same file. Nobody runs `helm` or `kubectl` to deploy. The image inputs
  are listed under `paths` in `release.yml`; `README.md` is one of them.

## Documentation

| Page | Content |
|---|---|
| `docs/platform.md` | Compose stack, endpoints, MLflow login |
| `docs/cluster.md` | kind cluster, bootstrap, Argo CD, endpoints |
| `docs/airflow.md`, `docs/dags.md` | Airflow in the cluster, the pipeline DAGs and their pods |
| `docs/training.md` | one training run as one command or six stages |
| `docs/monitoring.md` | drift, performance and reference data (`mlops monitoring`) |
| `docs/monitoring-stack.md` | Prometheus, Grafana, alerts, e-mail |
| `docs/promotion.md` | promotion and revert through pull requests |
| `docs/releases.md` | canary release, analysis, autoscaler |
| `docs/replay.md`, `docs/loop-run.md` | replay driver (`python -m harness replay`) and a closed-loop run |
| `docs/detection.md`, `docs/robustness.md` | offline detection tests, robustness checks of the harness |
| `docs/load-test.md` | load test of the model API |
| `docs/final-replay.md` | final replay of 9 and 10 December and the measurements of 10 December |
| `docs/ci.md`, `docs/e2e.md` | CI stages and release, end-to-end run on Compose |
| `docs/issues/` | issue logs per component |
| `docs/commit-map.md` | maps old commit identifiers to the public history |

Raw outputs of every executed run are under `reports/`; the docs name the files they use.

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
`uv run pre-commit install` (ruff, hygiene hooks, gitleaks, actionlint, hadolint).

The evaluation harness runs from the repository root, not through `mlops`:
`uv run python -m harness list | run --all | summary | faults | replay`
(`docs/robustness.md`, `docs/replay.md`).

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

The settings of the GitHub App used for promotion also come from the environment; see
`configs/promotion.yaml` and `docs/promotion.md`.

## Adding a component CLI

Create `src/mlops_framework/<name>/cli.py` with a Typer `app`, where `<name>` is one of
`ingestion, profiling, validation, features, training, registry, monitoring, promotion`. It
appears as `mlops <name> ...` without editing `cli.py`. Keep heavy imports inside command
functions.

## Data

Source: `https://d37ci6vzurychx.cloudfront.net/trip-data/green_tripdata_YYYY-MM.parquet`.
Reference year 2023; stream 2024-01 onwards. The physical schema drifts between years;
`mlops_framework.common.schema.enforce_schema` casts every batch to one canonical schema.

## Licence

Apache License 2.0, see `LICENSE`. The commits made before the public import have new
identifiers; `docs/commit-map.md` maps the identifiers named in older result files.
