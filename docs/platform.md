# Local platform (Docker Compose) — operator notes

Compose project **`mlops`** (`compose/docker-compose.yaml`). Everything it creates is prefixed
`mlops-` / `mlops_` (containers `mlops-<service>-1`, volumes `mlops_postgres-data`,
`mlops_seaweedfs-data`, `mlops_airflow-logs`, network `mlops_default`, images `mlops-mlflow`,
`mlops-training`, `mlops-model-api`).

## Start / stop

Run from the repository root (Git Bash or PowerShell):

```sh
cp compose/.env.example compose/.env                                     # once; fake dev credentials
docker compose -f compose/docker-compose.yaml up -d --wait                # core: postgres, seaweedfs (+bucket job), mlflow
docker compose -f compose/docker-compose.yaml --profile airflow up -d --wait   # + Airflow 3.3 (LocalExecutor)
docker compose -f compose/docker-compose.yaml --profile serving up -d     # + model API (needs MODEL_VERSION in .env)
docker compose -f compose/docker-compose.yaml run --rm trainer info       # training image, one-off job
uv run python scripts/platform_smoke.py                                   # host-side smoke test
docker compose -f compose/docker-compose.yaml --profile airflow down      # stop; data volumes are kept
```

`down -v` deletes the project's volumes (MLflow runs, buckets, Airflow DB) — only use it for a
clean cold start.

## Endpoints (host, loopback only: `127.0.0.1` and `[::1]`)

| Service | URL | Credentials (`compose/.env`) |
|---|---|---|
| MLflow UI / API (artefacts proxied) | http://localhost:5000 | none |
| S3 gateway (SeaweedFS) | http://localhost:8333 | `S3_ACCESS_KEY_ID` / `S3_SECRET_ACCESS_KEY` |
| Airflow UI / REST API | http://localhost:8080 | `AIRFLOW_ADMIN_USER` / `AIRFLOW_ADMIN_PASSWORD` |
| PostgreSQL | localhost:15432 | `POSTGRES_SUPERUSER` (+ per-DB users `mlflow`, `airflow`) |
| Model API (profile `serving`) | http://localhost:8000 | none |

**"healthy" is not "ready".** The model API's container health check (`/health`, in the
Dockerfile and in Compose) is a liveness check: it passes as soon as the process answers, also
while the model is not loaded. Readiness (the model is loaded) is `GET /ready`: 200 when ready,
503 while `loading`, `retrying` or `failed`. Wait for `/ready`, not for `healthy`, before
sending predictions.

Inside the Compose network: `http://mlflow:5000`, `http://seaweedfs:8333`, `postgres:5432`.
Ports are configurable in `compose/.env`. Ports are bound on `[::1]` too because Windows
resolves `localhost` to `::1` first (IPv4-only binding costs ~2 s per new connection).

Buckets (created by the one-shot `create-buckets` job, idempotent): `raw`, `validated`,
`quarantine`, `features`, `reference`, `mlflow-artifacts`, `dvc-store`.

## Client settings

- **MLflow clients**: set `MLFLOW_TRACKING_URI=http://localhost:5000` **and
  `MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD=false`**. MLflow clients (observed with 3.17; the
  project now uses 3.18.0) otherwise download artefacts via presigned S3 URLs that name
  `seaweedfs:8333`, which only resolves inside the Compose network (from the host the download
  hangs in retries). No S3 credentials are needed
  by MLflow clients. All Compose clients (Airflow, trainer, model-api) already set it.
- **Pipeline on S3** (`mlops ...` from the host):
  `MLOPS_STORAGE_KIND=s3`, `MLOPS_S3_ENDPOINT_URL=http://localhost:8333`,
  `MLOPS_S3_ACCESS_KEY_ID`, `MLOPS_S3_SECRET_ACCESS_KEY` (values from `compose/.env`).
  Ingest with `--no-dvc` in S3 mode (DVC tracks the local `data/` copy).
- **DVC remote** (`seaweedfs` → `s3://dvc-store`), credentials in the git-ignored
  `.dvc/config.local`:
  ```sh
  uv run dvc remote modify --local seaweedfs endpointurl http://127.0.0.1:8333
  uv run dvc remote modify --local seaweedfs access_key_id mlops-dev-access-key
  uv run dvc remote modify --local seaweedfs secret_access_key mlops-dev-secret-key-not-for-production
  uv run dvc remote modify --local seaweedfs region us-east-1
  uv run dvc push && uv run dvc status -c
  ```
- **Airflow**: S3 through connection id `mlops_s3` (env `AIRFLOW_CONN_MLOPS_S3`), MLflow through
  env `MLFLOW_TRACKING_URI=http://mlflow:5000`. `dags/` is mounted read-only; new DAGs are
  picked up within 30 s and start paused. Smoke DAG: `platform_smoke`.

## Resource limits (budget 12 GB, brief section 9)

| Group | Service | Memory limit | CPU limit | Runs |
|---|---|---:|---:|---|
| Shared platform | postgres | 768 MiB | 1.0 | always |
| | seaweedfs | 768 MiB | 1.0 | always |
| | mlflow | 1 GiB | 1.0 | always |
| | create-buckets | 256 MiB | 0.5 | one-shot at `up` |
| Sub-system 1 | airflow-apiserver | 1 GiB | 1.0 | profile `airflow` |
| | airflow-scheduler (LocalExecutor, tasks run here, parallelism 4) | 1.5 GiB | 2.0 | profile `airflow` |
| | airflow-dag-processor | 512 MiB | 1.0 | profile `airflow` |
| | airflow-triggerer | 512 MiB | 0.5 | profile `airflow` |
| | trainer (training image) | 1.5 GiB | 4.0 | one-off `run` |
| | airflow-init | 1 GiB | 1.0 | one-shot |
| Sub-system 2 | model-api | 1 GiB | 1.0 | profile `serving` |

Long-running + trainer limits: shared 2.5 GiB (of 4), sub-system 1 5.0 GiB (of 5),
sub-system 2 1 GiB (of 3; 2 GiB left for monitoring later) — 8.5 GiB of 12. One-shot jobs run
before the services they gate and are not counted. Measured usage: `reports/footprint/`
(`uv run python scripts/measure_footprint.py --duration 180 --label idle`).

Idle footprint of the whole stack (core, Airflow and the model API, 180 s, 37 sample rounds,
2026-12-08, after the end-to-end run 2): memory mean 1,953.6 MiB, peak 2,061.3 MiB (sum of the
limits 7,168 MiB); CPU mean 14.74 % of one core, peak 101.33 %. Source:
`reports/footprint/footprint-idle-core-airflow-serving-20261208T080836Z.json`. Per container the
mean memory is mlflow 422.9 MiB, airflow-scheduler 315.0 MiB, airflow-triggerer 310.7 MiB,
airflow-apiserver 256.1 MiB, airflow-dag-processor 224.5 MiB, seaweedfs 180.1 MiB, model-api
172.3 MiB and postgres 72.1 MiB. The earlier measurement of 2026-11-12 (core and Airflow only,
no model API; `footprint-idle-core-airflow-20261112T164539Z.json`) gave memory mean 1,777.6 MiB,
peak 1,880.4 MiB and CPU mean 20.69 %, peak 108.1 %; it was taken before the
review fixes and covers a different set of containers.

## Pinned images

| Image | Tag | Digest |
|---|---|---|
| PostgreSQL | `postgres:17.11-alpine` | `sha256:e5d2edd28b1f8d40a0a6c0c9cdc545b19b56a0d5d88f94bc11a97d970d4700d0` |
| SeaweedFS | `chrislusf/seaweedfs:4.51` | `sha256:f7a49e3f3972ebed5be2ed4befa4a0c68eb7bdddba6e692d42729ceb545134b8` |
| Airflow | `apache/airflow:3.3.2-python3.13` | `sha256:e9982ad3f49a60418622e1baf80c34b0daf3fa5091a336cb5ee61f0cdd189371` |
| Python base (mlflow, training, model-api) | `python:3.13.18-slim` | `sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7` |
| uv | `ghcr.io/astral-sh/uv:0.12.5` | `sha256:e85be844203885286c60ffad8a858d48afb6c5a5c237ca0e67f12e74b8f174b1` |

The Python base digest is the one `docker buildx imagetools inspect python:3.13.18-slim` returned
on 2026-12-07; the tag had moved from the earlier digest `sha256:e48f59cd...ee9ed90`. All three
Dockerfiles use the tag and this digest and the uv tag and digest above (the model-api Dockerfile
as the defaults of its `PYTHON_IMAGE` / `UV_IMAGE` build args).

Built here: `mlops-mlflow:3.18.0` (`docker/mlflow`: mlflow 3.18.0, boto3 1.43.117 and
psycopg2-binary 2.9.13 from `requirements.in`; `requirements.txt` pins all 93 packages with
hashes for Linux and Python 3.13, generated with `uv pip compile --generate-hashes` using the
`uv.lock` versions as constraints, and is installed with `pip install --require-hashes`; the final stage upgrades the Debian packages and removes pip, setuptools and
wheel, like the training and model-api images; MLflow was raised from 3.17.2 to 3.18.0 on
2026-12-07 together with `uv.lock`) and `mlops-training:<version>` (`docker/training/Dockerfile`, build
context = repo root, `uv sync --frozen --extra pipeline`, non-root uid 10001, entrypoint
`mlops`, `--build-arg GIT_COMMIT=$(git rev-parse HEAD)` sets `MLOPS_GIT_COMMIT`).
