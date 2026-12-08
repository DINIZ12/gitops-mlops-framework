# Local platform (Docker Compose) — operator notes

Compose project **`mlops`** (`compose/docker-compose.yaml`). Everything it creates is prefixed
`mlops-` / `mlops_` (containers `mlops-<service>-1`, volumes `mlops_postgres-data`,
`mlops_seaweedfs-data`, network `mlops_default`, images `mlops-mlflow`, `mlops-training`,
`mlops-model-api`). Airflow is not part of the Compose stack: it runs only in the kind cluster
(`docs/airflow.md`; decision D31 of the M3 brief).

## Start / stop

Run from the repository root (Git Bash or PowerShell):

```sh
cp compose/.env.example compose/.env                                     # once; then set your own passwords
docker compose -f compose/docker-compose.yaml up -d --wait                # core: postgres, seaweedfs, mlflow (+ one-shot jobs)
docker compose -f compose/docker-compose.yaml --profile serving up -d     # + model API (needs MODEL_VERSION in .env)
docker compose -f compose/docker-compose.yaml run --rm trainer info       # training image, one-off job
uv run python scripts/platform_smoke.py [--require-model-api]             # host-side smoke test
docker compose -f compose/docker-compose.yaml --profile serving stop      # stop; data volumes are kept
```

`down -v` deletes the project's volumes (MLflow runs and users, buckets) — only use it for a
clean cold start.

One-shot services of the core (each runs at `up` and exits 0): `check-config` (password
lengths, before anything else starts), `create-buckets`, `mlflow-init-users` (after MLflow is
healthy; the trainer and the model API wait for it). `up --wait` returns when
`mlflow-init-users` has started, not when it has finished; its result is the last line of
`docker compose -f compose/docker-compose.yaml logs mlflow-init-users`.

### Upgrade of a stack from before the login (M2 volumes)

Nothing has to be deleted. On the first start with login MLflow adds its authentication tables
to the existing database `mlflow` (own Alembic table `alembic_version_auth`; the tracking tables
and their Alembic version are not changed) and creates the admin user; `mlflow-init-users`
creates the service user and gives it `MANAGE` on every experiment and registered model that
already exists. Runs, model versions, aliases and artefacts stay readable (measured on project
`mlops` on 2026-12-08: `reports/platform-login-20261208/f2-*`). Start it with
`up -d --wait --remove-orphans` once, to remove the stopped containers of the former profile
`airflow`. Left behind, and deleted by nothing: the database `airflow` and the role `airflow` in
PostgreSQL (created by the M2 init script) and the volume `mlops_airflow-logs`. They are unused.
On project `mlops` they stay (decision of 2026-12-08: nothing on that project is deleted without
the owner's request); on another stack they can be removed by hand
(`DROP DATABASE airflow; DROP ROLE airflow;`, `docker volume rm mlops_airflow-logs`).

## Endpoints (host, loopback only: `127.0.0.1` and `[::1]`)

| Service | URL | Credentials (`compose/.env`) |
|---|---|---|
| MLflow UI / API (artefacts proxied) | http://localhost:5000 | `MLFLOW_ADMIN_USER` / `MLFLOW_ADMIN_PASSWORD` (UI, administration); `MLFLOW_SERVICE_USER` / `MLFLOW_SERVICE_PASSWORD` (clients) |
| S3 gateway (SeaweedFS) | http://localhost:8333 | `S3_ACCESS_KEY_ID` / `S3_SECRET_ACCESS_KEY` |
| PostgreSQL | localhost:15432 | `POSTGRES_SUPERUSER` (+ database user `mlflow`) |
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
`quarantine`, `features`, `reference`, `predictions`, `monitoring`, `mlflow-artifacts`,
`dvc-store`. The smoke test checks that all of them exist.

## MLflow login

The tracking server runs MLflow's basic authentication (`mlflow server --app-name=basic-auth`,
the `auth` extra of MLflow 3.18.0; decisions D21 and D30 (6) of the M3 brief). There is no
anonymous access: every request without a valid login gets 401, also the user interface. Only
`/health` (the container health check), `/static` and `/favicon.ico` are open.

| User | Password key | Used by | Rights |
|---|---|---|---|
| `admin` (`MLFLOW_ADMIN_USER`) | `MLFLOW_ADMIN_PASSWORD` | a person in the user interface; administration | admin |
| `mlops-service` (`MLFLOW_SERVICE_USER`) | `MLFLOW_SERVICE_PASSWORD` | trainer, model API, host scripts | not admin; owner (`MANAGE`) of what it creates; `MANAGE` on every experiment and registered model that existed when `mlflow-init-users` last ran; `READ` (default permission) on the rest |

- Passwords and `MLFLOW_FLASK_SECRET_KEY` (Flask session and CSRF key, required by MLflow for
  the login app) need 12 characters or more. `check-config` stops the start otherwise, with a
  message that names the key, not the value. Any character is allowed (see "No password in a
  string").
- The admin user is created by MLflow from `MLFLOW_ADMIN_PASSWORD` on the first start with login
  only. Changing the key later changes nothing; change the password with the
  `2.0/mlflow/users/update-password` endpoint (or `mlflow.server.get_app_client("basic-auth",
  tracking_uri=...).update_user_password(...)`) and then the key.
- `mlflow-init-users` (idempotent; run it again with
  `docker compose -f compose/docker-compose.yaml run --rm --no-deps mlflow-init-users`) creates
  the service user when it is missing, sets its password to `MLFLOW_SERVICE_PASSWORD` when a
  login with that password is refused, and grants the rights above. It prints one JSON line
  (`user`: `created` | `unchanged` | `password_updated`, counts per resource type, `changed`).
- Limit: MLflow 3.18.0 marks its login app as experimental ("This feature is still
  experimental" in the log at every start). It is used as it is (accepted on 2026-12-08).
- `users/list` is allowed for every logged-in user (MLflow lists the user names for the
  reviewer assignment of its UI; it gives no rights). The administration calls `users/create`,
  `users/delete` and `users/update-admin` are refused to the service user (403); the smoke test
  checks this.

### Running `uv run mlops ...` on the host against the stack

The MLflow client reads the login from its own variables. Set them in the shell for the
command only, with the values of `compose/.env` (they are never written into a URL):

```sh
# Git Bash
export MLFLOW_TRACKING_USERNAME=mlops-service
read -rs MLFLOW_TRACKING_PASSWORD && export MLFLOW_TRACKING_PASSWORD   # paste MLFLOW_SERVICE_PASSWORD
export MLOPS_MLFLOW_TRACKING_URI=http://127.0.0.1:5000 MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD=false
uv run mlops registry show
```

```powershell
# PowerShell
$env:MLFLOW_TRACKING_USERNAME = "mlops-service"
$env:MLFLOW_TRACKING_PASSWORD = Read-Host -MaskInput "MLFLOW_SERVICE_PASSWORD"
$env:MLOPS_MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"; $env:MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD = "false"
uv run mlops registry show
```

`scripts/platform_smoke.py`, `scripts/e2e_compose.py` and `scripts/check_reproducibility.py`
read the service login from `compose/.env` themselves (`scripts/compose_env.py`) and pass it
only in the environment of their own MLflow client and of the processes they start. A login
already set in `MLFLOW_TRACKING_USERNAME` / `MLFLOW_TRACKING_PASSWORD` wins.

### No password in a string

No password, key or token of the stack is pasted into a URI, a shell string, an SQL string or a
JSON document (decision D25; issue O6 in `docs/issues/platform.md`). Each one reaches its
service as its own environment value, and a program reads it:

| Value | Consumer | How |
|---|---|---|
| `MLFLOW_DB_PASSWORD` (and user, database) | MLflow server | `docker/mlflow/start_mlflow.py` builds the backend-store address with every part percent-encoded and hands it to `mlflow server` in `MLFLOW_BACKEND_STORE_URI`; the same address goes into the authentication configuration file (`%` doubled for Python's `configparser`), named in `MLFLOW_AUTH_CONFIG_PATH`. No secret is on a command line (`docker top` shows none). |
| `MLFLOW_DB_PASSWORD` | PostgreSQL init (`compose/postgres/init-databases.sh`) | psql reads it with `\getenv` and quotes it itself (`:'db_password'`); it is neither in the SQL text nor on the psql command line |
| `POSTGRES_SUPERUSER_PASSWORD` | PostgreSQL image | `POSTGRES_PASSWORD` environment value |
| `S3_SECRET_ACCESS_KEY` | SeaweedFS, MLflow, bucket job, trainer | environment values (`AWS_SECRET_ACCESS_KEY`, `MLOPS_S3_SECRET_ACCESS_KEY`) |
| `MLFLOW_ADMIN_PASSWORD`, `MLFLOW_FLASK_SECRET_KEY` | MLflow server | `MLFLOW_AUTH_ADMIN_PASSWORD`, `MLFLOW_FLASK_SERVER_SECRET_KEY` environment values |
| `MLFLOW_SERVICE_PASSWORD` | trainer, model API, `mlflow-init-users` | `MLFLOW_TRACKING_PASSWORD` / `MLFLOW_SERVICE_PASSWORD` environment values; the init job sends it in a JSON request body built by the HTTP library |

Values with special characters go in single quotes in `compose/.env`, with `\'` for a single
quote inside (`compose/.env.example`). Verified on 2026-12-08 with a test project whose every
password and key contained `@ : / % # ? $ & ' " \` and a space: the stack started and the smoke
test passed (`reports/platform-login-20261208/f1-*`). `tests/platform/test_platform_files.py`
fails when a password, key or token is interpolated into a larger string of the Compose file.

## Client settings

- **MLflow clients**: set `MLFLOW_TRACKING_URI=http://localhost:5000`, the login (see "MLflow
  login") **and `MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD=false`**. MLflow clients (observed with 3.17; the
  project now uses 3.18.0) otherwise download artefacts via presigned S3 URLs that name
  `seaweedfs:8333`, which only resolves inside the Compose network (from the host the download
  hangs in retries). No S3 credentials are needed
  by MLflow clients. All Compose clients (trainer, model-api) already set it.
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

## Resource limits (budget 12 GB, brief section 9)

| Group | Service | Memory limit | CPU limit | Runs |
|---|---|---:|---:|---|
| Shared platform | postgres | 768 MiB | 1.0 | always |
| | seaweedfs | 768 MiB | 1.0 | always |
| | mlflow | 1 GiB | 1.0 | always |
| | check-config | 128 MiB | 0.5 | one-shot at `up` |
| | create-buckets | 256 MiB | 0.5 | one-shot at `up` |
| | mlflow-init-users | 384 MiB | 0.5 | one-shot at `up` |
| Sub-system 1 | trainer (training image) | 1.5 GiB | 4.0 | one-off `run` |
| Sub-system 2 | model-api | 1 GiB | 1.0 | profile `serving` |

Long-running + trainer limits: shared 2.5 GiB (of 4), sub-system 1 1.5 GiB (of 5; Airflow
runs in the cluster), sub-system 2 1 GiB (of 3) — 5.0 GiB of 12. One-shot jobs run before the
services they gate and are not counted. Measured usage: `reports/footprint/`
(`uv run python scripts/measure_footprint.py --duration 180 --label idle`).

The idle footprints below were measured while the stack still had the Airflow profile (it was
removed later on 2026-12-08); they are kept as recorded. Idle footprint of the whole stack
(core, Airflow and the model API, 180 s, 37 sample rounds, 2026-12-08, after the end-to-end
run 2): memory mean 1,953.6 MiB, peak 2,061.3 MiB (sum of the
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
| Airflow (CI DAG check and the cluster; not in Compose) | `apache/airflow:3.3.2-python3.13` | `sha256:e9982ad3f49a60418622e1baf80c34b0daf3fa5091a336cb5ee61f0cdd189371` |
| Python base (mlflow, training, model-api) | `python:3.13.18-slim` | `sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7` |
| uv | `ghcr.io/astral-sh/uv:0.12.5` | `sha256:e85be844203885286c60ffad8a858d48afb6c5a5c237ca0e67f12e74b8f174b1` |

The Python base digest is the one `docker buildx imagetools inspect python:3.13.18-slim` returned
on 2026-12-07; the tag had moved from the earlier digest `sha256:e48f59cd...ee9ed90`. All three
Dockerfiles use the tag and this digest and the uv tag and digest above (the model-api Dockerfile
as the defaults of its `PYTHON_IMAGE` / `UV_IMAGE` build args).

Built here: `mlops-mlflow:3.18.0` (`docker/mlflow`: mlflow 3.18.0 with its `auth` extra
(Flask-WTF 1.3.0, WTForms 3.3.2), boto3 1.43.117 and psycopg2-binary 2.9.13 from
`requirements.in`; the image also holds `start_mlflow.py` (Compose start path, see "No password
in a string"), `init_mlflow_users.py` and `create_buckets.py`; its default entrypoint `mlflow`
is the start path of the kind manifests, unchanged; `requirements.txt` pins all 95 packages with
hashes for Linux and Python 3.13, generated with `uv pip compile --generate-hashes` using the
`uv.lock` versions as constraints, and is installed with `pip install --require-hashes`; the final stage upgrades the Debian packages and removes pip, setuptools and
wheel, like the training and model-api images; MLflow was raised from 3.17.2 to 3.18.0 on
2026-12-07 together with `uv.lock`) and `mlops-training:<version>` (`docker/training/Dockerfile`, build
context = repo root, `uv sync --frozen --extra pipeline`, non-root uid 10001, entrypoint
`mlops`, `--build-arg GIT_COMMIT=$(git rev-parse HEAD)` sets `MLOPS_GIT_COMMIT`).
