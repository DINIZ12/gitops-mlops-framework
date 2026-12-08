# Issue log — platform (Docker Compose stack, images, smoke DAG, footprint)

### MLflow server never became healthy with 2 uvicorn workers under a 1-CPU limit
- Stage: implementation / compose.mlflow
- Detected: first `docker compose -f compose/docker-compose.yaml up -d --wait` ended with `container mlops-mlflow-1 is unhealthy` after 70.3 s; the log showed `Child process [29] died`, `Child process [30] died` in a loop and the container restarted once (exit 0, not OOM).
- Cause: with `--workers=2` MLflow 3.17 runs uvicorn's multiprocess supervisor; importing MLflow in parent + 2 workers under `cpus: 1.0` took about 11 s, and the supervisor kept killing and respawning workers, so `/health` was never answered in time.
- Resolution: `--workers=1` (single in-process uvicorn) in `compose/docker-compose.yaml`; `init: true` added so tini forwards SIGTERM.
- Verification: cold start from empty volumes `up -d --wait` -> `exit 0 after 26.9 s`, `mlops-mlflow-1 restarts=0`, healthy.

### MLflow server used ~1 GiB of its 1 GiB limit while idle (GenAI job runner)
- Stage: implementation / compose.mlflow
- Detected: `docker stats` showed `mlops-mlflow-1 1013MiB / 1GiB`; the process list inside the container showed 7 `huey_consumer` processes of 179–192 MiB RSS each plus `mlflow.server.jobs._job_runner`.
- Cause: MLflow 3.17 starts a server-side job executor (huey consumers for GenAI scoring/periodic tasks) by default whenever the backend store is a database (`MLFLOW_SERVER_ENABLE_JOB_EXECUTION` defaults to true). This project does not use those jobs.
- Resolution: `MLFLOW_SERVER_ENABLE_JOB_EXECUTION: "false"` in the mlflow service environment.
- Verification: after recreation `docker stats` -> `mlops-mlflow-1 349.1MiB / 1GiB`; idle footprint run (200 s) mean 380.6 MiB, peak 380.6 MiB.

### Artefact download from the host hung: MLflow 3.17 clients follow presigned URLs naming the in-network S3 host
- Stage: implementation / compose.mlflow (client behaviour)
- Detected: `uv run python scripts/platform_smoke.py` did not finish within 300 s; the server log showed `GET /api/2.0/mlflow-artifacts/presigned/1/<run>/artifacts/smoke/hello.txt 200` repeated every ~80 s and `GET /api/3.0/mlflow/server-info` returned `"multipart_downloads_enabled": true`; the presigned response was `{"url": "http://seaweedfs:8333/mlflow-artifacts/1/...`.
- Cause: with `--serve-artifacts` and an S3 destination the server advertises multipart downloads (its S3 repository implements `MultipartDownloadMixin`), and since 3.17 the client then downloads through a presigned S3 URL instead of the proxy. The URL uses the server's `MLFLOW_S3_ENDPOINT_URL` (`seaweedfs:8333`), which the Windows host cannot resolve; the client retries with backoff instead of failing. There is no server-side switch; the client switch is `MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD`.
- Resolution: `MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD=false` is set for every MLflow client in Compose (Airflow, trainer, model-api) and by `scripts/platform_smoke.py`; documented in `docs/platform.md`. Host-side code of other components must set it too (reported to the orchestrator).
- Verification: `uv run python scripts/platform_smoke.py` -> `PASS mlflow_run_artifact_proxy ... artifact_bytes: 48`, `PASS artifact_in_bucket ... bytes: 48`, `platform smoke: OK`.

### Every new connection to `localhost:<port>` from Windows took ~2 s
- Stage: implementation / compose.ports
- Detected: first smoke run reported `mlflow_http ... seconds: 4.31` for two GETs; timing `requests.get` gave `localhost 2.032` s vs `127.0.0.1 0.003` s.
- Cause: Windows resolves `localhost` to `::1` first; the ports were only published on `127.0.0.1`, so each connection waited for the IPv6 attempt to fail before falling back to IPv4. `configs/base.yaml` uses `http://localhost:5000` / `:8333`.
- Resolution: every published port is also bound on `[::1]` (still loopback only), e.g. `"[::1]:${MLFLOW_HOST_PORT:-5000}:5000"`.
- Verification: `docker port mlops-mlflow-1` -> `127.0.0.1:5000` and `[::1]:5000`; smoke `mlflow_http ... seconds: 0.21`.

### `mlflow.log_text` writes CRLF on Windows, so the stored artefact differs from the logged string
- Stage: implementation / scripts.platform_smoke
- Detected: first passing smoke run reported `artifact_bytes: 48` for the string but `bytes: 49` for the object in the `mlflow-artifacts` bucket; the text comparison still passed because `read_text` folds CRLF.
- Cause: `log_text` writes a temporary file in text mode, which on Windows translates `\n` to `\r\n` before upload.
- Resolution: the smoke test logs a binary file with `log_artifact`, compares bytes after download and checks the bucket object size equals the logged size.
- Verification: smoke -> `artifact_bytes: 48` and bucket `bytes: 48`, `platform smoke: OK`.

### Airflow triggerer peaked at 375.7 of 384 MiB while idle
- Stage: implementation / compose.airflow
- Detected: idle footprint (200 s, 41 rounds): `mlops-airflow-triggerer-1 ... mem peak 375.7 MiB, limit 384.0`.
- Cause: the triggerer healthcheck runs `airflow jobs check` inside the container every 60 s, a second Python process that imports Airflow (~120 MiB) on top of the ~250 MiB triggerer.
- Resolution: triggerer limit raised to 512M.
- Verification: `docker inspect mlops-airflow-triggerer-1 --format '{{.HostConfig.Memory}}'` -> `536870912`; container healthy; loaded footprint below.

### `docker compose down` once failed to stop the MLflow container
- Stage: implementation / compose.mlflow
- Detected: `docker compose ... down -v` printed `Error response from daemon: cannot stop container: ce65d0b6a535...: tried to kill container, but did not receive an exit event`; the volumes were not removed.
- Cause: not confirmed. The container ran `mlflow` (which spawns uvicorn) directly as PID 1 without an init process; Docker Desktop did not receive the exit event.
- Resolution: `init: true` on the mlflow service (tini as PID 1, signal forwarding and reaping).
- Verification: the two later runs, `down -v` (4.6 s, all volumes removed) and `--profile airflow down` (exit 0 in 5.7 s), completed without error; one occurrence only, so the cause stays unconfirmed.

### Footprint script lost a whole sample round when one container disappeared
- Stage: implementation / scripts.measure_footprint
- Detected: independent review. `docker stats --no-stream <names>` exits non-zero for the whole call when one named container is gone, and the script then silently dropped every sample of that round.
- Cause: the names from `docker ps` were passed to `docker stats`; a container that stopped in between made the call fail, and the failure was not reported or counted.
- Resolution: `docker stats` is called without names and only wanted names are kept; the report records `rounds_attempted` and `rounds_successful`, and stderr of a failed round is printed.
- Verification: `tests/platform/test_platform_files.py::test_sample_round_*` and `test_measure_counts_attempted_and_successful_rounds` (fail on the old code, pass now).

### Footprint "limit" columns counted the host's total memory for containers without a limit
- Stage: implementation / scripts.measure_footprint
- Detected: independent review. `docker stats` reports the host's memory as the limit of a container without one, and the script added it to the limit sum.
- Cause: no distinction between a real limit and the host total.
- Resolution: a limit at or above the Docker host `MemTotal` (with a 0.1 % tolerance, because `docker stats` prints 4 significant digits) is reported as `none` and left out of `mem_limit_sum_mib`; `containers_without_limit` counts them.
- Verification: `test_limit_at_or_above_host_memory_means_no_limit`.

### Compose built the model-api image without provenance build args (already fixed at the start of this work)
- Stage: implementation / compose
- Detected: independent review: `/version` would report `git_commit` `unknown` and `image_tag` `dev`.
- Cause: not reproducible at commit f33bef3: `compose/docker-compose.yaml` already passes `GIT_COMMIT`, `IMAGE_TAG` and `BUILD_DATE` (from `MLOPS_GIT_COMMIT`, `MLOPS_VERSION`, `MLOPS_BUILD_DATE`, the variables `scripts/e2e_compose.py` sets), and `/version` of a freshly built image shows the commit.
- Resolution: no code change; `test_model_api_build_passes_the_provenance_args` now guards it.
- Verification: the test passes. (Observed separately: a `docker run -e MODEL_SOURCE=dummy mlops-model-api:ci` built by `ci_local.py` with no build args reports `image_tag` `dev`, as expected without args.)

### Compose pastes passwords and the S3 secret unescaped into a URL and a JSON document
- Stage: implementation / compose
- Detected: independent review.
- Cause: `MLFLOW_DB_PASSWORD`, `AIRFLOW_DB_PASSWORD` and `S3_SECRET_ACCESS_KEY` are substituted without escaping into a SQLAlchemy URL and a JSON connection document.
- Resolution: documented in `compose/.env.example` and `deploy/.env.example`: only letters, digits, `-` and `_` are allowed. No code change.
- Verification: `test_env_examples_document_the_password_character_set`.

### Open part of O6 on Compose closed: no password interpolated into a string (D25)
- Stage: M3 / compose (work package P3a)
- Detected: the open part of issue O6 (entry above; decision D25 of the M3 brief). A search of `compose/docker-compose.yaml` and every file it mounts or runs (`compose/postgres/init-databases.sh`, `docker/mlflow/*.py`) on 2026-12-08 found three places: (1) `--backend-store-uri=postgresql+psycopg2://${MLFLOW_DB_USER}:${MLFLOW_DB_PASSWORD}@postgres:5432/${MLFLOW_DB_NAME}` on the MLflow command line (a URI, and the password visible in the process list); (2) `AIRFLOW__DATABASE__SQL_ALCHEMY_CONN` with `${AIRFLOW_DB_PASSWORD}` in a URI; (3) `AIRFLOW_CONN_MLOPS_S3` with `${S3_ACCESS_KEY_ID}` and `${S3_SECRET_ACCESS_KEY}` in a JSON document. The PostgreSQL init script already used psql variables, but passed the password with `-v db_password=...` on the psql command line.
- Cause: values were substituted by Compose into larger strings without escaping.
- Resolution: (1) `docker/mlflow/start_mlflow.py` builds the address from separate environment values with every part percent-encoded and hands it to `mlflow server` in `MLFLOW_BACKEND_STORE_URI` (the authentication configuration file gets the same address with `%` doubled for `configparser`); (2) and (3) disappeared with the profile `airflow` (D31); the init script reads name and password with psql `\getenv`. The character limit was removed from `compose/.env.example`; `tests/platform/test_platform_files.py::test_no_secret_is_interpolated_into_a_larger_string` fails when a password, key or token is part of a larger string of the Compose file. The limit stays in `deploy/.env.example`, because the kind manifest `deploy/core/mlops-core/mlflow.yaml` still builds the URI with `$(MLFLOW_DB_PASSWORD)` (work package P3b).
- Verification: test project `mlops-logintest` with fresh volumes, every password and key (`POSTGRES_SUPERUSER_PASSWORD`, `MLFLOW_DB_PASSWORD`, `S3_SECRET_ACCESS_KEY`, `MLFLOW_ADMIN_PASSWORD`, `MLFLOW_SERVICE_PASSWORD`, `MLFLOW_FLASK_SECRET_KEY`) containing `@ : / % # ? $ & ' " \` and a space: `up -d --wait` exit 0, `scripts/platform_smoke.py` `"ok": true`, `docker top` of the MLflow container shows no password or key, raw or encoded (`reports/platform-login-20261208/f1-*`); unit tests `tests/platform/test_mlflow_login.py` (round trip through SQLAlchemy's `make_url` and `configparser`).

### Smoke test died with UnicodeEncodeError when its stdout was piped
- Stage: M3 / scripts.platform_smoke
- Detected: `uv run python scripts/platform_smoke.py --env-file <test env> --json > smoke.json` on 2026-12-08: `mlflow_run_artifact_proxy fail ... UnicodeEncodeError: 'charmap' codec can't encode character '\U0001f3c3'`.
- Cause: at the end of a run on an HTTP tracking server MLflow prints "🏃 View run ..." to stdout; a piped stdout on Windows uses the ANSI code page (the same cause as the `check_reproducibility.py` entry in `docs/issues/integration.md`). The script did not set `MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT`.
- Resolution: the script sets `MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT=true` (unless already set) before the first MLflow call.
- Verification: the same command -> exit 0, `"ok": true` (`reports/platform-login-20261208/f1-testproject-smoke.json`).

### The service user may list the MLflow users
- Stage: M3 / scripts.platform_smoke (MLflow 3.18.0 login)
- Detected: first smoke run against the login: `service_user_not_admin fail ... users/list as service user: HTTP 200, expected 403`.
- Cause: in MLflow 3.18.0 `validate_can_list_users` lets every logged-in user that may create in the workspace list the users (code comment: the reviewer-assignment UI needs the roster; listing grants no access). It is not an administration call; the expectation of the check was wrong.
- Resolution: the check tests `users/create`, `users/delete` (of a user that does not exist) and `users/update-admin` instead, which are admin-only; `docs/platform.md` says that `users/list` is open to logged-in users.
- Verification: smoke `service_user_not_admin pass ... users_delete: 403, users_create: 403, users_update_admin: 403`; `admin_user pass ... admin_create_user: 200, admin_delete_user: 200` (`f1-testproject-smoke.json`, `f2-mlops-smoke.json`).

### `up --wait` returned while `mlflow-init-users` was still running
- Stage: M3 / compose
- Detected: on the test project, `up -d --wait` printed `Container mlops-logintest-mlflow-init-users-1  Healthy` and returned (exit 0) while the job was still running (`ps -a`: `mlflow-init-users running Up 1 second`).
- Cause: for a service without a health check Compose's `--wait` waits for the running state, not for the exit of a one-shot job. Services that depend on it with `service_completed_successfully` (trainer, model API) do wait.
- Resolution: `scripts/e2e_compose.py` runs `docker wait mlops-mlflow-init-users-1` before it reads the exit codes of the one-shot jobs and the job's summary; `docs/platform.md` says where to read the job's result.
- Verification: `docker wait` returned `0` and the job's summary line was in its log on both projects (`f1-testproject-init-users.txt`, `f2-mlops-init-users.txt`).
