# model-api

FastAPI service that serves one pinned version of the trip-duration model
(report SR2.6, Sections 3.2.2 and 5.5; requirement FR8).

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| POST | `/v1/predict` | `{"trips": [...]}` with 1-100 trips -> clipped minutes per trip, model name/version, request id |
| GET | `/health` | liveness; never touches the model |
| GET | `/ready` | 200 when the model is loaded, 503 while `loading` or `retrying`, or after a configuration error (`failed`) |
| GET | `/version` | service version, model name/version/source/URI/run id, git commit and build info |
| GET | `/metrics` | Prometheus metrics (`model_api_*`) |
| GET | `/docs`, `/openapi.json` | OpenAPI |

A trip has `pickup_datetime` (an ISO 8601 date-time string with a time part, separator `T` or
space, seconds, fraction and offset optional; naive = New York local time, an offset is
converted; epoch numbers, digit-only strings and bare dates are rejected with 422),
`PULocationID`, `DOLocationID` (1-265), `trip_distance` (> 0 and <= 100 miles), `VendorID`
and the optional, nullable `passenger_count` (0-9), `RatecodeID` (1-99) and `trip_type` (1-2).
Unknown fields and strings for numbers are rejected with 422. Limits come from
`configs/serving.yaml`. Every response has an `X-Request-ID` header (the caller's if it is
1-128 characters of `[A-Za-z0-9._:-]`, else a generated one).

Pipeline: validation -> `mlops_framework.features.build_serving_frame` (the 14 model inputs)
-> `model.predict` (raw minutes) -> clip to [1, 60] -> response. One JSON line per trip goes
to the prediction log (stdout or a file), written by a background thread from a bounded queue:
logging never blocks or fails a request; lost records are counted in
`model_api_prediction_log_dropped_total`. Service logs are JSON lines on stderr.

## Configuration (environment)

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_SOURCE` | `mlflow` | `mlflow` or `dummy` (built-in deterministic model, no MLflow needed) |
| `MODEL_NAME` | `nyc-green-duration` | registered model name |
| `MODEL_VERSION` | - | registered version number; aliases (`champion`, `latest`) are refused |
| `MLFLOW_TRACKING_URI` | - | tracking/registry server |
| `MODEL_LOAD_ATTEMPTS`, `MODEL_LOAD_BACKOFF_S`, `MODEL_LOAD_BACKOFF_MAX_S` | 5, 2, 30 | consecutive failures before state `retrying`; first and maximum backoff (s) |
| `PREDICTION_LOG_SINK`, `PREDICTION_LOG_PATH` | from `serving.yaml` | `stdout` or `file` |
| `LOG_LEVEL`, `LOG_FORMAT` | `INFO`, `json` | service logs |
| `GIT_COMMIT`, `BUILD_DATE`, `IMAGE_TAG` | build args | shown by `/version` |
| `WEB_CONCURRENCY` | 1 | uvicorn worker processes |
| `MLOPS_CONFIG_DIR` | `/app/configs` in the image | where `serving.yaml` is read |

With an S3 artefact store that the tracking server does not proxy, the usual
`MLFLOW_S3_ENDPOINT_URL`, `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` are needed
(boto3 is installed); the service never logs them.

**Start-up.** The model loads in a background thread, so `/health` answers at once and
`/ready` is 503 until the load succeeds. Temporary errors (the registry is unreachable, the
version is not registered yet) are retried without limit, with exponential backoff
(`MODEL_LOAD_BACKOFF_S`, doubling, capped at `MODEL_LOAD_BACKOFF_MAX_S`). While it retries,
`/ready` is 503 with `status` `loading`, the number of `attempts` so far and the scrubbed last
error in `detail`. `MODEL_LOAD_ATTEMPTS` is the number of consecutive failures after which
`status` changes to `retrying` and each further failure logs a warning; it does not stop the
retries. A missing or non-numeric `MODEL_VERSION` is a configuration error and is final: no
retry, `status: failed`, an `MODEL NOT LOADED` error log line. In both cases the process stays
alive, so Kubernetes keeps the pod out of the Service instead of crash-looping. The container
health check (`/health`, in the Dockerfile and in Compose) is a liveness check only: a container
reported "healthy" is running, not necessarily ready. Readiness (the model is loaded) is
`/ready`. The loader
thread stops at shutdown. The image caps the MLflow client's own HTTP retries
(`MLFLOW_HTTP_REQUEST_MAX_RETRIES=2`, `..._BACKOFF_FACTOR=1`, `..._TIMEOUT=30`); its default
retries for about 4 minutes per call.

**Concurrency.** `/v1/predict` is a sync endpoint (run in the threadpool) because inference
is CPU-bound; the async probes stay responsive while a batch is scored. Scale with pod
replicas and one worker per pod: each worker process has its own metrics registry, so with
`WEB_CONCURRENCY > 1` a scrape sees only one worker. The image sets `OMP_NUM_THREADS=1`.

## Run

```sh
uv run uvicorn --factory model_api.app:create_app --port 8000      # needs MODEL_* env
MODEL_SOURCE=dummy uv run uvicorn --factory model_api.app:create_app --port 8000
uv run pytest -q services/model-api/tests
```

Image (build context = repository root; installs the locked base dependencies only, no
`pipeline` extra, no dev tools):

```sh
docker build -f services/model-api/Dockerfile -t model-api:dev \
  --build-arg GIT_COMMIT=$(git rev-parse --short HEAD) --build-arg BUILD_DATE=$(date -u +%F) .
docker run --rm -p 8000:8000 -e MODEL_SOURCE=dummy model-api:dev
curl -s localhost:8000/v1/predict -H 'content-type: application/json' \
  -d '{"trips":[{"pickup_datetime":"2026-08-14T08:30:00","PULocationID":74,"DOLocationID":236,"trip_distance":2.1,"VendorID":2}]}'
```
