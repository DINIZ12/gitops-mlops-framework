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
to the prediction log (stdout, a file or the object store), written by a background thread from a bounded queue:
logging never blocks or fails a request; lost records are counted in
`model_api_prediction_log_dropped_total`. Service logs are JSON lines on stderr.

### Traffic class

`POST /v1/predict` accepts the optional header `X-Traffic-Class`: absent or `live` marks the
trips as live traffic, `warmup` (any letter case) as synthetic warm-up traffic of a release
check. Any other value is a 422 in the normal error body and counts as a `validation` error.
The class is written to the prediction log as `traffic_class`; so is `writer_id`, for every
sink. The header is part of the OpenAPI document.

### Prediction log in the object store

With `PREDICTION_LOG_SINK=s3` the writer thread buffers the records and uploads them as
gzip-compressed JSON-lines objects (same line format as the other sinks, arrival order) to

```
<bucket>/<prefix>/dt=<pick-up date>/model_version=<v>/<writer_id>-<UTC yyyymmddThhmmssffffffZ>-<sequence>.jsonl.gz
```

The pick-up date is the date part of `inputs.pickup_datetime` as the request sent it (no
time-zone conversion); one flush writes one object per (pick-up date, model version) group.
The sequence (6 digits) counts the objects of this writer since the process started. A flush
starts when `PREDICTION_LOG_FLUSH_RECORDS` records are buffered, when
`PREDICTION_LOG_FLUSH_SECONDS` have passed since the oldest buffered record, and at shutdown
(the writer gets up to 12 s, inside the 20 s of `--timeout-graceful-shutdown`). The request
path only puts records on the in-memory queue and never waits for an upload.

An upload is tried 3 times (backoff 0.2 s, 0.5 s). A batch that still fails stays pending and
is tried again at the next flush (after `PREDICTION_LOG_FLUSH_SECONDS`); a failing store does
not change `/v1/predict` or `/ready`. When more than `PREDICTION_LOG_MAX_PENDING_RECORDS`
records are pending, the oldest are dropped and counted in
`model_api_prediction_log_dropped_total`, as are records still pending when a shutdown flush
fails. When the store hangs or is slow at shutdown and the writer has not finished within its
12 s, the records it has not uploaded (still buffered, including a batch whose upload is in
flight, plus those still queued) are added to `model_api_prediction_log_dropped_total`, one
log line `prediction log records lost at shutdown` gives their number and the reason, and the
line `model API stopped` reports `prediction_log_dropped` next to `prediction_log_written`.
That count is an upper bound: a batch whose upload is in flight at the time limit can still
complete before the process exits and is then counted as written and as dropped. A retry
after an unclear failure can leave a duplicate object. **Records that are
buffered in a pod that is killed (SIGKILL, node loss, out-of-memory) are lost**: only the
records of the last `PREDICTION_LOG_FLUSH_SECONDS` seconds are at risk.

Metrics: `model_api_prediction_log_written_total{sink}` (records written; for `s3`, uploaded),
`model_api_prediction_log_objects_total`, `model_api_prediction_log_upload_failures_total`
(failed attempts), `model_api_prediction_log_pending` (buffered records) and
`model_api_prediction_log_last_flush_timestamp_seconds`.

Bucket, prefix and the two flush values are the keys `prediction_log.s3` of
`configs/serving.yaml` (required); the environment variables above override them. The other
settings come from the environment only. An invalid sink is an error at start-up.

## Configuration (environment)

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_SOURCE` | `mlflow` | `mlflow` or `dummy` (built-in deterministic model, no MLflow needed) |
| `MODEL_NAME` | `nyc-green-duration` | registered model name |
| `MODEL_VERSION` | - | registered version number; aliases (`champion`, `latest`) are refused |
| `MLFLOW_TRACKING_URI` | - | tracking/registry server |
| `MODEL_LOAD_ATTEMPTS`, `MODEL_LOAD_BACKOFF_S`, `MODEL_LOAD_BACKOFF_MAX_S` | 5, 2, 30 | consecutive failures before state `retrying`; first and maximum backoff (s) |
| `PREDICTION_LOG_SINK`, `PREDICTION_LOG_PATH` | from `serving.yaml` | `stdout`, `file` or `s3` (see "Prediction log in the object store") |
| `PREDICTION_LOG_S3_BUCKET`, `PREDICTION_LOG_S3_PREFIX` | from `serving.yaml` (`predictions`, `green`) | `s3` sink: bucket and key prefix |
| `PREDICTION_LOG_S3_ENDPOINT_URL`, `PREDICTION_LOG_S3_REGION` | none (AWS resolution), `us-east-1` | `s3` sink: endpoint of an S3-compatible store (path-style addressing), region |
| `PREDICTION_LOG_FLUSH_SECONDS`, `PREDICTION_LOG_FLUSH_RECORDS` | from `serving.yaml` (5.0, 2000) | `s3` sink: flush when this many seconds have passed since the oldest buffered record, or this many records are buffered |
| `PREDICTION_LOG_MAX_PENDING_RECORDS` | 50000 | `s3` sink: buffered records beyond this are dropped, oldest first |
| `PREDICTION_LOG_WRITER_ID` | host name | `s3` sink: writer name in the object keys and in every record (the host name is the pod name in the cluster) |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | - | credentials of the `s3` sink (standard boto3 variables; never logged) |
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
