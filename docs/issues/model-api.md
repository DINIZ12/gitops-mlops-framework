# Issue log — model-api (serving service, Dockerfile)

### LightGBM needs libgomp, which the slim Python base image does not ship
- Stage: implementation / services.model-api Dockerfile
- Detected: `docker run --rm python:3.13-slim-trixie sh -c "ls /usr/lib/x86_64-linux-gnu | grep -i gomp"` printed nothing (`no libgomp in python:3.13-slim-trixie`). The LightGBM 4.7.0 manylinux wheel loads `libgomp.so.1` (OpenMP) when `lightgbm` is imported.
- Cause: the slim Debian image carries only the C runtime. The GCC OpenMP runtime comes in the separate `libgomp1` package, which is not installed.
- Resolution: the runtime stage installs `libgomp1` with `--no-install-recommends` and deletes the apt lists. It installs no compiler and no build tools.
- Verification: inside `model-api:dev`, `import lightgbm` reports 4.7.0, and `/usr/lib/x86_64-linux-gnu` contains `libgomp.so.1`. `gcc`, `cc`, `make`, `uv` and `curl` are not on PATH.

### A failed registry load took minutes per attempt because of MLflow's own HTTP retries
- Stage: implementation / services.model-api model loading
- Detected: a container started with `MODEL_VERSION=1`, an unreachable `MLFLOW_TRACKING_URI` (`http://...@127.0.0.1:9`) and `MODEL_LOAD_ATTEMPTS=2`. After a 60 s polling loop, `/ready` still reported `"status":"loading"`. The log showed only `loading model` and no failed attempt.
- Cause: the MLflow client retries every REST call itself. In mlflow 3.17 the defaults are `MLFLOW_HTTP_REQUEST_MAX_RETRIES=7`, `MLFLOW_HTTP_REQUEST_BACKOFF_FACTOR=2` and `MLFLOW_HTTP_REQUEST_TIMEOUT=120` (`mlflow/environment_variables.py`), which its own comment puts at about 4 minutes per call. This retry loop sits underneath the service's own retry policy (5 attempts with 2-30 s backoff), so a refused connection stayed invisible for a long time.
- Resolution: the image sets `MLFLOW_HTTP_REQUEST_MAX_RETRIES=2`, `MLFLOW_HTTP_REQUEST_BACKOFF_FACTOR=1` and `MLFLOW_HTTP_REQUEST_TIMEOUT=30`. The service's retry loop is now the policy that matters. This is documented in `model_api/model.py` and the README.
- Verification: the same container after the rebuild logged `model load attempt failed` for attempt 1 3.4 s after `loading model` (16:37:21.684 to 16:37:25.081, first run). In a second run, attempt 2 failed 3.2 s after attempt 1 (16:37:38.024 to 16:37:41.244), followed by `MODEL NOT LOADED: service stays alive but /ready returns 503`. `/ready` returned 503 with `"status":"failed"` after about 8 s, while `/health` returned 200 and the container showed `state=running restarts=0`. The credential in the URI appeared 0 times in the logs (redacted to `http://***@127.0.0.1:9`).

### Starlette deprecates httpx as the TestClient transport
- Stage: implementation / services.model-api tests
- Detected: each `uv run pytest -q services/model-api/tests` run shows the warning `StarletteDeprecationWarning: Using httpx with starlette.testclient is deprecated; install httpx2 instead.` from `fastapi/testclient.py:1`. The locked versions are starlette 1.10.0, fastapi 0.161.1 and httpx 0.28.1.
- Cause: starlette 1.10 moved its TestClient to the `httpx2` package. The repository's dev group pins `httpx`, and only the root `pyproject.toml` and `uv.lock` (both owned elsewhere) can change that.
- Resolution: none in the service code. The tests still pass with httpx, and the warning is only a warning (the pytest config turns only `FutureWarning` from `mlops_framework.*` into errors). Adding `httpx2` to the dev group is reported to the orchestrator as a dependency request.
- Verification: `uv run pytest -q services/model-api/tests` gives 64 passed. The warning summary lists the deprecation once.

### scrub() leaked the tail of a password that contains '@'
- Stage: implementation / services.model-api settings
- Detected: independent review. `scrub('API request to http://user:p@ss@mlflow:5000/api failed')` returned `API request to http://***@ss@mlflow:5000/api failed`.
- Cause: the pattern `//[^/@\s]+@` stops at the first `@`, so the part of the password after it stayed in the text shown by `/ready` (`detail`) and in the `model load attempt failed` log line. `redact_uri`, which splits on the last `@`, was correct.
- Resolution: the pattern is now `//[^/\s]*@`: it removes everything up to the last `@` before the first `/` or whitespace.
- Verification: `test_redaction_helpers` has the `p@ss` case and fails with the old pattern.
### Offset-aware pickup_datetime near the datetime limits gave 500
- Stage: implementation / services.model-api request validation
- Detected: independent review. `pickup_datetime` `0001-01-01T00:00:00Z` (the zero value of an unset Go `time.Time`) and `9999-12-31T23:59:59-12:00` returned 500 `Internal Server Error`; the naive form `0001-01-01T00:00:00` gave 422.
- Cause: `_to_naive_new_york` calls `astimezone` before the range check. It raises `OverflowError` at the edge of the datetime range, and pydantic turns only `ValueError` into a validation error. The service also had no handler for unexpected exceptions, so the 500 had no error schema, no request id and no metric.
- Resolution: the conversion catches `OverflowError` and raises the same range error as for other out-of-range values (422). A catch-all exception handler now answers any unexpected exception with a 500 in the `ErrorResponse` schema (`detail: internal server error`, `request_id`, header `X-Request-ID`), logs it once with its stack trace and counts it in `model_api_prediction_errors_total{stage="internal"}`. The request counter still counts the response as status 500.
- Verification: `test_pickup_near_datetime_limits_is_422` (both values) and `test_unexpected_exception_is_a_500_in_the_error_schema` (error body, header, log line count, both counters) fail without the change.
### NaN, Infinity or 1e999 in a request body gave 500 instead of 422
- Stage: implementation / services.model-api request validation
- Detected: independent review. A body with `"trip_distance": NaN` (also `Infinity`, `1e999`, and non-finite values in other or unknown fields) returned 500 `Internal Server Error` with `content-type: text/plain` and no `X-Request-ID` header, although the validation counter had been incremented.
- Cause: the validation-error handler delegated to FastAPI's default, which echoes the rejected value in `detail[].input`. `json.loads` accepts `NaN`/`Infinity` and turns `1e999` into infinity, and Starlette's `JSONResponse` refuses non-finite floats, so building the 422 body raised.
- Resolution: the handler builds the body itself: `detail` is a list of `loc`, `msg` and `type`, without `input` and `ctx`. The request-id header is set by the request middleware like on every other response.
- Verification: `test_non_finite_numbers_in_the_body_are_422` posts raw bodies with `NaN`, `Infinity`, `-Infinity` and `1e999` in a known field, a strict integer field and an unknown field, and expects 422, the header and error entries with only those three keys. It fails without the change.
### pickup_datetime accepted epoch numbers and digit-only strings as UTC
- Stage: implementation / services.model-api request validation
- Detected: independent review. `pickup_datetime` `1786696200`, `1786696200.5` and the string `"1786696200"` returned 200 and the prediction log showed `2026-08-14T04:30:00`, the value read as UTC seconds and converted to New York time. Values above 2e10 were read as milliseconds. The date-only `"2026-08-12"` was read as midnight.
- Cause: the field used pydantic's lax datetime parsing, while the README says the field is ISO 8601 and every other field is strict.
- Resolution: a `BeforeValidator` on the pick-up time type accepts only a string in ISO 8601 date-time form with a time part (`T` or space, seconds, fraction and offset optional). Everything else is a 422 `value_error`. `strict=True` is not used. The forms documented before stay valid with unchanged feature values.
- Verification: `test_validation_rules` has the number, float, digit-string, bare-date, boolean and null cases; `test_documented_pickup_forms_stay_valid` posts nine documented forms and checks the pick-up time in the prediction log. The number and date cases fail without the change.
### After the last failed load attempt the service never retried, while the health checks kept passing
- Stage: implementation / services.model-api model loading
- Detected: independent review. A loader that failed twice and would have succeeded on the third call, with `MODEL_LOAD_ATTEMPTS=2`, ended with the loader thread dead, `/health` 200, `/ready` 503 `failed` and predictions answered 503, and stayed that way. The image `HEALTHCHECK` and the Compose healthcheck probe `/health`, and `restart: unless-stopped` acts only when the process exits.
- Cause: the loader thread returned after `MODEL_LOAD_ATTEMPTS` failures and nothing restarted it. A service started before the model version was registered, or while MLflow was down for longer than the budget (about 30 s), looked healthy and stayed unready until someone restarted it.
- Resolution: temporary errors (everything that is not a `ModelConfigError`) are retried without limit with the existing backoff (2 s doubling, capped at 30 s). `/ready` stays 503 and reports the state, the attempts so far (new `attempts` field) and the scrubbed last error. `MODEL_LOAD_ATTEMPTS` is now the number of consecutive failures after which the state changes from `loading` to `retrying`; each further failure logs a warning. A configuration error stays final (`failed`, `MODEL NOT LOADED`). The backoff wait is interrupted at shutdown, so the loader thread ends with the app. `ModelHolder.wait()` returns once the state is ready, retrying or failed.
- Verification: `test_load_recovers_after_more_failures_than_the_attempt_budget` (N+2 failures, then ready), `test_failing_load_is_retried_and_reported` (state `retrying`, attempts, scrubbed error, warning log), `test_configuration_error_is_final` (one call, `failed`) and `test_shutdown_during_retry_does_not_hang` (60 s backoff, thread ends within 4 s). The first two fail with the old loop; `test_unknown_registry_version_fails_cleanly` now expects `retrying`.
### The `s3` prediction-log sink cannot be set in serving.yaml
- Stage: implementation (milestone M3) / services.model-api prediction log
- Detected: while adding the `s3` sink. `configs/serving.yaml` is validated by `PredictionLog` in `src/mlops_framework/common/config.py` (`extra="forbid"`, `sink: Literal["stdout", "file"]`), which is outside the files of the work package.
- Cause: a YAML key needs a field in the frozen Pydantic model first, and the model lives in the framework package, not in the service.
- Resolution: `PredictionLog.sink` accepts `s3` and the new sub-model `PredictionLogS3` (`bucket`, `prefix`, `flush_seconds` > 0, `flush_records` >= 1) is the required key `prediction_log.s3` of `configs/serving.yaml`. The service takes the four values from the YAML; the environment variables win. `ServiceSettings.serving_config` now validates the merged document again instead of copying the environment values in without validation. (An invalid `PREDICTION_LOG_SINK` was already rejected by the settings class itself; the re-validation closes the same gap for `PREDICTION_LOG_PATH` and future keys.)
- Verification: `test_yaml_values_are_used_and_sink_s3_loads`, `test_environment_wins_over_the_yaml`, `test_invalid_sink_from_the_environment_is_rejected`, `test_invalid_sink_in_the_yaml_is_rejected`, `test_missing_s3_block_is_rejected`, `test_invalid_s3_block_is_rejected` and `test_serving_config_values`.
