# Issue log — ingestion (data acquisition, profiling, DVC)

### The TLC CDN answers 403, not 404, for a month that is not published
- Stage: data / ingestion.source
- Detected: `curl -sI https://d37ci6vzurychx.cloudfront.net/trip-data/green_tripdata_2026-10.parquet` returned `HTTP/1.1 403 Forbidden` (`Content-Type: application/xml`, `X-Cache: Error from cloudfront`), while 2026-09 and 2023-01 returned `200 OK`. A "404 = missing" rule would have treated the month as a hard error, and the newest-month probe would not have stopped cleanly.
- Cause: the CloudFront distribution serves a private S3 origin; S3 returns 403 AccessDenied for a missing key when the caller may not list the bucket.
- Resolution: `HttpTransport` maps both 403 and 404 to `SourceNotFound` ("not available", not retried). 408/429/5xx and connection errors are `TransientSourceError` (retried with backoff), and other 4xx codes are `SourceError`.
- Verification: `test_http_status_mapping` (403/404/429/503/401) passes. Real run: `mlops ingestion check --month 2026-10` gives `available: False` and `--month 2026-09` gives `available: True` (size 1,161,701, ETag "911408d59405e6891931b341fecf7603"). `mlops ingestion check` gives `newest_available: 2026-09`, `pending: ['2026-09']`.

### `dvc init` staged its files in the git index
- Stage: implementation / DVC setup
- Detected: right after `uv run dvc init`, `git status --short` showed `AM .dvc/config` and `A  .dvcignore`. The brief does not allow git changes beyond the working tree (the orchestrator commits).
- Cause: inside a git work tree, `dvc init` runs `git add` on the files it creates. This happens even though `core.autostage` defaults to false.
- Resolution: `git rm --cached -q -f .dvc/config .dvcignore` removed only the index entries and kept the files. `core.autostage = false` is set explicitly in `.dvc/config`, so that later `dvc add` runs do not stage the `.dvc` pointers.
- Verification: `git diff --cached --name-only | wc -l` gives `0`. After ingesting all 44 months, `git status --porcelain -uall data .dvc` lists `.dvc/config` and 44 `*.parquet.dvc` files as untracked (`??`), and nothing is staged.

### Helpers in `tests/ingestion/conftest.py` could not be imported by the test modules
- Stage: implementation / tests
- Detected: `uv run pytest -q tests/ingestion` failed at collection with `ImportError: cannot import name 'FakeTransport' from 'conftest' (...\tests\conftest.py)`.
- Cause: with `pythonpath = ["tests"]` and `--import-mode=importlib`, the name `conftest` resolves to the top-level `tests/conftest.py`, not to the conftest of the test's own directory.
- Resolution: the fake transport and the synthetic-Parquet helper are now fixtures (`fake_transport` returns the class; `parquet_bytes` is a factory). Test modules no longer import from `conftest`.
- Verification: `uv run pytest -q tests/ingestion` gives 21 passed at that point.

### JSON output of the CLI could not be parsed in tests because log lines are mixed in
- Stage: implementation / ingestion.cli tests
- Detected: `test_ingest_range_then_rerun_is_unchanged` failed with `json.decoder.JSONDecodeError: Extra data`. `result.output` began with `2026-11-12 19:06:27,674 INFO mlops_framework.ingestion.source: downloading ...`.
- Cause: the root `mlops` callback configures logging to stderr, and with the installed Click/Typer `CliRunner`, `result.output` contains stderr as well as stdout.
- Resolution: tests parse `result.stdout`. The CLI writes its JSON to stdout only, and logs go to stderr, so `mlops ... --json > file` gives valid JSON.
- Verification: `uv run pytest -q tests/ingestion/test_cli.py` gives 7 passed. The real run `mlops --log-level WARNING ingestion ingest --from 2023-01 --to 2026-08 --source <mirror> --json > run2.json` produced a file that `json.load` parses (44 months).

### Rows-per-month range of Table 16 differs from the per-file counts (totals agree)
- Stage: data / profiling
- Detected: `mlops profiling run --from 2023-01 --to 2023-12` reports 787,060 rows with 60,649–72,044 rows per month. Report Table 16 says 60,675–72,039 per month. Every other 2023 count in Table 16 is reproduced exactly.
- Cause: Table 16's range counts trips by pick-up month across all twelve files, while a batch (and the profile) is one file. Counting the pick-up months of the 12 stored 2023 files gives min 60,675 (2023-08) and max 72,039 (2023-03), and 7 pick-ups fall outside 2023, which matches the report's "7 of them outside 2023". The per-file counts are 2023-08 60,649 and 2023-03 72,044.
- Resolution: no code change. The profile stays per file, because the contract tolerances apply to a batch (= file). The report text should give the per-file range (60,649–72,044) or say that its range is by pick-up month.
- Verification: the pick-up-month count above (one-off `uv run python -c ...` over `data/raw/green/2023-*/`) printed `min 60675 max 72039 total in 2023 787053 outside 2023 7`.

### An update interrupted before the metadata write lost the previous version from the history
- Stage: implementation / ingestion.ingest
- Detected: independent review. Ingest v1; change the upstream file; a second ingest killed after the new bytes were stored (simulated by `write_meta` raising `KeyboardInterrupt` once); a third ingest reported `repaired` with `history entries in ingest_meta.json: 0`, while the archived v1 object was still in `raw/green/<month>/versions/`.
- Cause: the repair branch (stored bytes equal the source, metadata stale) wrote the new `current` with the old `history` and dropped the previous `current`.
- Resolution: in the repair branch, when metadata exists and its current hash differs from the stored file's hash, the previous current version is appended to the history, with `archived_key` set when the archive object exists.
- Verification: `tests/ingestion/test_ingest.py::test_interrupted_update_keeps_the_previous_version` fails on the old code and passes now (one history entry with the v1 hash, `ingested_at` and existing `archived_key`).

### `dvc add` writes the pointer with CRLF on Windows, Git and the Linux image hold LF
- Stage: implementation / ingestion.dvc (object-store flow, decision D17)
- Detected: a trial of `python -m dvc init --no-scm` and `dvc add` on the TLC file of 2023-12 in an empty folder on the laptop gave a pointer whose lines end in `\r\n` (`cat -A` shows `^M$`). The pointer in the main checkout (`data/raw/green/2023-12/green_tripdata_2023-12.parquet.dvc`, written by the host flow on 12 November) also has CRLF, while `git show HEAD:<that path>` and the same `dvc add` in the image `mlops-training:ci` give LF. `publish-pointer` compares bytes with the file at the head of `main`, so a CRLF pointer would always count as "different" and open a pull request.
- Cause: DVC writes the `.dvc` file in text mode with the platform line ending. `.gitattributes` sets `*.dvc text eol=lf`, so Git normalises the committed pointers to LF.
- Resolution: `track_object_store` stores the pointer with LF line endings (`normalise_pointer`), the form Git holds. In the pod (Linux) the bytes are unchanged; on Windows only the line endings change.
- Verification: `TLC_MIRROR=<mirror> uv run pytest -q -m integration -k pointer` runs the real DVC on the real 2023-12 file and asserts that the stored pointer is byte-identical to the committed pointer (md5 `d7df327688000f2d098dee038bc3fb67`): 1 passed. `tests/ingestion/test_dvc_object_store.py` checks the LF conversion with a fake DVC that writes CRLF.
