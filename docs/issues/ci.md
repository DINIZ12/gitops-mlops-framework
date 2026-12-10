# Issue log — CI (workflows, local CI runner, faulty-change self-test)

### Airflow 3.3 `DagBag` no longer accepts `include_examples`
- Stage: implementation / DAG-integrity check (`tests/dags/check_dags.py`)
- Detected: first run of the checker in `apache/airflow:3.3.2-python3.13` stopped with `TypeError: DagBag.__init__() got an unexpected keyword argument 'include_examples'`.
- Cause: in Airflow 3.3 `DagBag` lives in `airflow.dag_processing.dagbag` and its signature is `(dag_folder, safe_mode, load_op_links, collect_dags, known_pools, bundle_path, bundle_name)`; example DAGs are controlled only by `AIRFLOW__CORE__LOAD_EXAMPLES`. The old import path `airflow.models.dagbag` still works but logs a deprecation warning.
- Resolution: import from `airflow.dag_processing.dagbag`, call `DagBag(dag_folder=<file>, safe_mode=False)` once per file, and set `AIRFLOW__CORE__LOAD_EXAMPLES=False` in the container.
- Verification: `uv run python scripts/ci_local.py --stages dag-integrity` → `PASS dag-integrity ... 1 files, 1 DAGs, 3 tasks, 0 problems`; a scratch folder with a broken file and a duplicated DAG gave exit 1 with `import error in broken.py: ModuleNotFoundError ...`, `duplicate dag_id 'platform_smoke'` and `heavy top-level import 'pandas'`.

### gitleaks reports the fake Airflow Fernet key of `compose/.env.example`
- Stage: implementation / secret scan (gitleaks 8.30.1)
- Detected: `gitleaks git /repo` over the 8 commits found 1 leak: rule `generic-api-key`, `compose/.env.example` line 37, commit 246b66f, match `AIRFLOW_FERNET_KEY=REDACTED`.
- Cause: the template carries a valid-format Fernet key on purpose (urlsafe base64 of the documented dev string `dev-only-fernet-key-not-secret!!`); the generic rule cannot tell a documented fake value from a real key. Not a real secret.
- Resolution: `.gitleaks.toml` extends the default rules with one allowlist entry that needs both the path `^compose/\.env\.example$` and the exact value (condition AND), with the reason and a review date (2027-02-12). Any other value in that file, or this value in any other file, is still reported.
- Verification: `gitleaks git /repo --config /repo/.gitleaks.toml` → `no leaks found`, exit 0; stage `secrets` of `reports/ci/ci-local-20261112T175527Z.json` → 0 findings.

### Both images fail the vulnerability gate: 7 fixable HIGH each
- Stage: implementation / image scan (Trivy 0.76.2, both `mlops-training:ci` and `mlops-model-api:ci`)
- Detected: `uv run python scripts/ci_local.py` → `FAIL scan:training ... fixable CRITICAL/HIGH 7` and `FAIL scan:model-api ... fixable CRITICAL/HIGH 7` (`reports/ci/ci-local-20261112T175527Z.json`). The same 7 in both: zlib1g `1:1.3.dfsg+really1.3.1-1+b1` (CVE-2026-76844, CVE-2026-85091, fixed in `...-1+deb13u1`), msgpack 1.1.2 (CVE-2026-114613 → 1.2.3, GHSA-6v7p-g79w-8964 → 1.2.1), setuptools 70.3.0 (CVE-2025-47273 → 78.1.1), urllib3 2.7.0 (CVE-2026-97687, CVE-2026-97689 → 2.8.0).
- Cause: all 7 come from the base image `python:3.13.18-slim` (digest `sha256:e48f59cd...`, which is also the current `python:3.13-slim`): zlib1g is a Debian package already fixed in the trixie archive (`apt-cache policy zlib1g` in the image: candidate `1:1.3.dfsg+really1.3.1-1+deb13u1`); msgpack, setuptools and urllib3 are copies vendored inside pip 26.2.2 (`/usr/local/lib/python3.13/site-packages/pip/_vendor/vendor.txt`), found in the base-image layer `sha256:963bbe74...`. Our own locked environment already has urllib3 2.8.0. Neither image needs pip at run time (uv installs everything).
- Resolution: none in the Dockerfiles (owned by the training and model-api engineers). Proposal, see docs/ci.md "Vulnerability findings": in the final stage of both Dockerfiles, upgrade the Debian packages in the existing `apt-get` layer and remove pip from the runtime image.
- Verification: see the next block for the measured effect of the proposal on a copy of the tree.

### `docker image inspect` reports about a quarter of the size `docker images` shows
- Stage: implementation / image build metrics
- Detected: `mlops-training:ci` had `.Size` = 376,555,868 bytes in `docker image inspect`, while `docker images` showed 1.63GB for the same image id.
- Cause: Docker Desktop 29 uses the containerd image store (`docker info` → driver `io.containerd.snapshotter.v1`); there `.Size` is the compressed content size, while `docker images` shows the unpacked size on disk.
- Resolution: the build stage records both, `content_size_mb` (inspect) and `disk_size` (`docker image ls`), and says which is which.
- Verification: `reports/ci/ci-local-20261112T175527Z.json`: `build:training` content 376.6 MB / on disk 1.63GB; `build:model-api` content 244.5 MB / on disk 1.05GB.

### `helm template` of the model-api chart fails without `model.version`
- Stage: implementation / Helm chart lint
- Detected: `helm template ci deploy/charts/model-api` → `Error: execution error at (model-api/templates/deployment.yaml:7:38): model.version is required: the registered version number to serve` (exit 1); `helm lint` of the same chart passes (`1 chart(s) linted, 0 chart(s) failed`, with warnings about the missing value).
- Cause: the chart deliberately has no default model version (a deployment must name one registered version). This is correct chart behaviour, not a defect.
- Resolution: the CI stage runs `helm lint` on every chart and `helm template` only with the chart-testing convention `<chart>/ci/*values.yaml`. Requested from the chart owner: `deploy/charts/model-api/ci/ci-values.yaml` with `model.version: 1` so the full render is checked too.
- Verification: `helm template ci deploy/charts/model-api --set model.version=1` renders a Service and a Deployment (exit 0); stage `helm-lint` → `PASS ... 1 charts (model-api) linted; 0 ci values files templated`.

### Lint stage red on another engineer's work in progress
- Stage: implementation / lint (shared working tree)
- Detected: the first `uv run python scripts/ci_local.py --stages lint,...` gave `FAIL lint ... ruff check: 10 findings`: ten `E501 Line too long` in `scripts/cluster_bootstrap.py` (an untracked file of the platform engineer, being written at the time).
- Cause: the working tree is shared by four engineers; the local runner lints the whole tree, including uncommitted files of others.
- Resolution: none by me (not my file). The local runner reports it as it is; on GitHub the check would run on the committed PR content only.
- Verification: the full run 20 minutes later (`reports/ci/ci-local-20261112T175527Z.json`) → `PASS lint ... ruff check: 0 findings`.

### Self-test: every planted fault also turned `unit:other` red (false positive)
- Stage: experiment / faulty-change self-test
- Detected: first self-test run (stopped after 6 faults): `unit:other` failed with `137 passed, 1 failed` for every fault, including the API fault `4a-api-distance` that has nothing to do with the other test folders.
- Cause: my own guard test `tests/ci/test_ci_local.py::test_planted_faults_still_apply_to_the_tree` checks that each fault's anchor text is still in the tree; with a fault planted, that text is gone on purpose, so the guard failed and was counted as "the CI caught the fault".
- Resolution: the self-test sets an environment variable for its inner runs and the guard test skips under it; the unit stages now also record the failing test ids (`failed_tests`) so the report shows which test caught a fault. The first run was discarded and the whole self-test re-run.
- Verification: `CI_FAULT_SELFTEST=1 uv run pytest -q -p no:cacheprovider tests/ci -k planted` → `11 skipped`; without the variable → 11 passed. Re-run results in `reports/ci/faulty-change-selftest-*.json`.

### The self-test variable was first named `MLOPS_CI_SELFTEST` and had no effect
- Stage: implementation / faulty-change self-test
- Detected: `MLOPS_CI_SELFTEST=1 uv run pytest -q -p no:cacheprovider tests/ci -k planted` → `11 passed` instead of 11 skipped.
- Cause: the autouse fixture in `tests/conftest.py` removes every `MLOPS_*` variable so that tests never see a developer's overrides.
- Resolution: renamed the variable to `CI_FAULT_SELFTEST` (comment next to the constant in `scripts/ci_local.py`).
- Verification: `CI_FAULT_SELFTEST=1 uv run pytest -q -p no:cacheprovider tests/ci -k planted` → `11 skipped, 31 deselected`.

### Both vulnerability scan jobs failed on the first GitHub run
- Stage: implementation / image scan (GitHub Actions run 47790853475)
- Detected: `vulnerability scan (training)` and `vulnerability scan (model-api)` failed with exit code 1 in the Trivy gate; the other 15 jobs passed. The same finding set as the local run of 2026-11-12 (entry above): Debian zlib1g and the msgpack, setuptools and urllib3 copies vendored in pip.
- Cause: the base image `python:3.13.18-slim` ships a zlib1g that the trixie archive had already fixed, and pip with vendored libraries nobody uses at run time; the fix proposed on 2026-11-12 had not been applied to the Dockerfiles.
- Resolution: `apt-get upgrade` in the existing apt layer and `python -m pip uninstall --yes pip setuptools wheel` in the final stage of `docker/training/Dockerfile` and `services/model-api/Dockerfile`; no `.trivyignore` entry.
- Verification: `ci_local.py --stages workflow-lint,dockerfile-lint,build,scan --no-report`: `scan:model-api` PASS (fixable CRITICAL/HIGH 0). `scan:training` still FAIL with 2 fixable HIGH that are not base-image findings: see the next block.

### `scan:training` finds two fixable HIGH in the locked Python environment
- Stage: implementation / image scan
- Detected: after the base-image fix, `scan:training` -> `fixable CRITICAL/HIGH 2`: `mlflow 3.17.2` CVE-2026-53995 (fixed in 3.18.0) and `semver 3.1.1` CVE-2026-140095 (fixed in 3.1.3), both in `/opt/venv` (`uv.lock`). `scan:model-api` is not affected (it has no MLflow).
- Cause: advisories published after `uv.lock` was written; the versions are pinned by the lock file.
- Resolution: upgraded as decided by the project owner: `mlflow` bounds `>=3.18,<3.19` in `pyproject.toml` and `services/model-api/pyproject.toml`; `uv lock --upgrade-package mlflow --upgrade-package mlflow-skinny --upgrade-package mlflow-tracing --upgrade-package semver==3.1.3` changed only mlflow, mlflow-skinny, mlflow-tracing (3.17.2 -> 3.18.0), semver (3.1.1 -> 3.1.3) and added python-multipart 0.0.34. numpy, pandas, pyarrow, lightgbm, scikit-learn, scipy, holidays, pandera, pydantic, fastapi, uvicorn and dvc did not change. The MLflow server image and the Compose image tag follow (`mlops-mlflow:3.18.0`).
- Verification: `ci_local.py --no-report` -> `PASS scan:training ... fixable CRITICAL/HIGH 0`, `PASS scan:model-api ... 0`, `PASS scan:mlflow ... 0`; `uv run pytest -q` -> 681 passed, 11 deselected.

### The MLflow server image was not part of the CI gate and had fixable HIGH findings
- Stage: implementation / images, CI
- Detected: the project owner's local scan of `mlops-mlflow:pintest`: 13 fixable HIGH (libssl3t64, openssl, openssl-provider-legacy, libzstd1, msgpack, setuptools, urllib3, mlflow 3.17.2). CI built and scanned only the training and model-api images.
- Cause: `docker/mlflow` was never added to the `build`, `scan` and Dockerfile lint matrices, so nothing checked it.
- Resolution: `apt-get upgrade` and removal of pip, setuptools and wheel in `docker/mlflow/Dockerfile`; MLflow 3.18.0; the image is a leg of the three matrices in `ci.yml` (context `docker/mlflow`) and the stages `build:mlflow` and `scan:mlflow` in `scripts/ci_local.py`. `ci-ok` already needs `build`, `scan` and `dockerfile-lint`, so the new legs gate it.
- Verification: `PASS dockerfile-lint` (hadolint mlflow `{info: 1}`, trivy config 0 failures), `PASS build:mlflow`, `PASS scan:mlflow ... fixable CRITICAL/HIGH 0`; `docker run mlops-mlflow:ci --version` -> `mlflow, version 3.18.0`, `server --help` works as uid 10001, pip is absent; `tests/ci/test_ci_local.py::test_ci_image_matrices_match_the_local_images`.

### DAG discovery found no DAG in a checkout below a hidden folder
- Stage: implementation / DAG integrity
- Detected: `uv run pytest -q` in a worktree under `.claude/worktrees/...`: `tests/dags/test_check_dags.py::test_dag_folder_is_not_empty` failed with `no DAG file in ...\dags` (in all three worker checkouts).
- Cause: `dag_files()` in `tests/dags/check_dags.py` skipped every file with a path part starting with `.` using the absolute path, so a hidden parent folder hid every DAG. The same function runs in the Airflow image in the `dag-integrity` stage.
- Resolution: the filter is applied to the path relative to the DAG folder; new test `test_dag_files_works_below_a_hidden_parent_folder`.
- Verification: `uv run pytest -q tests/dags` -> 17 passed; whole suite 681 passed, 0 failed; `ci_local.py` `PASS dag-integrity ... 1 files, 1 DAGs, 3 tasks, 0 problems`.

### Images were not reproducible: floating Python base for the API image, unpinned MLflow dependencies
- Stage: implementation / images
- Detected: independent review. `services/model-api/Dockerfile` defaulted to `python:3.13-slim-trixie` without a digest, the python and uv images of all Dockerfiles had no digest, and `docker/mlflow/requirements.txt` pinned three packages but not their dependencies.
- Cause: the Dockerfiles used tags only; `docs/platform.md` recorded a digest that no Dockerfile used.
- Resolution: all three Dockerfiles use `python:3.13.18-slim@sha256:168d3a5d...` and `ghcr.io/astral-sh/uv:0.12.5@sha256:e85be844...` (digest from the registry on 2026-12-07; the python tag had moved from the digest in `docs/platform.md`, which is updated). `docker/mlflow/requirements.txt` is now a fully pinned file with hashes (92 packages) generated from `requirements.in`, installed with `--require-hashes`.
- Verification: `docker build docker/mlflow` succeeds, `docker run mlops-mlflow:pintest --version` -> `mlflow, version 3.17.2` (at that time; raised to 3.18.0 later the same day), `pip check` -> `No broken requirements found`.

### No single CI check to require in branch protection
- Stage: implementation / CI workflow
- Detected: independent review of the first GitHub run: the matrix jobs have generated names (`unit (api)`, `build (training)`, ...) and a job skipped because a dependency failed counts as passed for branch protection.
- Cause: the workflow had no aggregate job.
- Resolution: job `ci-ok` (name `CI result`) in `ci.yml`: `needs` every other job, `if: always()`, fails unless every result is `success` (skipped and cancelled fail too); `tests/ci` fails when a job is missing from its `needs`.
- Verification: `uv run pytest -q tests/ci` -> `test_ci_ok_aggregates_every_other_job` passes; `actionlint` 0 findings. On GitHub the job has run since: `CI result` is reported with the conclusion `SUCCESS` in each of `reports/ci/github/pr-1.json` to `pr-10.json` (21 of 21 checks `SUCCESS` in each). A run in which it failed was not observed, so its red case was exercised only by the unit test and not on GitHub.

### Released model-api image reported no build date and the tag `dev`
- Stage: integration / release workflow
- Detected: 2026-12-07, `/version` of the service deployed by Argo CD from the released image: `"build": {"git_commit": "18a7e50...", "build_date": "unknown", "image_tag": "dev"}`.
- Cause: `release.yml` passed only `GIT_COMMIT` as a build argument. `services/model-api/Dockerfile` also has `BUILD_DATE` (default `unknown`) and `IMAGE_TAG` (default `dev`); the removed scripted deployment had set them, the release workflow never did.
- Resolution: the release build passes `BUILD_DATE` (the commit time from `git log -1 --format=%cI`, so the same commit always gives the same value) and `IMAGE_TAG` (the commit SHA, which is the pushed tag), and sets the label `org.opencontainers.image.created`. `tests/ci/test_release_workflow.py` fails when a build argument with the default `unknown` or `dev` is not set by the release build.
- Verification: `uv run pytest -q tests/ci` -> 54 passed; `actionlint` 0 findings. On GitHub: release run 47818352255 (pull request #9, commit `4ef048e`) succeeded, including the scan of both pushed images. The service deployed from that image reported, in `reports/cluster/gitops-deploy-20261207T121600Z.json` (`watch.end.version`): `git_commit` `4ef048e38dd7c02f4648a510a51091723684183b`, `build_date` `2026-12-07T15:16:22+03:00`, `image_tag` `4ef048e38dd7c02f4648a510a51091723684183b`; before it (`watch.start.build_git_commit` `18a7e50...`, first entry of `watch.timeline`) the same fields were `unknown` and `dev`. See also "Release" in `docs/ci.md`.

### Self-test: the vulnerable-package fault failed the build, so the scan was never tested
- Stage: integration / CI self-test (`scripts/ci_local.py selftest`, fault `7b-vulnerable-package`)
- Detected: 2026-12-08, self-test at commit `620d3a8` (`reports/ci/faulty-change-selftest-20261208T083054Z.json`): 11 of 11 faults caught, but only 10 by the expected stage. For fault 7b `build:model-api` went red instead of `scan:model-api`; the build output ends with `/bin/sh: 1: pip: not found` for the planted line `RUN pip install --no-cache-dir urllib3==1.26.4`. The report also named the wrong step as the failing check (`#16 [builder 6/9] RUN ... uv sync`, a cached step), because it took the first line of the kept build output.
- Cause: the fault planted its `pip install` in the runtime stage of `services/model-api/Dockerfile`. The image hardening (entry "Both vulnerability scan jobs failed on the first GitHub run" above) removed pip from that stage, so the planted line can no longer run. The guard test `test_planted_faults_still_apply_to_the_tree` only checks that the anchor text still exists, which it did. In the run of 2026-11-12 the stage still had pip and the fault reached the scan.
- Resolution: the fault now adds `RUN uv pip install --python /app/.venv/bin/python urllib3==1.26.4` after the last `uv sync` of the builder stage, where uv exists; the package reaches the runtime image with the copied virtual environment. `failing_checks` reports the last `ERROR` line of a failed build. New tests: `test_vulnerable_package_fault_is_planted_where_an_installer_exists`, `test_failing_checks_of_a_failed_build_names_the_error_line`.
- Verification: `pytest -q tests/ci` -> 56 passed. `scripts/ci_local.py selftest --faults 7b` at commit `1bf3eb6` (`reports/ci/faulty-change-selftest-20261208T090107Z.json`): control run passed; with the fault `build:model-api` passed and `scan:model-api` failed with 8 fixable HIGH findings in urllib3 1.26.4 (`caught_by_expected_stage` true).

### One example value on a pushed branch failed the secret scan of every open pull request
- Stage: integration / CI workflow (M3)
- Detected: 2026-12-08, `secret scan (gitleaks)` failed with `leaks found: 1` on pull requests #26 and #27 (and blocked the self-merging digest pull request #25), although #26 changes no file with a secret-like value. The scan reported 51 commits; a local scan of `main` alone covers 37 and finds nothing.
- Cause: the job checks out with `fetch-depth: 0`, which fetches every branch, and gitleaks scans all refs. Branch `m3-airflow-platform` (pull request #27) added `AIRFLOW_FERNET_KEY` to `deploy/.env.example` with the documented fake development value that `compose/.env.example` already holds; the allowlist entry named only the Compose file, so rule `generic-api-key` matched (`deploy/.env.example`, line 49, commit `24f594a`). The value decodes to `dev-only-fernet-key-not-secret!!`; no real key was committed.
- Resolution: a second allowlist entry in `.gitleaks.toml` for `deploy/.env.example` with the same exact value and a review date. The scan over all refs is kept: a finding on any pushed branch stays visible in every run until it is resolved.
- Verification: local scan with the pinned image over all refs and the new configuration -> `no leaks found`; on GitHub the job passes on pull request #27, and on #25 and #26 after #27 is merged and their runs are repeated.

### Tests coupled to the deployed model version failed the promotion pull request
- Stage: integration / CI workflow, `unit (other)` (M3 closed-loop run)
- Detected: 2026-12-08, pull request #35 (`promote/model-v2`, opened by the promotion DAG; it changes only `model.version: 1` to `2` in `deploy/kind/model-api-values.yaml`): CI run 48147157881, job `unit (other)` with 15 failed tests (6 in `tests/deploy/test_reset_model_version.py`, 6 in `tests/promotion/test_service.py`, 2 in `tests/promotion/test_cli.py`, 1 in `tests/promotion/test_values.py`). The pull request was not merged and the promotion run failed (`not_merged`).
- Cause: the tests read the committed values file and assumed `model.version: 1`. The fixture `fake_github` (`tests/promotion/conftest.py`) seeded the fake GitHub's `main` with the file as committed, and the service and CLI tests expect `main` to start at version 1; `test_real_values_file_keeps_every_other_byte` asserted version 1; the reset-script tests built their start content by replacing the text `version: 1`, and the dry-run test expected the line `version: 1` on disk. Every promotion changes this file, so the pull request of the promotion itself broke the tests.
- Resolution: only tests changed. The fake GitHub is seeded with the committed file normalised to `model.version` 1 with the framework's `replace_int`; the test of the real file reads the version on disk (any integer >= 1) and edits it to that version + 17 and back; the reset-script tests derive their start content with `replace_int` from the normalised file, and the dry run targets the version on disk + 4.
- Verification: with the worktree's values file set by hand to `model.version` 2, 3, 5 and 17, and with the committed version 1, `uv run pytest -q tests/promotion tests/deploy tests/ci` -> `349 passed, 1 deselected` each time (five runs, 9 December 2026); the values file is unchanged in the commit.

### The secret scan of the promotion pull request failed on findings of another pushed branch
- Stage: integration / CI workflow, `secret scan (gitleaks)` (M3 closed-loop run)
- Detected: 2026-12-08, pull request #35, CI run 48147157881, job `secret scan (gitleaks)`: `57 commits scanned`, `leaks found: 15`, exit code 1. The run of `main` at 18:13 UTC (48127572175) had passed.
- Cause: the same mechanism as "One example value on a pushed branch failed the secret scan of every open pull request" above: the checkout fetches `+refs/heads/*` (the log lists `main`, `m4-detection-tests`, `m4-replay-analyse`, `promote/model-v2` and `pull/35/merge`) and gitleaks scans all of them with the `.gitleaks.toml` of the pull request's merge commit. Branch `m4-detection-tests` (head `1b6bfde`, pushed before the run) holds `reports/detection-20261208/PR7A.json`, `PR7B.json` and `repeat-pr7b/PR7B.json`, each with five `fit_key` values (sha256 hashes of fit requests, no credentials) that rule `generic-api-key` matches: 3 files x 5 = 15. Their allowlist entry existed only in that branch's `.gitleaks.toml`, not on `main`. The job log names no file; the files and count come from the branch content.
- Resolution: the allowlist entry reached `main` with pull request #36 (merged 2026-12-08 21:29 UTC). Rule for the work: a branch whose result files need an allowlist entry is pushed only together with its pull request, and that pull request is merged before other pull requests are opened.
- Verification: `secret scan (gitleaks)` passed on pull request #36 (run 48164946769) and on `main` after its merge (run 48165716588).

### Promotion pull request blocked by the image scan: stale build cache in CI
- Stage: integration / CI workflow, `vulnerability scan` (final replay, month end of 2024-06, 9 December 2026)
- Detected: the `promotion` run `manual__2026-12-09T10:50:54.976428+00:00` ended as failed in task `not_merged` (reason `checks_failed`, 10:54:51Z) on pull request #48. CI run 48285373393: `vulnerability scan (model-api)` and `vulnerability scan (training)` failed with CVE-2026-136270 (HIGH, fixed) in `libc-bin` and `libc6`, installed `2.41-12+deb13u5`, fixed `2.41-12+deb13u6`; `vulnerability scan (mlflow)` passed. The same scans had passed on pull request #47 at 08:22Z.
- Cause: the jobs `build (model-api)` and `build (training)` took the layer `RUN apt-get update && apt-get upgrade ...` from the GitHub Actions build cache (log lines `#13 CACHED`, `#14 CACHED`). The cached layers were written on 7 December (cache blobs created 2026-12-07T09:34Z), before Debian published the fixed package. The Dockerfiles run `apt-get upgrade` to take such fixes, but a cached layer is never run again. The Trivy database listed the fix between 08:22Z and 10:53Z on 9 December.
- Resolution: (1) by hand, 9 December 2026, 11:27:44Z to 11:29:54Z: the 156 cache entries `index-model-api-*` and `index-training-*` were deleted with `gh cache delete`, so that the next CI run built both images without the cache. No file of the repository was changed and nothing was deployed. (2) This change: the `build` job of `ci.yml` sets `no-cache: true` and no longer reads the cache (`cache-from` removed; `cache-to` stays, because the `scan` job loads the image of the same run from it), and the local stage `build:*` of `scripts/ci_local.py` passes `--no-cache`. Cost: about 1.5 minutes per CI run. (3) Pull request #48 was closed without a merge at 11:46:42Z with a comment that gives this cause; model version 3 was never deployed, and version 2 went on serving until version 4. (4) The release workflow (`release.yml`) gets the same change in a later pull request (number: to be added).
- Verification: CI run 48296710043 on pull request #50 (head `270338c`, 9 December 2026, all 22 checks passed). In the logs of `build (model-api)` and `build (training)` the step `RUN apt-get update && apt-get upgrade ...` is executed (`#12 [runtime 2/5]` and `#9 [stage-1 2/11]`) and no line of either build log says `CACHED`. In `vulnerability scan (model-api)` and `vulnerability scan (training)` the layers are loaded from the cache that this run wrote (`importing cache manifest from gha`, then `CACHED` for every layer) and the gate passed. The Trivy report of both images lists `libc6` and `libc-bin` at `2.41-12+deb13u6`, the fixed version. After the cache entries were deleted, the CI run 48260734845 of `main` (`2243b43`) was run again by hand (attempt 2, `success`, completed 11:40:49Z). The first promotion after #50 was merged, pull request #51 (version 4, opened by the App at 12:11:31Z), passed `CI result` in run 48299042303 and was merged by the App at 12:16:36Z (`reports/replay/final-20261209/records.json`, `collected-20261210T033927Z/github/pull_requests.json`); docs/final-replay.md, sections 2 and 4.

### A unit test that counts the rows of a sampler thread failed on `main`
- Stage: integration / CI workflow, `unit (other)` (load-test tool, 9 December 2026)
- Detected: CI run 48298942899 (event push, `main`, commit `4d2c70f`, 12:11Z): job `unit (other)`, `tests/deploy/test_load_test.py::test_trial_is_marked_and_writes_its_folder`, `assert len(samples) >= 3` with `len(samples)` 2 (the header and one `before` sample at `t_s` 0.0), 1 failed and 921 passed. The same tree (`b2b8da1`) had passed in the pull-request run 48297694573 of #50, and the next commit `74bba52` passed on `main` (run 48299908405). The test came with pull request #46.
- Cause: read from the code, not reproduced. The test sets `SAMPLE_INTERVAL_S` to 0.01 s, and the fake `attack` and `sleep` return at once, so the whole fake trial lasts a few milliseconds. `Sampler` (`scripts/load_test.py`) takes one sample when it starts and then one every interval from its own thread. When the trial ends before the thread's first tick, the folder holds only the first sample (the return-to-minimum check then accepts it, because the end of the last level rounds to 0.0 s). How many rows the thread writes depends on how the runner schedules it. Another test with the same weakness: `tests/harness/test_replay_driver.py::test_background_load_follows_wait_rollout` asserts `requests_sent > 0` for a thread that has about 80 ms to run (it did not fail in any run seen).
- Resolution: tests only; `scripts/load_test.py` is unchanged. In the trial test the fake `attack` call returns only after the sampler has read the cluster three times (bounded by 30 s, so a slow runner makes the test slower, not failing), as the real 20 s attack lasts for many samples; the test also checks that `result["samples"]["count"]` equals the number of rows in `samples.csv`. In the replay-driver test the fake sleep waits (bounded by 30 s) for the first request of the background thread while that thread runs.
- Verification: each repaired test was run 100 times in a loop (`test_trial_is_marked_and_writes_its_folder` and `test_background_load_follows_wait_rollout`): 0 failures in 100 for both. The two test files `tests/deploy/test_load_test.py` and `tests/harness/test_replay_driver.py` passed (61 tests). CI run 48352842354 on pull request #52 (head `d1edbd0`, 9 December 2026): all 22 checks passed. The cause was read from the code and the log, and the failure itself was not reproduced (a stub with a slow sampler did not make the old test fail). The verification therefore shows that the repaired tests pass, not that the old failure can be forced.
