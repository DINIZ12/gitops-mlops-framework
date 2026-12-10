# Continuous integration (FR6)

Requirement FR6: *run CI on every pull request before merge: linting, unit, data-contract,
DAG-integrity, API and model-behaviour tests, image build and vulnerability scan.* Its
verification method is "faulty-change tests": plant a defect and show that CI goes red.

The workflow first ran on GitHub on 2026-12-07 (run 47790853475, repository
`DINIZ12/gitops-mlops-framework`): 15 of 17 jobs passed, both `vulnerability scan` jobs failed
(see "Vulnerability findings"). Before that every stage was run locally with
`scripts/ci_local.py`, which runs the same tools, the same pinned versions and the same order
as the workflow. What is and is not exercised is listed at the end.

## Files

| File | Purpose |
|---|---|
| `.github/workflows/ci.yml` | CI on every pull request, every push to `main`, and by hand |
| `.github/workflows/release.yml` | Release: push and scan the two images, open a self-merging digest PR (see "Release") |
| `.github/dependabot.yml` | Weekly updates of actions, `uv.lock` and base images (7-day cool-down); paused, see "What has run on GitHub" |
| `scripts/ci_local.py` | The same stages on this machine; JSON report; faulty-change self-test |
| `tests/dags/check_dags.py` | DAG integrity checker, runs inside the pinned Airflow image |
| `tests/dags/test_check_dags.py` | Unit tests of the checker + static checks of `dags/` (no Airflow needed) |
| `tests/ci/test_ci_local.py` | Unit tests of the runner, the workflow files and the fault definitions |
| `scripts/check_drift_reference.py`, `tests/monitoring/evidently-requirements.txt` | Drift statistics compared with Evidently 0.7.23 in a separate pinned environment |
| `tests/ci/test_release_workflow.py` | Guards of `release.yml`: trigger paths, App token, permissions, scan order, `dags/pipeline_images.json` |
| `.gitleaks.toml`, `.hadolint.yaml`, `.trivyignore` | Scanner configuration (every exception has a reason and a review date) |
| `.pre-commit-config.yaml` | Local hooks: ruff, hygiene, gitleaks, actionlint, hadolint |
| `reports/ci/` | Raw outputs of the local runs (JSON, CSV) |

## Stages

One GitHub job per stage, so a red job names its stage. The local runner prints one line per
stage in the same order.

| # | Stage (local name) | GitHub job | Tool | Fails when |
|---|---|---|---|---|
| 1 | `lint` | `lint (ruff)` | ruff 0.17.4 from `uv.lock` | any `ruff check` finding or a file `ruff format` would change |
| 2 | `secrets` | `secret scan (gitleaks)` | gitleaks 8.30.1 (container), full history | any finding not allowlisted in `.gitleaks.toml` |
| 3 | `unit:data-contract` | `unit (data-contract)` | pytest | a test in `tests/validation` fails |
| 4 | `unit:features-common` | `unit (features-common)` | pytest | `tests/features`, `tests/common` |
| 5 | `unit:model-behaviour` | `unit (model-behaviour)` | pytest | `tests/training`, `tests/model`, `tests/registry` (gate, behaviour tests, registry) |
| 6 | `unit:api` | `unit (api)` | pytest | `services/model-api/tests` |
| 7 | `unit:other` | `unit (other)` | pytest | every other test folder (`tests` minus the folders above; new folders land here automatically) |
| 8 | `coverage` | `coverage (combined)` | coverage.py | combined branch coverage of `mlops_framework` + `model_api` below 85 % |
| 8a | `drift-reference` | `drift statistics vs Evidently 0.7.23` | `scripts/check_drift_reference.py` in its own environment (`uv run --isolated --no-project --python 3.13 --with-requirements tests/monitoring/evidently-requirements.txt`: evidently 0.7.23, pandas 3.0.6, numpy 2.5.4, every package pinned with hashes) | a drift score of `mlops_framework/monitoring/stats.py` differs from Evidently's by more than a relative 1e-9 on the fixed samples, or Evidently chose another statistic (decision D14; see `docs/monitoring.md`) |
| 9 | `dag-integrity` | `DAG integrity (Airflow 3.3.2)` | `tests/dags/check_dags.py` in `apache/airflow:3.3.2-python3.13` | import error, duplicate `dag_id`, task without owner, heavy library imported at module level, a file slower than 5 s to import, or no DAG at all |
| 10 | `workflow-lint` | `workflow lint (actionlint)` | actionlint 1.7.12 (with shellcheck) | any finding in `.github/workflows/*` |
| 11 | `dockerfile-lint` | `Dockerfile lint (...)` | hadolint 2.15.1 + `trivy config` | hadolint warning or error; HIGH/CRITICAL Dockerfile misconfiguration (e.g. DS002 "runs as root") |
| 12 | `helm-lint` | `Helm chart lint` | helm v4.3.1 | `helm lint` fails for a chart under `deploy/charts/`; `helm template` with `<chart>/ci/*values.yaml` fails. Skipped (not failed) when there is no chart |
| 13 | `build:training`, `build:model-api`, `build:mlflow` | `build (...)` | docker buildx | the image does not build (context = repository root for training and model-api, `docker/mlflow` for mlflow, as in Compose and the cluster bootstrap) |
| 14 | `scan:training`, `scan:model-api`, `scan:mlflow` | `vulnerability scan (...)` | Trivy 0.76.2 | any CRITICAL or HIGH vulnerability **that has a fix**; all others are reported (JSON artefact / CSV) |
| 15 | (GitHub only) | `CI result` (job id `ci-ok`) | `jq` over `toJSON(needs)` | any job it `needs` (every other job) has a result other than `success`; a skipped or cancelled job fails it too. Runs with `if: always()`, needs no checkout |

Since milestone M3 `ci.yml` reports 22 checks (21 before the `drift-reference` job was added;
the counts of 21 below are those of the M2 runs) and `ci_local.py` has 19 stages (18 before).
`tests/ci/test_ci_local.py::test_number_of_checks_and_local_stages` pins both numbers.

`CI result` is the check to mark as required in the branch-protection rule: the matrix jobs have
generated names, and a job skipped because a dependency failed would otherwise count as passed.
`tests/ci/test_ci_local.py::test_ci_ok_aggregates_every_other_job` fails when a job of `ci.yml`
is missing from its `needs` list, so a new job must be added there.

Data-contract tests (FR6) = stage 3; model-behaviour tests = stage 5 (gate conditions,
raw-prediction behaviour tests, registry rules); API tests = stage 6.

GitHub details: `uv sync --frozen` with the uv cache of `astral-sh/setup-uv` keyed on
`uv.lock`; workflow-level `permissions: contents: read`; a concurrency group per PR/ref
(cancels superseded PR runs, never runs on `main`); `timeout-minutes` on every job; `build`
waits for `lint` and `dockerfile-lint`; `scan` loads the image from the BuildKit GHA cache
written by `build` (no image upload between jobs). `build` itself reads no layer cache
(`no-cache: true`, about 1.5 minutes more per run), because the Dockerfiles run `apt-get upgrade`
to take Debian security fixes and a cached layer is never run again; the local stage `build:*`
passes `--no-cache` for the same reason (`docs/issues/ci.md`, incident of 9 December 2026). Unit groups upload `.coverage.<group>` and a
JUnit file; the `coverage` job combines them.

## Running it locally

From the repository root (Docker Desktop running; Python tools come from the locked `.venv`,
everything else from pinned containers; `helm` from `PATH` or `~/.local/bin/helm.exe`):

```sh
uv run python scripts/ci_local.py                       # every stage, writes reports/ci/ci-local-<UTC>.json
uv run python scripts/ci_local.py --stages lint,unit    # a subset; aliases: unit, build, scan
uv run python scripts/ci_local.py --skip build,scan     # everything except the images
uv run python scripts/ci_local.py --stages unit:api     # one test group
uv run python scripts/ci_local.py --trivy-rows          # also every vulnerability as CSV
uv run python scripts/ci_local.py --list                # stage names
```

Exit code 1 when a required stage fails (a skipped stage never fails the run). Images are
tagged `mlops-training:ci`, `mlops-model-api:ci` and `mlops-mlflow:ci`. The Trivy database is cached outside the
repository in `%LOCALAPPDATA%\mlops-ci\trivy-cache` (`--trivy-cache` to change it). The
runner never pushes, never touches the Compose project and never prunes anything.

Differences from GitHub: locally `uv run --no-sync` uses the existing `.venv` (run
`uv sync --frozen --all-extras --all-packages` first on a fresh clone, and again after every
change of `uv.lock` or `pyproject.toml`: the runner does not sync the environment, and a
package missing from it fails the stage that imports it, see `docs/issues/ci.md`); gitleaks scans the
committed history only (as on GitHub), not uncommitted edits; the local run lints the whole
working tree, including other people's uncommitted files.

Pre-commit (`uv run pre-commit install`) runs ruff, the hygiene hooks, gitleaks (with
`.gitleaks.toml`), actionlint and hadolint on each commit, with the same pinned images.

## Release

`release.yml` publishes the two images that run in the cluster and proposes their deployment.
It starts on a push to `main` that changes an image input, or by hand (`workflow_dispatch`).

1. **Trigger.** The `paths` filter lists what the two Dockerfiles copy from the build context
   (`src/**`, `configs/**`, `services/model-api/Dockerfile`, `services/model-api/pyproject.toml`,
   `services/model-api/src/**`, `docker/training/Dockerfile`, `pyproject.toml`,
   `uv.lock`, `README.md`, `.python-version`), plus `.dockerignore` and the workflow itself.
   `deploy/**`, `dags/**`, `docs/**` and `tests/**` are not inputs: the digest pull request
   (step 4) changes only the values file and `dags/pipeline_images.json`, so it cannot start
   another release.
2. **Build and push** (job `images`, one leg per image). Each image goes to
   `ghcr.io/<lower-case owner>/mlops-<image>:<commit SHA>` with provenance (`mode=max`), an
   SBOM and the OCI labels `source`, `revision` and `licenses`. The build reads no layer cache
   (`no-cache: true`), so the `apt-get upgrade` layer is run again for every release. The MLflow server image is not
   released.
3. **Scan.** The pushed image is scanned by its digest with the Trivy image pinned in `ci.yml`
   and the same gate as the `scan` job there (fixable CRITICAL/HIGH fail, `.trivyignore`
   honoured). The digest is exported only after the scan.
4. **Digest pull request** (job `helm-digest-pr`, only if both legs succeeded). `yq` writes
   `image.repository` and `image.digest` into `deploy/kind/model-api-values.yaml`, and `jq`
   writes the training image reference (`ghcr.io/...@sha256:<64 hex>`, validated like the
   model-api one) into `dags/pipeline_images.json`, whose only key is `training`. The file is
   delivered to Airflow together with the DAG files, so the pipeline pods run the training
   image by digest (SR2.2). Both files are in one commit. The pull
   request on the fixed branch `release/model-api-digest` (updated in place by a newer release)
   is opened as a GitHub App, so that `ci.yml` runs on it, and `gh pr merge --auto --squash`
   enables auto-merge: it merges when `CI result` is green. `GITHUB_TOKEN` has `contents: read`
   only in that job. The chart's own `values.yaml` and `model.version` are not touched.

One-time setup: a GitHub App installed on the repository with Contents: write and Pull
requests: write; the repository variable `RELEASE_APP_CLIENT_ID` and the secret
`RELEASE_APP_PRIVATE_KEY`; auto-merge enabled; `CI result` required on `main`. Note on GHCR:
packages of a private repository are private and would have to be made public once in the web UI
(or given a pull secret) before a cluster can pull them. This was not needed here: the kind node
pulled the released image from GHCR without credentials in every bootstrap since 2026-12-07 (for
example `reports/cluster/bootstrap-20261207T112416Z.json`).

Deployment: the kind cluster runs the released image from GHCR by digest. Argo CD (Application
`deploy/argocd/apps/model-api.yaml`) polls `main` every 60 s and syncs the chart with
`deploy/kind/model-api-values.yaml`, so the merged digest pull request is the deployment; the
bootstrap neither builds nor loads the API image (`docs/cluster.md`, "GitOps with Argo CD").

### The three release runs of 2026-12-07

Raw files: `reports/ci/github/release-run-<id>.json` (jobs with start and end times),
`reports/ci/github/pr-<n>.json` (pull requests) and the git history of
`deploy/kind/model-api-values.yaml` (digests). The run duration is `updatedAt` minus `createdAt`
of the run; the job durations are `completedAt` minus `startedAt`; the last time is the
`mergedAt` of the digest pull request minus the `mergedAt` of the source pull request. All
times are UTC; GitHub gives them with a resolution of 1 s.

| | Run 1 | Run 2 | Run 3 |
|---|---|---|---|
| Run id | 47804279519 | 47806257501 | 47818352255 |
| Source pull request, commit | #4, `2a175d1` | #6, `18a7e50` | #9, `4ef048e` |
| Start (run created) | 10:51:29 | 11:03:38 | 12:16:25 |
| Run duration | 128 s | 124 s | 146 s |
| Job build and push (model-api) | 95 s | 100 s | 93 s |
| Job build and push (training) | 102 s | 82 s | 122 s |
| Job pull request with the model-api digest | 21 s | 18 s | 19 s |
| Digest pull request | #5 | #7 | #10 |
| Source merge to digest merge | 351 s | 346 s | 359 s |
| model-api digest | `sha256:2efb991b6b2a53047598051d22017b4c5e7660f2ab91b1b4e6b4960344b6f99d` | `sha256:1c82574bf39edcfe14f972a7599bd838ab0944d11f54556bb9c455ecc01dd9d2` | `sha256:d8d6d62498f8c8a833f4b1e3d0e177d10ed2ce45f73469dfd5b95bd4358fb4bf` |

All three runs and all their jobs concluded `success`. The step "Scan the pushed image by digest
(fail on CRITICAL or HIGH that has a fix)" succeeded in every build job of every run (6 of 6),
so no released image had a fixable CRITICAL or HIGH finding. Each digest pull request was
opened and merged by `app/gitops-mlops-bot` with 21 of 21 checks passing, `CI result` included.

One deployment was measured from the merge of #9 to the new pod serving: the digest pull
request merged 359.0 s after the source merge, Argo CD saw the commit 58.8 s later, the new pod
was ready 448.5 s and the service reported the new build 449.9 s after the source merge, the
old pod was gone after 456.8 s, and 4,997 requests during it had 0 failures. The event table
and the method are in `docs/cluster.md`, "One deployment through CI/CD and Argo CD
(2026-12-07)"; the source is `reports/cluster/gitops-deploy-20261207T121600Z.json`.

A second deployment was timed on 10 December 2026 on the final system (canary Rollout): source
pull request #59 merged at 05:12:36Z, release run 48477780210 (`success`; build and push
model-api 103 s, training 137 s, digest pull request job 20 s), digest pull request #60 opened
and merged by `app/gitops-mlops-bot` with 22 of 22 checks successful. The digest pull request
merged 427.0 s after the source merge, Argo CD saw the commit 119.7 s later, the service reported
the new build 586.1 s and the old pod was gone 884.7 s after the source merge, the new pods were
ready 595.1 s after the digest merge, and 10,722 requests during it had 0 failures; no manual
step. The event table and the method are in `docs/cluster.md`, "Timed deployment through CI/CD
and Argo CD (2026-12-10)"; the source is `reports/cluster/gitops-deploy-20261210T051159Z.json`.

## Faulty-change self-test

```sh
uv run python scripts/ci_local.py selftest --workdir "<scratch folder outside the repo>"
```

It unpacks `git archive HEAD` into `<workdir>/tree`, copies the CI files of the working tree on
top (they are not committed yet), creates the locked environment there (`uv sync --frozen
--all-extras --all-packages`) and a private git repository inside the copy (the real
repository is never touched; no `git worktree`). It first runs every relevant stage on the
unmodified copy (control run), then plants one fault at a time, runs the relevant stages,
reverts the fault, and records which stages went red **compared with the control run** (for
a scan stage that is already red: which new fixable CRITICAL/HIGH findings appeared). Report:
`reports/ci/faulty-change-selftest-<UTC>.json`.

### Run of 2026-12-08

Raw files: `reports/ci/faulty-change-selftest-20261208T083054Z.json` (all 11 faults, source
commit `620d3a8`), `reports/ci/faulty-change-selftest-20261208T090107Z.json` (fault 7b again
after its repair, source commit `1bf3eb6`), console logs `reports/ci/ci-local-20261208-log.txt`
and `reports/ci/faulty-change-selftest-7b-20261208-log.txt`.

The control run on the unmodified copy passed all 10 relevant stages. Every planted fault turned
the pipeline red (11 of 11); 10 of 11 were caught by the stage that is meant to catch them:

| Fault | Planted change | Expected stage | Stages that went red | Expected stage red | seconds |
|---|---|---|---|---|---:|
| 1-lint | lint error: unused import added to common/months.py | `lint` | `lint` | yes | 150.3 |
| 2a-record-rule-config | record rule: max_duration_min 60 -> 90 in configs/data_contract.yaml | `unit:data-contract` | `unit:data-contract`, `unit:features-common` | yes | 164.5 |
| 2b-record-rule-default | record rule: RecordRules.max_duration_min default 60 -> 90 in common/config.py | `unit:features-common` | `unit:features-common` | yes | 147.2 |
| 3a-tolerance-fail | contract tolerance: non_positive_duration fail 0.01 -> 0.10 | `unit:data-contract` | `unit:data-contract`, `unit:features-common`, `unit:model-behaviour` | yes | 144.3 |
| 3b-tolerance-warn | contract tolerance: duration_over_60min warn 0.03 -> 0.05 | `unit:data-contract` | `unit:data-contract`, `unit:features-common` | yes | 145.0 |
| 4a-api-distance | API validation removed: trip_distance gt=0 | `unit:api` | `unit:api` | yes | 145.6 |
| 4b-api-batch-size | API validation removed: max trips per request | `unit:api` | `unit:api` | yes | 144.2 |
| 5-dag-import-error | DAG file with an import error (dags/selftest_broken.py) | `dag-integrity` | `lint`, `dag-integrity` | yes | 143.8 |
| 6-gate-operator | gate condition (i): <= flipped to >= | `unit:model-behaviour` | `unit:model-behaviour` | yes | 148.5 |
| 7a-dockerfile-root | model-api Dockerfile runs as root (USER line removed) | `dockerfile-lint` | `dockerfile-lint` | yes | 20.8 |
| 7b-vulnerable-package | model-api image gets a known-vulnerable package (urllib3 1.26.4, CVE-2021-33503) | `scan:model-api` | `build:model-api` | **no** | 21.5 |

The times are the whole run for one fault (all relevant stages), 1375.7 s in total; the
complete self-test with the control run took 27 min 54 s (08:30:54Z to 08:58:48Z, console log).
Inside the self-test `unit:other` counts 276 passed tests against 287 in the repository,
because the guard test of the 11 fault definitions is skipped while a fault is planted.

**Fault 7b did not reach the scan.** The fault added `RUN pip install urllib3==1.26.4` to the
runtime stage of the model-api Dockerfile. Since the image hardening that stage has no pip, so
the build failed (`pip: not found`) and `scan:model-api` had nothing to scan. The change was
still stopped, but not by the vulnerability gate. The fault now installs the package with
`uv pip install` in the builder stage (`docs/issues/ci.md`). Run again on its own at commit
`1bf3eb6`: control run passed (3 stages); with the fault `dockerfile-lint` and `build:model-api`
passed and `scan:model-api` failed with 8 fixable HIGH findings, all in urllib3 1.26.4
(CVE-2021-33503, CVE-2023-43804, CVE-2025-66418, CVE-2025-66471, CVE-2026-21441, CVE-2026-44431, CVE-2026-97687, CVE-2026-97689); 67.3 s. With this, each of the 11 faults is caught by its expected stage.

The run of 2026-11-12 (`faulty-change-selftest-20261112T185810Z.json`, source commit `210c5df`)
caught 11 of 11 by the expected stage; its control run already had `scan:model-api` red, so
fault 7b was judged there by the new findings it added.

### Run of 2026-12-10

Raw files: `reports/ci/faulty-change-selftest-20261210T060008Z.json` (all 11 faults, source
commit `cb00710`) and the console log `reports/ci/faulty-change-selftest-20261210-log.txt`.
The fault titles and the stages run for each fault are the same as in the file of 8 December.

The control run on the unmodified copy passed all 10 relevant stages. Every planted fault turned
the pipeline red, and each was caught by the stage that is meant to catch it (`caught` 11,
`caught_by_expected_stage` 11):

| Fault | Expected stage | Stages that went red | Caught | Expected stage red | seconds |
|---|---|---|---|---|---:|
| 1-lint | `lint` | `lint` | yes | yes | 448.9 |
| 2a-record-rule-config | `unit:data-contract` | `unit:data-contract`, `unit:features-common` | yes | yes | 443.5 |
| 2b-record-rule-default | `unit:features-common` | `unit:features-common` | yes | yes | 443.1 |
| 3a-tolerance-fail | `unit:data-contract` | `unit:data-contract`, `unit:features-common`, `unit:model-behaviour` | yes | yes | 448.4 |
| 3b-tolerance-warn | `unit:data-contract` | `unit:data-contract`, `unit:features-common` | yes | yes | 448.8 |
| 4a-api-distance | `unit:api` | `unit:api`, `unit:other` | yes | yes | 441.1 |
| 4b-api-batch-size | `unit:api` | `unit:api` | yes | yes | 441.6 |
| 5-dag-import-error | `dag-integrity` | `lint`, `dag-integrity` | yes | yes | 445.1 |
| 6-gate-operator | `unit:model-behaviour` | `unit:model-behaviour` | yes | yes | 444.9 |
| 7a-dockerfile-root | `dockerfile-lint` | `dockerfile-lint` | yes | yes | 24.6 |
| 7b-vulnerable-package | `scan:model-api` | `scan:model-api` | yes | yes | 91.4 |

Totals: 11 of 11 caught, 11 of 11 by the expected stage. The fault runs took 4,121.4 s together
(sum of the column), the control run 581.2 s (console log), and the complete self-test 79 min
28 s (06:00:08Z, `started_utc`, to 07:19:36Z, last line of the console log).

Two red-stage results differ from 8 December. Fault 4a also turned `unit:other` red
(`tests/harness/test_detection.py::test_accept_uses_the_service_request_model`, besides three
tests of `unit:api`). Fault 7b reached the scan: `dockerfile-lint` and `build:model-api` passed
and `scan:model-api` failed with 8 fixable HIGH findings.

**Duration compared with 8 December** (27 min 54 s then, 79 min 28 s now). Each fault with seven
stages took 441.1 to 448.9 s, against 143.8 to 164.5 s on 8 December; fault 7b took 91.4 s
against 21.5 s, because on 8 December its build failed and the scan had nothing to scan. The
self-test files record only the time per fault; the two console logs give the time per stage.
Over the control run and the 11 faults the stage times add up to 4,698.3 s, against 1,646.5 s
on 8 December. Of the difference of 3,051.8 s, 2,829.4 s fall on two stages:
`unit:model-behaviour` took 186.5 to 207.3 s per run (8 December: 72.8 to 93.7 s) and
`unit:other` 184.0 to 198.6 s (8 December: 21.9 to 30.7 s). Both groups ran more tests than on
8 December (control run: 164 against 105, and 911 against 276). Whether the added tests alone
explain the longer times, or other work on the machine contributed, was not examined.

## Measured results (this machine)

Raw files: `reports/ci/ci-local-20261208T082646Z.json` and the console log
`reports/ci/ci-local-20261208-log.txt`. `uv run python scripts/ci_local.py` ran all 18 stages on
2026-12-08 at commit `620d3a8` (the head of `main`): status `pass`, 246.4 s, 791 unit tests
passed. The kind cluster was running idle, the Compose stack was stopped and nothing else of the
project ran. Two fields of the report need a remark: `git.dirty` is `true` only because the
script counts untracked files and the new result files under `reports/` were not committed yet
(no tracked file was changed); the `note` field ("shared machine") is a fixed text of the script.

| Stage | Result | seconds | Detail |
|---|---|---:|---|
| `lint` | pass | 0.3 | ruff check 0 findings; format 0 files to reformat |
| `secrets` | pass | 3.3 | gitleaks (git mode) 0 findings |
| `unit:data-contract` | pass | 10.8 | 68 passed |
| `unit:features-common` | pass | 14.3 | 234 passed |
| `unit:model-behaviour` | pass | 75.0 | 105 passed |
| `unit:api` | pass | 18.9 | 97 passed |
| `unit:other` | pass | 23.3 | 287 passed |
| `coverage` | pass | 1.0 | combined branch coverage 95.45 % over 5 groups (minimum 85 %) |
| `dag-integrity` | pass | 5.5 | 1 file, 1 DAG, 3 tasks, 0 problems |
| `workflow-lint` | pass | 0.7 | actionlint 0 findings in 2 workflows |
| `dockerfile-lint` | pass | 22.8 | hadolint: 1 info for training, 1 info for mlflow, none for model-api; trivy config: 0 HIGH/CRITICAL failures in the three Dockerfiles |
| `helm-lint` | pass | 0.3 | 1 chart (model-api) linted |
| `build:training` | pass | 2.5 | content 383.7 MB, 1.66 GB on disk |
| `build:model-api` | pass | 2.6 | content 251.6 MB, 1.08 GB on disk |
| `build:mlflow` | pass | 1.3 | content 315.6 MB, 1.36 GB on disk |
| `scan:training` | pass | 41.8 | fixable CRITICAL/HIGH 0; with a fix: 11 MEDIUM, 29 LOW; without a fix: 47 HIGH, 71 MEDIUM, 73 LOW, 12 UNKNOWN |
| `scan:model-api` | pass | 10.0 | fixable CRITICAL/HIGH 0; with a fix: none; without a fix: 47 HIGH, 70 MEDIUM, 73 LOW, 12 UNKNOWN |
| `scan:mlflow` | pass | 11.9 | fixable CRITICAL/HIGH 0; with a fix: none; without a fix: 47 HIGH, 64 MEDIUM, 72 LOW, 12 UNKNOWN |

The stages run one after the other, so their times add up (246.3 s). The build stages are not
cold build times: the same Dockerfiles had been built on this machine earlier that day. On
GitHub the jobs run in parallel on fresh runners: the 20 successful `ci` runs up to pull request
#10 took 193 to 314 s (median 239.5 s), see "What has run on GitHub, and what has not".

Two runs of all 19 stages on 2026-12-10 at commit `cb00710` (the head of `main`), raw files
`reports/ci/ci-local-20261210T053217Z.json` and `reports/ci/ci-local-20261210T054504Z.json`:

| Start (UTC) | Stages passed | Status | seconds | Remark |
|---|---:|---|---:|---|
| 05:32:17 | 18 of 19 | `fail` | 704.9 | `unit:other` stopped at the collection of `tests/promotion` (`No module named 'jwt'`): the environment of the checkout was not synced (`docs/issues/ci.md`) |
| 05:45:04 | 19 of 19 | `pass` | 903.0 | after the sync; 1,522 unit tests passed (70, 238, 164, 128 and 922 in the five groups); combined coverage 95.98 % over 5 groups |

In the passing run the longest stages were `unit:model-behaviour` (214.2 s), `unit:other`
(191.7 s) and the three builds (82.6, 85.1 and 125.2 s); on 8 December the same stages took
75.0, 23.3 and 2.5, 2.6 and 1.3 s. Why they took longer was not examined. `git.dirty` is `true`
in both files; which files made the tree dirty at that time was not recorded.

The last local run before the image hardening (`ci-local-20261112T193656Z.json`, 2026-11-12,
commit `210c5df`, 16 stages, 162.3 s) had the status `fail`: `scan:training` and
`scan:model-api` each reported 7 fixable HIGH findings (see "Vulnerability findings and fix").
All other stages passed then as well.

## Vulnerability findings and fix

First GitHub run (2026-12-07): `vulnerability scan (training)` and `(model-api)` failed on
fixable HIGH/CRITICAL findings in the Debian base layer and in the copies vendored inside pip
(see `docs/issues/ci.md`).

Fix (both images): the final stage runs `apt-get upgrade` in the existing `apt-get` layer and
removes pip (with setuptools and wheel, if the base ships them) after the install. All three
Dockerfiles use the base `python:3.13.18-slim@sha256:168d3a5d...` and the uv image
`ghcr.io/astral-sh/uv:0.12.5@sha256:e85be844...` (full digests in `docs/platform.md`);
`services/model-api/Dockerfile` used the floating tag `python:3.13-slim-trixie` before.

The MLflow server image (`docker/mlflow`) is in the same gate since 2026-12-07 (stages
`build:mlflow`, `scan:mlflow`, a leg in the `build`, `vulnerability scan` and Dockerfile lint
matrices; the cluster bootstrap builds it from the same context). It had 13 fixable HIGH findings
(Debian openssl/libssl3t64/openssl-provider-legacy/libzstd1, the pip-vendored msgpack,
setuptools and urllib3, and mlflow 3.17.2); it got the same treatment as the other two images.

The training scan had two further fixable HIGH findings in the locked environment: `mlflow 3.17.2`
(CVE-2026-53995, fixed in 3.18.0) and `semver 3.1.1` (CVE-2026-140095, fixed in 3.1.3).
`uv.lock` was changed narrowly (`uv lock --upgrade-package`): mlflow, mlflow-skinny and
mlflow-tracing 3.17.2 -> 3.18.0, semver 3.1.1 -> 3.1.3, and python-multipart 0.0.34 added (new
dependency of MLflow 3.18). `.trivyignore` is still empty.

Measured locally on 2026-12-07 (`ci_local.py --no-report`, all 18 stages pass, 494.5 s,
combined coverage 95.44 %):

| Image | Content size | On disk | Fixable CRITICAL/HIGH |
|---|---|---|---|
| `mlops-training:ci` | 383.7 MB (before the fix: 376.6) | 1.66 GB (before: 1.63) | 0 (before: 7) |
| `mlops-model-api:ci` | 251.6 MB (before: 244.5) | 1.08 GB (before: 1.05) | 0 (before: 7) |
| `mlops-mlflow:ci` | 315.6 MB | 1.36 GB | 0 (a scan of the earlier `pintest` image by the project owner: 13) |

## Action pins and how they were verified

Every third-party action is pinned to a full 40-character commit SHA, with the release in a
comment (`uses: owner/repo@<sha> # vX.Y.Z`). The SHAs were resolved on 2026-11-12 from the
GitHub REST API, unauthenticated: `GET /repos/{owner}/{repo}/releases/latest` for the newest
release tag, then `GET /repos/{owner}/{repo}/git/ref/tags/{tag}` (and
`GET /repos/{owner}/{repo}/git/tags/{sha}` for annotated tags; all nine tags here pointed
straight at commits). The raw answers are in `reports/ci/action-pins-20261112.json`.
`tests/ci/test_ci_local.py` checks that every `uses:` has a 40-hex SHA. None are unverified.

| Action | Version | Commit |
|---|---|---|
| actions/checkout | v7.0.1 | `3d3c42e5aac5ba805825da76410c181273ba90b1` |
| astral-sh/setup-uv | v10.3.3 | `68559e99cc807c1eb7e9238fd43a15bba460eec2` |
| actions/upload-artifact | v7.0.2 | `cf430e030ddbb5b0abf93d22962f4752f3646cd9` |
| actions/download-artifact | v8.0.2 | `9000827ccba6bdab643e8b6fd33ac0654aef8333` |
| docker/setup-buildx-action | v4.4.1 | `f87e5991a6d7451dcb8d9637bfbc97413f497069` |
| docker/build-push-action | v7.4.0 | `c3c9e263c25d99ce0380d002d59b67737d91b0dc` |
| docker/login-action | v4.8.0 | `8aa5831fb8d48d8f76594c7ddde61ae58019f550` |
| azure/setup-helm | v5.1.0 | `2f5e7bc67f1f9972ab16657bb795f36d8f04de0e` |
| peter-evans/create-pull-request | v8.1.3 | `3ffccacd46053766916f087ce41d627c0b8cf2d1` |
| actions/create-github-app-token | v3.4.0 | `f418cff399f7aef4c2f0ad47e25ca7a6abbdd6fc` |

Tool containers are pinned by tag **and** digest (the digests are those Docker reported after
`docker pull` on 2026-11-12): `aquasec/trivy:0.76.2`, `rhysd/actionlint:1.7.12`,
`ghcr.io/gitleaks/gitleaks:v8.30.1`, `hadolint/hadolint:v2.15.1`,
`apache/airflow:3.3.2-python3.13` (same digest as `docs/platform.md`). The tool images run as
plain containers instead of their marketplace actions, so one pin serves GitHub, the local
runner and pre-commit. Several of these releases are less than two weeks old
(`azure/setup-helm` v5.1.0, `peter-evans/create-pull-request` v8.1.3, `docker/login-action`
v4.8.0, Trivy 0.76.2); Dependabot's 7-day cool-down applies to later updates only.

## What has run on GitHub, and what has not

Source: `reports/ci/github/runs-until-pr10.json` (every workflow run up to the merge of pull
request #10, 2026-12-07 09:31:36Z to 12:25:38Z) and `reports/ci/github/pr-1.json` to
`pr-10.json`. Run durations are `updatedAt` minus `createdAt` of the run (queueing included).

- **`ci`**: 23 runs (12 for pull requests, 11 for pushes), of which 20 succeeded and 3 failed. The three failures, all on 2026-12-07: a push run on commit `f33bef3`
  (09:31:36Z, run 47790853475, the first run on GitHub: both `vulnerability scan` jobs failed on
  fixable HIGH findings in the base image, see `docs/issues/ci.md`), a pull request run on commit
  `8fbd6d6` (09:54:25Z, 3 s after #1 was opened) and a pull request run on commit `8b5cb5d`
  (10:17:19Z, 2 s after #3 was opened). For the two pull request runs the stored files hold no job
  data. Durations of the 20 successful runs: minimum 193 s, median 239.5 s, maximum 314 s.
- **`CI result`** (job `ci-ok`) is the required status check of the ruleset `main`. It was
  reported on all ten pull requests, each with 21 of 21 checks `SUCCESS`.
- **`release`**: three runs, all successful (see "Release").
- **Branch protection** has been on since 2026-12-07: repository ruleset `main` (id 28925948),
  enforcement active, no bypass actors. Rules: pull request required (0 approvals, squash merge
  only), required status check `CI result` reported by GitHub Actions, no force push, no branch
  deletion; branches need not be up to date before merging. Pull requests #1 to #10 were
  merged under or just before it with 21 of 21 checks passing (#5, #7 and #10 are the digest
  pull requests of the three release runs; they merged themselves).
- **Not exercised: Dependabot.** `.github/dependabot.yml` sets `open-pull-requests-limit: 0`
  for all three ecosystems, so version updates are paused on purpose (the tested versions stay
  fixed until the experiments are finished). No Dependabot pull request exists in
  `runs-until-pr10.json`.
- **Not exercised: a cache for the Trivy database.** On GitHub the Trivy database is downloaded
  on every scan job (no cache step yet); GHCR rate limits on that download are a known source of
  flaky scans.
