# Promotion through Git (M3, decisions D17, D22, D23)

Pipeline pods change the repository only through pull requests of the existing GitHub App:
a promotion sets `model.version` in `deploy/kind/model-api-values.yaml`, a revert sets it back,
and the ingestion step brings new DVC pointer files into `data/raw/`. Argo CD then deploys what
`main` holds. A further command watches the Argo Rollouts `Rollout` of the model API until the
release is healthy or aborted and records the realised canary shares (D5, D6). After a healthy
release, `finalize` moves `@champion` in the registry (D20, report Section 3.2.3 step 5), and
every step reports its result to the Prometheus Pushgateway.

State of this page: the code and its offline tests exist, and the promotion DAG has run against
the real GitHub repository and the kind cluster: in the closed-loop run of 8 and 9 December 2026
(docs/loop-run.md: promotions of versions 2 and 1, a rollback with revert pull request #42) and
in the final replay of 9 and 10 December 2026 (docs/final-replay.md: eight promotion runs, seven
merged by the App and released, one stopped by a failed `CI result`). See "Tested offline, and
what the real runs showed".

## Files

| File | Purpose |
|---|---|
| `configs/promotion.yaml` | Repository, branches, check name, values key, merge mode, time-outs, Rollout |
| `src/mlops_framework/promotion/github.py` | App authentication (JWT, installation token) and the REST calls |
| `src/mlops_framework/promotion/http.py` | Transport with a timeout per request and bounded retries |
| `src/mlops_framework/promotion/values.py` | Change of one integer in a YAML file, every other byte kept |
| `src/mlops_framework/promotion/service.py` | open, wait-merge, revert, publish-pointer; pull-request texts |
| `src/mlops_framework/promotion/rollout.py` | Watch of the `Rollout` through the Kubernetes API |
| `src/mlops_framework/promotion/metrics.py` | Pushgateway metrics of job `mlops_promotion` |
| `src/mlops_framework/promotion/cli.py` | `mlops promotion ...` |
| `src/mlops_framework/registry/service.py` | `promote_version` (also behind `bootstrap-champion`), `mark_reverted` |
| `src/mlops_framework/registry/cli.py` | `mlops registry promote` |
| `src/mlops_framework/ingestion/dvc.py` | `track_object_store`: DVC in a temporary workspace without Git |
| `src/mlops_framework/ingestion/cli.py` | `ingest` on an S3 store, `publish-pointer` |
| `tests/promotion/`, `tests/ingestion/test_dvc_object_store.py`, `tests/registry/test_promotion_facts.py`, `tests/registry/test_promote.py` | Offline tests against fake GitHub, Kubernetes and Pushgateway APIs and a temporary MLflow store |

## Settings

Credentials and addresses come only from the environment:

| Variable | Meaning |
|---|---|
| `MLOPS_GITHUB_APP_CLIENT_ID` | Client ID of the App (JWT issuer) |
| `MLOPS_GITHUB_APP_PRIVATE_KEY_FILE` | Path of the mounted `.pem` key file. The key is read from this file only, when a JWT is signed. It is never logged and never put into an error message, a result document or an MLflow tag. |
| `MLOPS_GITHUB_API_URL` | Default `https://api.github.com` |
| `MLOPS_KUBE_API_URL` | Kubernetes API from outside the cluster, for example `kubectl proxy` at `http://127.0.0.1:8001`. Unset in a pod: the service account is used. |
| `MLOPS_KUBE_TOKEN_FILE`, `MLOPS_KUBE_CA_FILE` | Optional bearer-token file and CA bundle for `MLOPS_KUBE_API_URL` |
| `MLOPS_PUSHGATEWAY_URL` | Pushgateway of the metrics below (same setting as the monitoring component, `pushgateway.url` in `configs/monitoring.yaml`). Unset: no push. |

`configs/promotion.yaml` (frozen Pydantic model `PromotionConfig`, `extra="forbid"`):

| Key | Value |
|---|---|
| `repository` | `DINIZ12/gitops-mlops-framework` |
| `base_branch` | `main` |
| `required_check` | `CI result` |
| `values_file`, `values_key` | `deploy/kind/model-api-values.yaml`, `model.version` |
| `promotion_branch_prefix`, `revert_branch_prefix`, `pointer_branch_prefix` | `promote/model-v`, `revert/model-v`, `data/pointer-` |
| `mode` | `auto` (default) or `manual` |
| `merge_timeout_seconds` | `auto: 3600`, `manual: 86400` |
| `poll_seconds` | 15 |
| `rollout` | `namespace: serving`, `name: model-api`, `timeout_seconds: 2400`, `poll_seconds: 5` |

## Commands

Each command prints one JSON document on stdout; logs go to stderr. Expected outcomes end with
exit code 0 and differ by fields, so that a DAG can branch on the document. Exit code 1 means an
error or a time-out; the document then has `error` (and `reason: "timeout"` for a time-out).

| Command | Outcomes (exit 0) | Exit 1 |
|---|---|---|
| `mlops promotion open --version N` | `status: "already_deployed"` (the values file at the head of `main` already holds N); `status: "opened"` with `pr`, `url`, `branch`, `head_sha`, `base_sha`, `version`, `previous_version`, `reused`, `updated` | version missing in the registry or without `@challenger`; API errors |
| `mlops promotion wait-merge --pr K [--mode auto\|manual] [--timeout S]` | `merged: true` with `merge_sha`, `merged_by`, `merged_at`; `merged: false` with `reason: "checks_failed"` (auto) or `reason: "closed"`; both with `version` (from the machine line) | K is not a pull request of this framework (`status: "refused"`); `reason: "timeout"`; API errors |
| `mlops promotion finalize --version N --pr K` | the document of `mlops registry promote` (below) plus `pr`, `merged_by`, `merge_sha`, `pushgateway` | K not merged, its machine line names another version, no merging user; N tagged `release_result=reverted`; registry refusal or reference-data failure |
| `mlops promotion revert --pr K [--timeout S]` | `status: "reverted"` with `pr` (the revert pull request), `merge_sha`, `version`, `restored_version`, `reverted_pr`, `tags_written`; `status: "not_needed"` with `current_version` when the values file no longer holds N | K not merged or without the machine line; check failed, closed, time-out; release tags not written after the merge |
| `mlops promotion wait-rollout --version N [--timeout S] [--merged-at T]` | `result: "healthy"` or `result: "aborted"` (with `message`), each with `steps`, `timeline` and `rollout_seconds` | `result`/`reason: "timeout"` (with the timeline so far); Rollout not found; API errors |
| `mlops registry promote --version N --approver NAME [--pr K]` | `status: "promoted"` or `status: "already_champion"` with `version`, `previous_champion_version`, `approver`, `tags_written`, `reference_key`, `reference_written`, `reference_mae`, `reference_validation_month`, `removed_challenger_alias` | version missing, or neither `@challenger` nor champion; no `val_mae` or `validation_month`; reference data not written |
| `mlops ingestion publish-pointer --month YYYY-MM [--timeout S]` | `status: "unchanged"`; `status: "merged"` with `change` (`new`/`updated`), `pr`, `merge_sha`, `md5` | no pointer in the raw stage; check failed or pull request closed (`status: "failed"`, `reason`); time-out |

Details:

- `open` reads the version from the registry (`@challenger` required), then the values file at
  the head commit of `main`. It creates `promote/model-v<N>` from that commit, commits the
  changed file with the blob SHA it read, and opens the pull request. Only the value of
  `model.version` changes: the line keeps its indentation, spacing, comment and line ending, and
  the parsed document must equal the original with only that value changed. An existing branch
  with an open pull request is kept and that pull request is returned (`reused: true`); if its
  file differs from the wanted content (because `main` moved), the wanted content is committed
  on the branch first, and if its title or body differ from the texts written now (for
  example a machine line with an older previous version), they are rewritten with
  `PATCH /pulls/{n}`; either change gives `updated: true`. So the machine line always names
  the version that the base branch serves now, and a later `revert` restores that one. An existing branch without an open pull request is
  deleted and created again from the head of `main`. The same rule holds for the revert and
  pointer branches. A version without training tags, such as a faulty copy that the harness
  registers for the rollback test (D28: tags `harness_fault`, `fault_source_version`,
  `registered_by=harness`), is not an error: every value that cannot be read is written as
  `not recorded`, and the body has the line `harness fault: <kind>` before the machine line.
  `registry promote` (and so `finalize`) refuses such a version before any change, because
  without the run metric `val_mae` and the tag `validation_month` it cannot write
  `reference_mae`; no value is invented.
- `wait-merge` first checks, in both modes and before any waiting, that K is a pull request of
  this framework, and refuses it otherwise (exit 1, `status: "refused"` with `reason`, no
  merge, no metric push, as for every other error): the base branch is `base_branch`; the head
  repository is `repository` (not a fork); the head branch starts with one of the three
  prefixes of `configs/promotion.yaml` (promotion, revert, DVC pointer); the body holds the
  machine line of that kind (`mlops-promotion`, `mlops-revert`, `mlops-pointer` with a valid
  month); the changed files (`GET /pulls/{n}/files`, every page; a rename counts both paths)
  are exactly the values file (promotion, revert) or exactly one DVC pointer at the path that
  `publish-pointer` writes for the month of the machine line (`reason`: `base`, `fork`,
  `branch`, `machine_line`, `files`). In auto mode the same check runs again right before the
  merge call; if the head moved since the green check, nothing is merged and the wait goes on
  with the new head.
- `wait-merge`, auto mode: when the newest check run `CI result` of the head commit has
  completed with `success`, the App merges by squash with the title `<pull-request title> (#K)`
  and the expected head SHA (`sha` in the merge call, so a commit pushed after the check is not
  merged unchecked). A merge answer 405 (not mergeable yet) or 409 (head changed) is logged and
  the wait goes on. Any completed conclusion other than `success` gives `checks_failed`. Manual
  mode never merges and reads no checks. In both modes a pull request that someone else merged
  gives `merged: true` with that login in `merged_by` (the approver for the lineage tag of D23),
  and one closed without merge gives `reason: "closed"`. After a merge the head branch is
  deleted if it is one of the three App prefixes (a branch already gone is ignored).
- `finalize` reads pull request K: it must be merged, its line `mlops-promotion: {...}` must
  name version N, and the login in `merged_by` becomes the approver (the App's bot login in auto
  mode, the person's login in manual mode). It then runs `mlops registry promote --version N
  --approver <merged_by> --pr K` as a function and pushes the result metrics. Because the merged
  pull request proves the release, N need not carry `@challenger` any more (a newer training run
  may have moved the alias in the meantime; `@challenger` then stays on that newer version). A
  version tagged `release_result=reverted` is refused (exit 1, error document, nothing
  published or tagged): a release that was taken back does not become champion later.
- `revert` reads `mlops-promotion: {...}` from the body of pull request K and always merges
  automatically (the same check rule). After the merge it sets on version N the tags
  `release_result=reverted`, `revert_pr` (the revert pull request) and `reverted_at` (UTC);
  aliases are not touched, so `@challenger` stays. If the tags cannot be written after the
  merge, the command ends with exit 1 and a document that still says `status: "reverted"`.
- `mlops registry promote` (also behind `bootstrap-champion`, with approver `bootstrap` and
  without the `@challenger` condition, and behind `finalize`, see above): called by hand, the
  version must exist and carry `@challenger` or already be the champion. The reference data of the version are published first (the function
  of `mlops monitoring publish-reference`); if that fails, no tag and no alias changes. Then the
  version tags `approver`, `promoted_at` (UTC), `previous_champion_version` (`none` when there
  was none), `promotion_pr` (when given), `release_result=promoted`, `reference_mae` (the run
  metric `val_mae`) and `reference_validation_month` are set; then `@champion` moves to N and
  `@challenger` is removed if it points at N. For the current champion no alias moves: the
  reference data are published again (unchanged content is not rewritten), missing tags are
  written, the existing promotion record is kept, and the status is `already_champion`.
  `bootstrap-champion` keeps its `--force` rule and also writes `champion_set_by` and
  `champion_set_at`; it now needs the feature tables of the version's training window.
- `publish-pointer` compares the pointer stored in the raw stage with
  `data/raw/green/<month>/green_tripdata_<month>.parquet.dvc` at the head of `main`, byte for
  byte.
- `wait-rollout` first waits until the Rollout's pod template carries version N (label
  `mlops-framework/model-version`, else env `MODEL_VERSION`) and `status.observedGeneration`
  equals `metadata.generation`. Then `healthy` = phase `Healthy`, `status.stableRS ==
  status.currentPodHash`, no pod in an old ReplicaSet and every new pod ready; `aborted` =
  `status.abort` or a condition with reason `RolloutAborted` or `AnalysisRunFailed`. A
  `Degraded` phase for any other reason is recorded and the wait goes on until the time-out
  (exit 1). The chart sets `progressDeadlineAbort`, so a canary whose pods never become ready
  ends as an abort when the progress deadline passes, not as a time-out of this watch.
  The set weight is derived from the canary steps and `status.currentStepIndex` as the
  controller does it (last `setWeight` at or before the current step; 100 past the last step).
  Pods are counted from the ReplicaSets owned by the Rollout: the one with label
  `rollouts-pod-template-hash == status.currentPodHash` is new, the others are old. A timeline
  entry (UTC time, elapsed seconds, phase, step index, set weight, new and old pods, new and old
  ready pods, ready pods, message) is written whenever one of these values changes. `steps` gives,
  per `setWeight` step, the last reading at that step or a later step before the next
  `setWeight` (so the analysis step at that weight counts): new pods, old pods and
  `share = new / (new + old)`, or `reached: false`. With `--merged-at` (the `merged_at` of
  `wait-merge`), `rollout_seconds` is the time from the merge to the end of the watch.

## Pushgateway metrics (job `mlops_promotion`)

Pushed with the helper of the monitoring component (`monitoring/metrics.py::push`), with
`pushadd` (HTTP POST): a push replaces only the metrics it carries, so the time of the last
failure survives a later success, and the rollout metrics survive the result metrics. No push
when no Pushgateway address is set. A failed push gives `pushgateway: {pushed: false, reason}`
and an entry in `warnings` in the result document; the exit code does not change. Every
document of the commands that push has the `pushgateway` block. All metrics are gauges.

| Metric | Labels | Meaning | Pushed by |
|---|---|---|---|
| `mlops_promotion_last_run_timestamp_seconds` | - | Time of the last promotion step (Unix seconds) | `finalize`, `revert` (status `reverted`), `wait-merge` (`merged: false`) |
| `mlops_promotion_last_result` | `result` = `promoted`, `reverted`, `not_merged` | 1 for the result of the last step, 0 for the two others | same |
| `mlops_promotion_last_version` | - | Model version of the last step | same (`wait-merge` only when the machine line names a version) |
| `mlops_promotion_last_failure_timestamp_seconds` | - | Time of the last revert or unmerged promotion | `revert`, `wait-merge` (`merged: false`); never by `finalize` |
| `mlops_promotion_rollout_seconds` | - | Seconds from the merge of the promotion pull request to the end of the rollout watch | `wait-rollout --merged-at` |
| `mlops_promotion_canary_share` | `step` (step index), `set_weight` | Realised share of new-version pods at a reached `setWeight` step | `wait-rollout` |
| `mlops_promotion_rollout_timestamp_seconds` | `result` = `healthy`, `aborted` | End of the last rollout watch | `wait-rollout` |

`wait-rollout` pushes only when the watch ends with `healthy` or `aborted`; a time-out (exit 1)
pushes nothing. Shares of steps that were not reached are not pushed; a share of an earlier
release with another step index stays on the gateway until it is overwritten.

## Pull-request texts

No attribution or tool signature appears in any commit message or pull-request text. The
commit message of the change equals the pull-request title; the squash commit on `main` is
titled `<title> (#K)`.

| Change | Title / commit message | Body |
|---|---|---|
| Promotion | `Promote nyc-green-duration to model version <N>` | One sentence (which key and file, from P to N), a table: model version, training run id, validation month, validation MAE of the challenger, of the champion (with its version) and of the baseline B0, gate verdict, previous version; a sentence on the merge rule; last line `mlops-promotion: {"version": N, "previous_version": P}` |
| Revert | `Revert nyc-green-duration from model version <N> to <P>` | One sentence naming pull request #K; last line `mlops-revert: {"version": N, "restored_version": P, "reverted_pr": K}` |
| DVC pointer | `Track raw data of <YYYY-MM> with DVC` | Adds/updates the pointer, md5 and size; last line `mlops-pointer: {"month": "<YYYY-MM>", "md5": "<md5>"}` |

The values in the promotion table are copied as stored: version tags `val_mae`, `b0_val_mae`,
`gate_verdict`, `validation_month`; the champion's MAE on the same month is the run metric
`champion_val_mae` and its version the run tag `champion_version` (there is no version tag for
them). A missing value is written as "not recorded". The previous version is the value in the
values file at the head of `main`.

## GitHub endpoints and App permissions

| Call | Endpoint | Permission (research part C2) |
|---|---|---|
| Installation of the repository (JWT) | `GET /repos/{owner}/{repo}/installation` | none beyond the App JWT |
| Installation token (JWT), limited to this repository | `POST /app/installations/{id}/access_tokens` | none beyond the App JWT |
| Read a file and its blob SHA at a ref | `GET /repos/{o}/{r}/contents/{path}?ref=` | Contents: read |
| Head SHA of a branch | `GET /repos/{o}/{r}/git/ref/heads/{branch}` | Contents: read |
| Create a branch | `POST /repos/{o}/{r}/git/refs` | Contents: write |
| Commit one file | `PUT /repos/{o}/{r}/contents/{path}` | Contents: write |
| Delete a merged App branch | `DELETE /repos/{o}/{r}/git/refs/heads/{branch}` | Contents: write |
| Open a pull request | `POST /repos/{o}/{r}/pulls` | Pull requests: write |
| Rewrite title and body of a reused pull request | `PATCH /repos/{o}/{r}/pulls/{n}` | Pull requests: write |
| Read / find a pull request | `GET /repos/{o}/{r}/pulls/{n}`, `GET /repos/{o}/{r}/pulls?state=open&head=<owner>:<branch>&base=main` | Pull requests: read |
| Files changed by a pull request | `GET /repos/{o}/{r}/pulls/{n}/files?per_page=100&page=` | Pull requests: read |
| Check runs of a commit | `GET /repos/{o}/{r}/commits/{sha}/check-runs?check_name=CI%20result&filter=latest` | Checks: read |
| Squash-merge | `PUT /repos/{o}/{r}/pulls/{n}/merge` (`merge_method: squash`, `commit_title`, `sha`) | Contents: write (the research found no confirmed Pull requests entry) |

Headers: `Accept: application/vnd.github+json`, `X-GitHub-Api-Version: 2026-03-10` (research
part C), `Authorization: Bearer <JWT or installation token>`. Every request has a timeout (30 s);
connection errors, 5xx, 429 and rate-limited 403 answers are retried up to 5 tries with
exponential back-off or the server's `Retry-After` / `x-ratelimit-reset` hint, capped at 60 s
per wait. A 401 renews the installation token once. The token is renewed 5 minutes before it
expires.

## Kubernetes access of `wait-rollout`

Read-only, namespace `serving`: `get` on `rollouts.argoproj.io` (`model-api`) and `list` on
`replicasets.apps` (with the Rollout's `matchLabels` as label selector). In a pod: service
account token and CA from `/var/run/secrets/kubernetes.io/serviceaccount`, API host from
`KUBERNETES_SERVICE_HOST`/`_PORT`; the token file is read on every request (projected tokens
rotate). The Rollout holds the pod template itself (`spec.template`, no `workloadRef`).

## DVC with object storage (D17)

`mlops ingestion ingest` with `MLOPS_STORAGE_KIND=s3` and DVC on (default): for every month
that is new, changed, or lacks a recorded md5 or a stored pointer, the raw object is copied into
a temporary workspace made by `dvc init --no-scm`, `dvc add`-ed, and pushed to `s3://dvc-store`
(remote `seaweedfs`, same endpoint and region as the data store; the S3 credentials reach DVC
only through the environment of its process, never a config file or an argument; analytics are
off). Only after a successful push is the pointer stored as
`green/<month>/green_tripdata_<month>.parquet.dvc` in the raw stage, with LF line endings, and
the md5 recorded in `ingest_meta.json`. A DVC failure is reported in the `dvc` block with exit
code 1; the ingested object stays. `--no-push` stores the pointer without pushing. The local
flow is unchanged. Pointer bytes equal those of the host flow for the same file (integration
test on the 2023-12 file). `publish-pointer` then brings the pointer into Git.

Training image: the `pipeline` extra already holds `dvc[s3]` (`dvc-s3`, `s3fs`). Checked on
2026-12-08 in `mlops-training:ci` without network: `dvc init --no-scm` and `dvc add` work
without `git` (not installed) as user `mlops`, the pointer has LF, and `dvc push` to
`s3://dvc-store` loads the S3 plugin and fails only with "Could not connect to the endpoint
URL". PyJWT is new in the `pipeline` extra and is in the image after the next build.

## Tested offline, and what the real runs showed

Offline (`tests/promotion/`, `tests/ingestion/test_dvc_object_store.py`,
`tests/registry/test_promotion_facts.py`), against a fake GitHub API that keeps branches,
commits, pull requests and check runs, verifies the JWT signature with a key generated at test
time and enforces the merge rules (expected head SHA, green check):

- JWT claims and RS256 signature; token cache, renewal inside the 5-minute margin, renewal
  after a 401; missing or unusable key file (the error names the file only);
- every command in the states: clean run, branch already exists (reuse, update after the base
  moved, re-creation without an open pull request),
  version already deployed, check pending then success, check failure, pull request closed by a
  person, manual mode merged by a person, time-out, API errors and rate limits with retry,
  merge answers 405 and 409;
- the values-file edit keeps every other byte (real values file, CRLF, comments, nesting);
- the machine-line round trip; revert and `not_needed`;
- `wait-rollout` on recorded status sequences: healthy canary with 1 and 4 replicas (shares
  1+1/1+1 and 1+3/2+2), aborted (flag and `AnalysisRunFailed`), time-out, a Rollout still on
  the old version at the start, a Rollout without optional fields;
- `publish-pointer` unchanged, new, different, failed check, closed, time-out;
- `registry promote` in a temporary MLflow store: order reference data, tags, alias; reference
  publication failing (nothing moves); promotion twice (repair, `already_champion`); missing
  and non-candidate versions; the bootstrap publishing the reference data;
- `finalize` with a merged, an unmerged and another version's pull request; `revert` tags and a
  tag failure after the merge; metrics on a fake Pushgateway with `pushadd` semantics (failure
  time kept after a success, shares, rollout seconds), a failed push as a warning, no push
  without an address;
- the object-store DVC path with a fake DVC, and the real DVC (no push) on a synthetic file;
- no key line, JWT or installation token in any log line, error text, result document,
  commit message or pull-request text.

Shown by the runs with the real App, repository and cluster (final replay:
`reports/replay/final-20261209/records.json` and `collected-20261210T033927Z/github/pull_requests.json`;
closed-loop run: docs/loop-run.md):

- pull requests opened by the App with the installation token start the CI workflow:
  `wait_merge` read the check `CI result` of the head commit in every promotion run of the final
  replay (conclusion `success`, or
  `failure` for pull request #48 of the final replay);
- the App merges once `CI result` is green: seven promotion pull requests of the final replay
  (#47, #51, #53 to #57) were merged with `merged_by` `gitops-mlops-bot[bot]`, and their commits
  on `main` carry the title `<pull-request title> (#K)`; in the closed-loop run the revert pull
  request #42 was merged the same way;
- `wait-rollout` against the real Argo Rollouts status: `healthy` in every merged promotion, with
  the `setWeight` steps 25 %, 50 % and 100 % reached; `aborted` in the rollback test of the
  closed-loop run;
- `dvc push` to SeaweedFS from a pipeline pod (`pushed: true` in 32 of the 33 ingestion runs of
  the final replay) and the full ingestion run with `publish-pointer` (status `unchanged` in all
  33: the pointers were already on `main`);
- `finalize` and `registry promote` against the cluster's MLflow server and S3 reference stage
  (`reference_written: true`) and the push to the real Pushgateway (`pushed: true`) in the seven
  promotions of the final replay.

Manual mode (FR15) ran twice with the real App, repository and cluster. The test of 9 December,
after the closed-loop run, is in docs/loop-run.md, section 5
(`reports/replay/m3-manual-approval-20261209/`). The test of 10 December ran on the final system
after the final replay (`reports/replay/final-manual-approval-20261210/`):

- **Precondition** (`set-challenger.json`, 07:58:01): the alias `challenger` was set by hand on
  version 1 (before: `champion` = 9; after: `challenger` = 1, `champion` = 9), because the
  promotion accepts only a challenger.
- **Run** `replay__promotion__20261210T075811Z_8c454b` of the DAG `promotion`, configuration
  `{"version": 1, "mode": "manual"}`, 07:58:12 to 08:17:25 (1,152.7 s), state `success`
  (`dag-run.json`; exit code 0 in `manual_approval.exit`). The console of the run script is
  `dag-run-log.txt` (a copy of its `dag-run.log`, which Git ignores): start line 07:58:06, last
  line `exit=0` at 08:17:41.

| Task | Start | Seconds | Result |
|---|---|---|---|
| `resolve_version` | 07:58:12 | 0.61 | `mode: manual`, version 1 |
| `open_pull_request` | 07:58:13 | 12.49 | pull request #61 opened (`promote/model-v1`, base `cb00710`) |
| `wait_merge` | 07:58:27 | 615.07 | manual mode, no check read (`check: null`); merged at 08:08:26 under the repository owner's account (`merged_by`) |
| `wait_rollout` | 08:08:44 | 510.66 | `healthy`; new-pod shares 0.3333 (1 new, 2 old pods), 0.5 and 1.0 at the steps `setWeight` 25, 50 and 100; `rollout_seconds` 526.775 |
| `finalize` | 08:17:17 | 8.15 | `promoted`, version 1, previous champion 9, approver = the merging account; `reference_written: false`, reference MAE 2.668716115371728 (validation month 2023-12); alias `challenger` removed; metrics pushed to the Pushgateway |

- **Before the merge** (`pr-before-merge.json`): pull request #61 `OPEN`, opened by
  `app/gitops-mlops-bot` at 07:58:24, one changed file `deploy/kind/model-api-values.yaml`
  (1 line added, 1 removed), 22 of 22 checks completed with `SUCCESS`, `CI result` at 08:02:47.
- **After the merge** (`pr-after-merge.json`): `MERGED` at 08:08:26, `mergedBy` the repository
  owner's account (`is_bot: false`), merge commit `697e5a9`. The 615.07 s of `wait_merge` include
  a first merge command that was typed malformed and merged nothing (docs/issues/robustness.md).
- **Background load** during the roll-out (`dag-run.json`, `background`): 08:08:46 to 08:17:20 at
  5 requests/s, 2,570 requests sent, 0 failed; the answers name version 9 in 1,817 and version 1
  in 753.
- **Smoke test** (`smoke-after-promotion.json`, 08:18:08 to 08:19:50): 32 of 32 checks with
  version 1 (served version = champion = 1, Rollout `Healthy` with 2 ready replicas).
- A dry run of `scripts/reset_model_version.py --to 1` after the merge reported `unchanged`; its
  output is not kept under `reports/`.

Not shown by the files of these runs: the `DELETE` of a merged App branch, a `publish-pointer`
that opens and merges a pull request (status `merged`), and that `pushadd` keeps the other
metrics of the group on the real Pushgateway.
