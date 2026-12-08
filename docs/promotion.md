# Promotion through Git (M3, decisions D17, D22, D23)

Pipeline pods change the repository only through pull requests of the existing GitHub App:
a promotion sets `model.version` in `deploy/kind/model-api-values.yaml`, a revert sets it back,
and the ingestion step brings new DVC pointer files into `data/raw/`. Argo CD then deploys what
`main` holds. A further command watches the Argo Rollouts `Rollout` of the model API until the
release is healthy or aborted and records the realised canary shares (D5, D6).

State of this page: the code and its offline tests exist. Nothing here has run against the real
GitHub repository or the kind cluster yet (see "Tested offline, still to check for real").

## Files

| File | Purpose |
|---|---|
| `configs/promotion.yaml` | Repository, branches, check name, values key, merge mode, time-outs, Rollout |
| `src/mlops_framework/promotion/github.py` | App authentication (JWT, installation token) and the REST calls |
| `src/mlops_framework/promotion/http.py` | Transport with a timeout per request and bounded retries |
| `src/mlops_framework/promotion/values.py` | Change of one integer in a YAML file, every other byte kept |
| `src/mlops_framework/promotion/service.py` | open, wait-merge, revert, publish-pointer; pull-request texts |
| `src/mlops_framework/promotion/rollout.py` | Watch of the `Rollout` through the Kubernetes API |
| `src/mlops_framework/promotion/cli.py` | `mlops promotion ...` |
| `src/mlops_framework/ingestion/dvc.py` | `track_object_store`: DVC in a temporary workspace without Git |
| `src/mlops_framework/ingestion/cli.py` | `ingest` on an S3 store, `publish-pointer` |
| `tests/promotion/`, `tests/ingestion/test_dvc_object_store.py`, `tests/registry/test_promotion_facts.py` | Offline tests against fake GitHub and Kubernetes APIs |

## Settings

Credentials and addresses come only from the environment:

| Variable | Meaning |
|---|---|
| `MLOPS_GITHUB_APP_CLIENT_ID` | Client ID of the App (JWT issuer) |
| `MLOPS_GITHUB_APP_PRIVATE_KEY_FILE` | Path of the mounted `.pem` key file. The key is read from this file only, when a JWT is signed. It is never logged and never put into an error message, a result document or an MLflow tag. |
| `MLOPS_GITHUB_API_URL` | Default `https://api.github.com` |
| `MLOPS_KUBE_API_URL` | Kubernetes API from outside the cluster, for example `kubectl proxy` at `http://127.0.0.1:8001`. Unset in a pod: the service account is used. |
| `MLOPS_KUBE_TOKEN_FILE`, `MLOPS_KUBE_CA_FILE` | Optional bearer-token file and CA bundle for `MLOPS_KUBE_API_URL` |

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
| `mlops promotion open --version N` | `status: "already_deployed"` (the values file at the head of `main` already holds N); `status: "opened"` with `pr`, `url`, `branch`, `head_sha`, `base_sha`, `version`, `previous_version`, `reused` | version missing in the registry or without `@challenger`; branch `promote/model-vN` exists with other content; API errors |
| `mlops promotion wait-merge --pr K [--mode auto\|manual] [--timeout S]` | `merged: true` with `merge_sha`, `merged_by`; `merged: false` with `reason: "checks_failed"` (auto) or `reason: "closed"` | `reason: "timeout"`; API errors |
| `mlops promotion revert --pr K [--timeout S]` | `status: "reverted"` with `pr` (the revert pull request), `merge_sha`, `version`, `restored_version`, `reverted_pr`; `status: "not_needed"` with `current_version` when the values file no longer holds N | K not merged or without the machine line; check failed, closed, time-out |
| `mlops promotion wait-rollout --version N [--timeout S]` | `result: "healthy"` or `result: "aborted"` (with `message`), each with `steps` and `timeline` | `result`/`reason: "timeout"` (with the timeline so far); Rollout not found; API errors |
| `mlops ingestion publish-pointer --month YYYY-MM [--timeout S]` | `status: "unchanged"`; `status: "merged"` with `change` (`new`/`updated`), `pr`, `merge_sha`, `md5` | no pointer in the raw stage; check failed or pull request closed (`status: "failed"`, `reason`); time-out |

Details:

- `open` reads the version from the registry (`@challenger` required), then the values file at
  the head commit of `main`. It creates `promote/model-v<N>` from that commit, commits the
  changed file with the blob SHA it read, and opens the pull request. Only the value of
  `model.version` changes: the line keeps its indentation, spacing, comment and line ending, and
  the parsed document must equal the original with only that value changed. If the branch
  already holds exactly this file and has an open pull request, that pull request is returned
  (`reused: true`); if it holds this file without an open pull request, a new pull request is
  opened for it. A branch with other content is refused.
- `wait-merge`, auto mode: when the newest check run `CI result` of the head commit has
  completed with `success`, the App merges by squash with the title `<pull-request title> (#K)`
  and the expected head SHA (`sha` in the merge call, so a commit pushed after the check is not
  merged unchecked). A merge answer 405 (not mergeable yet) or 409 (head changed) is logged and
  the wait goes on. Any completed conclusion other than `success` gives `checks_failed`. Manual
  mode never merges and reads no checks. In both modes a pull request that someone else merged
  gives `merged: true` with that login in `merged_by` (the approver for the lineage tag of D23),
  and one closed without merge gives `reason: "closed"`. After a merge the head branch is
  deleted if it is one of the three App prefixes (a branch already gone is ignored).
- `revert` reads `mlops-promotion: {...}` from the body of pull request K and always merges
  automatically (the same check rule).
- `publish-pointer` compares the pointer stored in the raw stage with
  `data/raw/green/<month>/green_tripdata_<month>.parquet.dvc` at the head of `main`, byte for
  byte.
- `wait-rollout` first waits until the Rollout's pod template carries version N (label
  `mlops-framework/model-version`, else env `MODEL_VERSION`) and `status.observedGeneration`
  equals `metadata.generation`. Then `healthy` = phase `Healthy`, `status.stableRS ==
  status.currentPodHash`, no pod in an old ReplicaSet and every new pod ready; `aborted` =
  `status.abort` or a condition with reason `RolloutAborted` or `AnalysisRunFailed`. A
  `Degraded` phase for any other reason is recorded and the wait goes on until the time-out.
  The set weight is derived from the canary steps and `status.currentStepIndex` as the
  controller does it (last `setWeight` at or before the current step; 100 past the last step).
  Pods are counted from the ReplicaSets owned by the Rollout: the one with label
  `rollouts-pod-template-hash == status.currentPodHash` is new, the others are old. A timeline
  entry (UTC time, elapsed seconds, phase, step index, set weight, new and old pods, new and old
  ready pods, ready pods, message) is written whenever one of these values changes. `steps` gives,
  per `setWeight` step, the last reading at that step or a later step before the next
  `setWeight` (so the analysis step at that weight counts): new pods, old pods and
  `share = new / (new + old)`, or `reached: false`.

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
| Read / find a pull request | `GET /repos/{o}/{r}/pulls/{n}`, `GET /repos/{o}/{r}/pulls?state=open&head=<owner>:<branch>&base=main` | Pull requests: read |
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
rotate). The pod template must be in the Rollout (`spec.template`); a Rollout with
`workloadRef` is not read.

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

## Tested offline, still to check for real

Offline (`tests/promotion/`, `tests/ingestion/test_dvc_object_store.py`,
`tests/registry/test_promotion_facts.py`), against a fake GitHub API that keeps branches,
commits, pull requests and check runs, verifies the JWT signature with a key generated at test
time and enforces the merge rules (expected head SHA, green check):

- JWT claims and RS256 signature; token cache, renewal inside the 5-minute margin, renewal
  after a 401; missing or unusable key file (the error names the file only);
- every command in the states: clean run, branch already exists (reuse, reopen, refuse),
  version already deployed, check pending then success, check failure, pull request closed by a
  person, manual mode merged by a person, time-out, API errors and rate limits with retry,
  merge answers 405 and 409;
- the values-file edit keeps every other byte (real values file, CRLF, comments, nesting);
- the machine-line round trip; revert and `not_needed`;
- `wait-rollout` on recorded status sequences: healthy canary with 1 and 4 replicas (shares
  1+1/1+1 and 1+3/2+2), aborted (flag and `AnalysisRunFailed`), time-out, a Rollout still on
  the old version at the start, a Rollout without optional fields;
- `publish-pointer` unchanged, new, different, failed check, closed, time-out;
- the object-store DVC path with a fake DVC, and the real DVC (no push) on a synthetic file;
- no key line, JWT or installation token in any log line, error text, result document,
  commit message or pull-request text.

Still to check with the real App, repository and cluster:

- that the App's permissions cover all calls above (in particular the merge call, and
  `DELETE` of a branch), and that the `main` ruleset lets the App merge by squash once
  `CI result` is green;
- that a pull request opened with the installation token starts the CI workflow (so that
  `CI result` appears on the head commit);
- the API version header `2026-03-10` against the real API;
- `wait-rollout` against the real Argo Rollouts status of the model-API release (field
  presence, step indices of the chart's steps, label on the pod template) and the RBAC of the
  pipeline pods;
- `dvc push` to SeaweedFS from a pipeline pod, and the full ingestion run with
  `publish-pointer`.
