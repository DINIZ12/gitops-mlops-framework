# Issue log — cluster (kind cluster, core manifests, model-api Helm chart, bootstrap)

### Kustomize renamed the Namespace objects to "mlops-core"
- Stage: implementation / deploy.core kustomization
- Detected: `kubectl kustomize deploy/core` with `namespace: mlops-core` and `namespaces.yaml` in the same kustomization failed with `Error: namespace transformation produces ID conflict: [... "previousNames":"mlops-core" ... "previousNames":"serving" ... "name":"mlops-core"}]`.
- Cause: the kustomize namespace transformer also sets `metadata.name` of `Namespace` objects to the target namespace, so all four namespaces became `mlops-core`.
- Resolution: `deploy/core/kustomization.yaml` now lists `namespaces.yaml` and the sub-directory `deploy/core/mlops-core/`, and only the sub-directory's kustomization has `namespace: mlops-core`.
- Verification: `kubectl kustomize deploy/core` lists the namespaces `argocd`, `mlops-core`, `monitoring`, `serving` and every other object in `mlops-core`; `tests/deploy/test_manifests.py::test_namespaces_and_pod_security_labels` and `::test_core_objects_live_in_mlops_core` pass.

### kubectl 1.34 is three minor versions behind the kind node (Kubernetes 1.37)
- Stage: implementation / tooling
- Detected: `kubectl --context kind-mlops version` printed `Warning: version difference between client (1.34) and server (1.37) exceeds the supported minor version skew of +/-1`.
- Cause: the node image pinned by kind v0.33.0 is `kindest/node:v1.37.0`; the kubectl on PATH is v1.34.1.
- Resolution: none. I did not install another kubectl on the shared machine. Every command the scripts use (apply/apply -k, rollout status, wait, get -o json, label/run --dry-run=server, delete) worked; the warning is recorded here and in docs/cluster.md.
- Verification: the bootstrap runs below finished with `ok=True` using kubectl v1.34.1.

### `kind load docker-image` gave the image no digest reference inside the node
- Stage: implementation / bootstrap image loading
- Detected: after `kind load docker-image mlops-model-api:kind-fcd185c`, `docker exec mlops-control-plane crictl images --digests` showed `DIGEST <none>` for the model API image, while `ctr -n k8s.io images ls` showed its index digest `sha256:814481ee...` (equal to the Docker image id). A pod spec `mlops-model-api@sha256:814481ee...` would therefore not be found locally and kubelet would try to pull it from Docker Hub.
- Cause: kind imports the `docker save` archive under the tag only; the CRI lists repo digests only for image names of the form `repo@sha256:...`.
- Resolution: after loading, the bootstrap runs `ctr -n k8s.io images tag docker.io/library/mlops-model-api:<tag> docker.io/library/mlops-model-api@<digest>` in the node container and deploys the chart with `image.digest` (option `--no-digest` falls back to the tag).
- Verification: `crictl images --digests` then showed the digest; the smoke test reports the pod image `mlops-model-api@sha256:814481ee...` and `imageID docker.io/library/mlops-model-api@sha256:814481ee...`, pod ready (`reports/cluster/smoke-*.json`).

### Loading the two images into the node took 3.5 minutes
- Stage: implementation / bootstrap image loading
- Detected: `kind load docker-image mlops-mlflow:kind-fcd185c mlops-model-api:kind-fcd185c --name mlops` took `real 3m28.215s` (images 1.34 GB and 1.05 GB in Docker, 297 MiB and 233 MiB compressed in containerd).
- Cause: kind exports each image with `docker save` and imports the tar into the node's containerd; on Docker Desktop this goes through the WSL2 VM and was slow while other jobs ran. Not further confirmed.
- Resolution: the `load` step compares the Docker image id with the digest of the same tag in the node (`ctr images ls`) and skips images that are already there, so a re-run does not load again.
- Verification: the re-run against the existing cluster logged `load: ok in 0.83 s` with both images under `already_on_node` (`reports/cluster/bootstrap-20261112T175049Z.json`).

### MLflow waited with a doubling back-off because PostgreSQL's DNS name did not exist yet
- Stage: implementation / deploy.core mlflow
- Detected: on the first `kubectl apply -k`, `kubectl logs deploy/mlflow` showed `could not translate host name "postgres" to address: Temporary failure in name resolution` followed by `Operation will be retried in 12.7 seconds`, `25.5 seconds`, `51.1 seconds`; MLflow became ready 164 s after the apply (core step `164.42 s`).
- Cause: `postgres` is the headless Service of the StatefulSet. A headless Service publishes DNS records only for ready pods, so the name does not resolve until PostgreSQL is ready; MLflow's SQLAlchemy retry doubles its wait each time.
- Resolution: MLflow got an init container `wait-for-postgres` (same image, a small Python loop that opens a TCP connection to `postgres:5432` every 2 s, at most 10 min), so the server starts only once the database answers.
- Verification: in the from-nothing rebuild `bootstrap-20261112T180543Z.json` the MLflow container log has 0 `name resolution` lines; the init container waited (35 attempts, 18:10:41-18:14:07) and MLflow was ready 8.88 s after PostgreSQL's rollout finished. The long wait in that run is the next issue.

### The kind control plane lost its leader leases (slow etcd in the shared Docker VM)
- Stage: experiment / kind control plane
- Detected: during the first `seed` step (host training, 560 s wall time against 278 s for the reference run), the model API pod stayed `Pending` with no events. `kube-scheduler` was in `CrashLoopBackOff` (6 restarts) and `kube-controller-manager` had 5 restarts; their logs showed `Failed to update lease ... context deadline exceeded` and `Leaderelection lost` at 18:01:08-18:01:14 UTC, and the etcd log had 63 `took too long` lines in its last 200.
- Cause: slow etcd requests in the shared Docker Desktop VM. It also happened without training: in the next from-nothing rebuild (default kind settings) `scripts/cluster_smoke.py control-plane` counted 991 etcd `took too long` warnings in 18 min (median 1.55 s, p95 7.8 s, max 19.58 s) and 3 controller-manager and 4 scheduler restarts (`reports/cluster/control-plane-default-kind.json`). The controller manager was down from 18:12:53 to about 18:14, so the endpoints of the ready PostgreSQL pod (ready 18:12:37) were published only at 18:14:07, which is when MLflow's init container got through. Whether the disk syncs or CPU starvation dominate is not confirmed.
- Resolution: `deploy/kind/cluster.yaml` patches the kubeadm configuration: etcd runs with `unsafe-no-fsync=true` (acceptable for this throw-away cluster, rebuilt by the bootstrap; documented in the file and in docs/cluster.md) and the scheduler and controller manager use `leader-elect-lease-duration=60s` / `leader-elect-renew-deadline=40s` instead of 15 s / 10 s.
- Verification: rebuild from nothing with the patch (`reports/cluster/bootstrap-20261112T182535Z.json`, including the 9-minute host training): `control-plane` after 925 s -> 39 slow requests (median 1.72 s, max 10.34 s) and no restarts in kube-system (`reports/cluster/control-plane-after-rebuild.json`); the core step took 142.14 s instead of 272.48 s.

### Every image build got a new id, so a re-run loaded both images again
- Stage: implementation / bootstrap images
- Detected: two consecutive re-runs on the live cluster built `mlops-mlflow:kind-fcd185c` with ids `sha256:36d65aad...` and then `sha256:cf92826c...` although nothing changed and the build was a cache hit (2.5-3.5 s); `load` therefore took 134.74 s and 108.13 s instead of being skipped, and each re-run rolled the API to a new digest (Helm revisions 2 and 3). The model API image had a second source of change: `BUILD_DATE` was the wall clock.
- Cause: BuildKit attaches a provenance attestation with build timestamps by default; with Docker's containerd image store the image id is the digest of the index that contains it, so it changes with every build. Two plain builds with `--provenance=false` gave the same id `sha256:e768bae7...` twice.
- Resolution: the bootstrap builds with `--provenance=false --sbom=false` and passes the commit time (`git log -1 --format=%cI`) as `BUILD_DATE`.
- Verification: after one re-run that loaded the new attestation-free images (124.93 s), the next re-run reported `load: ok in 2.21 s` (both images `already_on_node`), `deploy: ok in 1.7 s` with no rollout, total 42.49 s (`reports/cluster/bootstrap-20261112T185156Z.json`); the Docker image id equals the digest that `ctr images ls` shows in the node (`sha256:1705e1c0...`).

### The smoke test failed right after a rollout because it counted the terminating pod
- Stage: implementation / scripts.cluster_smoke
- Detected: re-run `bootstrap-20261112T184520Z.json` ended `ok=False`: `api_pods False AssertionError: not every model API pod is ready`, although `helm upgrade --wait` had finished and the new pod was ready.
- Cause: my check listed all pods with the selector; the old pod was still in its 5 s preStop sleep / graceful shutdown (it has a `deletionTimestamp`) and is not ready by design.
- Resolution: `api_pods()` leaves out pods with a `deletionTimestamp` unless asked to include them.
- Verification: the next two re-runs (each with a rollout to a new digest, then a no-op) -> `smoke: ok` (`bootstrap-20261112T184859Z.json`, `bootstrap-20261112T185156Z.json`).

### Helm templates are not plain YAML, which the repository's check-yaml hook would reject
- Stage: implementation / repository hooks
- Detected: `yaml.safe_load_all` over `deploy/**/*.yaml` failed for `deploy/charts/model-api/templates/deployment.yaml` and `service.yaml` with `ParserError while parsing a flow node`. `.pre-commit-config.yaml` runs `check-yaml` on all YAML files (the hook is not installed in this checkout, so nothing failed yet).
- Cause: Go-template expressions (`{{ ... }}`) are not valid YAML before rendering.
- Resolution: none in my files; `.pre-commit-config.yaml` is not mine. Requested from the orchestrator: add `exclude: ^deploy/charts/[^/]+/templates/` to the `check-yaml` hook. The rendered output is checked instead (`helm lint`, `helm template | kubectl apply --dry-run=server`, tests/deploy).
- Verification: `helm lint deploy/charts/model-api --set model.version=1` -> `1 chart(s) linted, 0 chart(s) failed`.

### The self-heal drill with 1 replica waited for a sync that Argo CD never started
- Stage: implementation / scripts.cluster_smoke (Argo CD drills)
- Detected: the first `cluster_smoke.py self-heal --replicas 1` on the Argo CD cluster (2026-12-07) did not get past setting its override: after more than 5 min the Application showed `Synced Healthy` with the parameters `model.version=1, replicaCount=1`, and its last operation was still the initial sync of 11:37:44 UTC. I stopped the drill and set the parameters back by hand (`kubectl patch`, to the test-only `model.version=1`).
- Cause: my wait required a NEW sync operation after the patch. `replicaCount=1` renders the same manifests as Git (the chart default is 1), so the Application stays `Synced` and Argo CD starts no operation.
- Resolution: the wait now requires that the sync status was computed for the new parameters (`status.sync.comparedTo.source.helm.parameters` equals the patched list), then `Synced`, `Healthy`, the Deployment rolled out and the drill's own check (replicas, `LOG_LEVEL`).
- Verification: the re-run of all drills passed: `self-heal --replicas 1` applied the no-op override in 1.96 s and removed it in 1.98 s, `--replicas 2` in 8.19 s / 3.18 s, `rollout` and three `gitops-drift` runs all finished with the override removed (`reports/cluster/self-heal-r1-argocd-20261207.json`, `self-heal-r2-argocd-20261207.json`, `rollout-argocd-20261207.json`, `gitops-drift-argocd-20261207*.json`).

### The alert-mail drill could not post its alert through the API server proxy
- Stage: implementation / scripts.cluster_smoke (M3 monitoring stack)
- Detected: the first `cluster_smoke.py alert-mail` on the rebuilt cluster (2026-12-08, 12:15 UTC) failed before any e-mail was sent: `kubectl create --raw .../services/http:kube-prometheus-stack-alertmanager:9093/proxy/api/v2/alerts -f <file>` exited 1 with `Error from server (UnsupportedMediaType)`. With `-v=9` the response body was `{"code":415,"message":"unsupported media type \"application/octet-stream\", only [application/json] are allowed"}`; the request carried no `Content-Type` header.
- Cause: `kubectl create --raw` sends the file without a Content-Type, so the request arrives as `application/octet-stream`; Alertmanager's v2 API accepts only `application/json`. (The Pushgateway accepts the same kind of request, which is why the smoke check `pushgateway` passed.)
- Resolution: the drill opens a `kubectl port-forward` to the Alertmanager Service on a free local port for its duration and posts with `requests` (JSON body, `Content-Type: application/json`); reads through the API server proxy are unchanged.
- Verification: the re-run passed: firing e-mail 10.2 s after the POST, resolved e-mail 60.06 s after the resolve, subject, sender and recipient as configured, both test messages deleted (`reports/cluster/alert-mail-m3p1a-20261208.json`).

### Switching the model API from a Deployment to a Rollout could leave no pod serving
- Stage: implementation / deploy (M3 canary releases)
- Detected: the first render of the chart with the Rollout in place of the Deployment (2026-12-08) meant that Argo CD would delete the live Deployment (prune) in the same sync that creates the Rollout. With automated prune, the old pod can go before the Rollout's first pod is ready.
- Cause: by default Argo CD prunes in the same sync as it creates; a new model API pod passes readiness only after it has loaded the model (in the migration record the first Rollout pod was seen not ready at 9.83 s and ready at 15.23 s after the patch).
- Resolution: before the Application was moved to the new chart, the live Deployment was annotated by hand with `argocd.argoproj.io/sync-options=PruneLast=true`, so Argo CD pruned it only after every other resource was applied and healthy. This is a one-off step for an existing cluster; a cluster built from nothing has no Deployment. Whether `PruneLast=true` should be a permanent sync option of the Application `model-api` is left to the orchestrator (the file is outside this work package).
- Verification: `reports/cluster/migration-rollout-m3p1b-20261208.json`: the Rollout pod was ready at 15.23 s, the Deployment pod started terminating at 45.14 s and the Application was `Synced Healthy` 47.12 s after the patch; at every sample at least one ready pod existed. The request client of that record did not run (`sent: 0`, the venv was not yet synced), so the record proves the pod order, not the absence of failed requests.

### A float limit set with `helm --set` failed the values schema
- Stage: implementation / tests.deploy.test_chart
- Detected: `helm template ... --set canary.analysis.readings.maxErrorRate=0.05` failed with `at '/canary/analysis/readings/maxErrorRate': got string, want number`.
- Cause: `helm --set` converts only integers and booleans; `0.05` stays a string, and the schema requires a number.
- Resolution: the test writes the changed limits into a small values file and renders with `-f`.
- Verification: `uv run pytest -q tests/deploy/test_chart.py` -> `27 passed`.

### The smoke check of the platform Applications fails while only some of them track the work branch
- Stage: experiment / scripts.cluster_smoke (M3 canary releases)
- Detected: `smoke-m3p1b-20261208.json`: `platform_applications False AssertionError: not Synced/Healthy at 9a4b055`, although every Application was `Synced Healthy` (`kubectl get applications`).
- Cause: the check requires every platform Application at the head commit that the Application `model-api` tracks. During this work package only `model-api`, `argo-rollouts` and `monitoring-config` track the branch `m3-canary-rollouts`; the other platform Applications track `main` (another worker uses the same cluster).
- Resolution: none in the script; the check is correct once every Application tracks the same revision (after the merge, or after a bootstrap with `--revision`). The result is reported as a known failure of the shared state.
- Verification: all other 24 checks of that run passed, among them `rollout`, `autoscaler`, `prediction_log`, `argo_rollouts_controller` and `pod_security_argo_rollouts`.

### A healthy release was aborted because two warm-up requests found no listening pod
- Stage: experiment / deploy.charts.model-api (canary analysis)
- Detected: 2026-12-08, 16:24 UTC, after a diagnosis release of a faulty version was reverted: the release of the healthy pod template `5c44b85444` (model version 1) was aborted at step 0 with `Metric "warmup" assessed Failed`. The warm-up Job's summary: `"answered": 198, "unanswered": 2`, `"last_error": "URLError: <urlopen error [Errno 111] Connection refused>"`; the canary pod `model-api-5c44b85444-krdr5` had been created seconds before, while the previous canary pods were being stopped.
- Cause: the warm-up started as soon as the step began and sent requests to the canary Service while its endpoints were changing (a pod stopping, a new one starting). Its retries per request (3 attempts, 0.5 s and 1 s apart) did not cover that gap, so two requests counted as unanswered and the Job failed.
- Resolution: `files/warmup.py` first polls `/ready` of the canary Service once a second until it answers 200 (at most `canary.analysis.warmup.readyTimeoutSeconds`, default 120 s) and only then sends its requests; the wait is reported (`ready_wait_seconds`, `ready_polls`). The limits of the analysis are unchanged. The aborted release was retried with `kubectl patch rollout model-api --subresource status -p '{"status":{"abort":false}}'`.
- Verification: the retried release passed every step (warm-ups 200 of 200 answered, readiness wait 0.02-0.1 s), and so did the warm-ups of both repeated abort drills (`ready_wait_seconds` 0.2 and 0.19).

### Faulty model versions registered from Windows cannot be loaded by the model API pod
- Stage: experiment / harness.faults (canary abort drills)
- Detected: `canary-abort --kind slow` (2026-12-08, 16:58 UTC, `reports/cluster/canary-abort-slow-m3p1b-20261208.json`): the canary pod of version 4 never became ready; its log: `model load attempt failed ... MlflowException: Failed to run user code from /tmp/tmpztup5tzo/C:\Users\MSI\Desktop\Special Topics 1\mlops-framework\.claude\worktrees\m3-canary-rollouts\harness\model_code\faulty_duration_model.py. Error: [Errno 2] No such file or directory`. The release was aborted by the progress deadline (`ReplicaSet "model-api-68b9bc5456" has timed out progressing`), not by an analysis reading. The earlier run with `--kind failing` (`canary-abort-failing-m3p1b-20261208.json`, version 2) ended the same way (new pod never ready, abort by the progress deadline after 302.92 s); its pod log was not recorded, so the same cause is likely but not confirmed for that run.
- Cause: `harness/faults.py` logs the model with `python_model=str(MODEL_CODE)`, an absolute Windows path; MLflow stores that path in the model metadata, and the Linux container looks for the code file under the Windows path inside the downloaded model folder.
- Resolution: (follow-up, area extended to `harness/faults.py`) MLflow 3.18 always resolves the code path to an absolute path, so code-based logging cannot be made portable. The faulty version is now logged like the framework logs `DurationModel`: an instance of `FaultyDurationModel` (`harness/model_code/faulty_duration_model.py`) is passed as `python_model`, and the file's module is registered with `cloudpickle.register_pickle_by_value`, so the class travels inside `python_model.pkl` and the pod needs only `mlops_framework`. The faulty behaviour (`failing`, `slow`) is unchanged.
- Verification: `tests/harness/test_faults.py` (6 passed; new test: the stored `MLmodel` has no `model_code_path` and no host path); container proof `reports/cluster/faulty-version-load-proof-m3p1b-20261208.txt`: in a running model API pod (Linux, `harness` not importable) version 5 (failing) loaded and raised `FaultInjectedError`, version 6 (slow, 300 ms) loaded and answered 17.4825 in 0.409 s against 0.059 s for version 1. Both abort drills were then repeated and aborted on a failed reading (`canary-abort-failing-run2-m3p1b-20261208.json`, `canary-abort-slow-run2-m3p1b-20261208.json`).

### The autoscale drill refused to start because earlier drills had left the autoscaler above its minimum
- Stage: experiment / scripts.cluster_smoke (autoscale drill)
- Detected: 2026-12-08, 17:24 UTC: `cluster_smoke.py autoscale` stopped with `RuntimeError: the autoscaler is not at its minimum before the drill`; the autoscaler ran 3 replicas after the self-heal and manual-change drills.
- Cause: the drills' client and the new pods' model loading raise the CPU reading; the autoscaler then scales down only after its default 5-minute stabilisation window, and the drill checked the minimum once.
- Resolution: the drill now waits (at most 900 s) until the autoscaler's current replicas and the Rollout's ready pods equal the minimum, and records the wait (`waited_for_minimum_s`).
- Verification: the next run waited 167.69 s and then passed (`reports/cluster/autoscale-m3p1b-20261208.json`).

### The bootstrap timed out at `platform-apps` because `main` moved while it waited
- Stage: integration / scripts/cluster_bootstrap.py (rebuild before the M3 loop run, 8 December 2026)
- Detected: `reports/cluster/bootstrap-20261208T180024Z.json` has `ok: false`; the step `platform-apps` failed after 941.73 s with "timed out after 900 s waiting for Application kube-prometheus-stack to be Synced and Healthy", although the last state it printed was `Synced`, `Healthy`, operation `Succeeded`, synced revision `02a4374`.
- Cause: the step resolves the head commit of the revision once, when it starts (18:11:25 UTC: `1ed1c7a`), and waits until each Application is synced at exactly that commit. Pull request #34 was merged at 18:13 UTC during the wait, so the Application synced at the new head `02a4374` and the condition could never hold. The cluster itself was healthy.
- Resolution: no merge to `main` while the bootstrap runs (rule added to the runbook). The script was run again on the existing cluster (re-runnable by design; the seed found `@champion` and did not train again).
- Verification: second run `reports/cluster/bootstrap-20261208T182805Z.json`: `ok: true`, 700.33 s, step `smoke` ok.

### Name resolution for GitHub timed out inside the cluster for about two minutes
- Stage: manual-approval test after the closed-loop run of M3, promotion DAG, task `open_pull_request` (9 December 2026, run `replay__promotion__20261208T221837Z...`).
- Detected: try 1 of the task ended with exit code 1: after "Connection aborted" (22:19:36Z) the three HTTP retries of `mlops promotion open` failed with `NameResolutionError` for `api.github.com` (until 22:19:54Z). CoreDNS logged 16 `i/o timeout` errors for `github.com` and `api.github.com` towards the resolver of Docker Desktop (`192.168.65.254:53`) at 22:19 and 22:20Z. The host reached GitHub at 22:20:50Z.
- Cause: not investigated; the upstream resolver of Docker Desktop did not answer the cluster's DNS for about two minutes.
- Resolution: none needed. The retry of the task by Airflow (try 2, pod started 22:21:13Z) opened pull request #43 at 22:21:23Z.
- Verification: three lookups of `api.github.com` from a pod at 22:21:08Z answered in at most 0.01 s; the run went on to `wait_merge` and ended with success at 22:34:08Z. The run and its task instances are in the collected Airflow data (`reports/replay/m3-loop-20261208/collected-20261209T063658Z/airflow/`).

### The workstation restarted in the night; the evidence was collected eight hours late
- Stage: evidence collection after the closed-loop run of M3 (9 December 2026).
- Detected: the collection planned for about 22:35Z on 8 December did not run: the operator's session had stopped after the memory shortage (see `docs/issues/robustness.md`), and Windows restarted the workstation at 02:35Z (05:35 local time). Docker Desktop was not running after the restart.
- Cause: not investigated; a Windows servicing process (`TiWorker`) was running before the restart.
- Resolution: Docker Desktop was started by hand at 06:30Z. The node container of the kind cluster started with it; all pods were running again after about three minutes without any other action, and the data of PostgreSQL, the object store, MLflow and Prometheus were still there. The collection ran at 06:36Z. Kubernetes keeps events for about one hour, so the events of the rollback test (22:06Z to 22:16Z) and of the manual-approval roll-out are not in the collected data; the AnalysisRun objects, the Airflow records and the Prometheus series are. Mailpit keeps its messages in a SQLite file in the pod's `/tmp`, an `emptyDir` volume (`deploy/charts/mailpit/values.yaml`, `templates/deployment.yaml`); the collected mail holds one message, `[FIRING:1] ModelApiHighLatency`, sent at 06:37:07Z after the restart (`collected-20261209T063658Z/mail/messages.json`). That the alerts `ModelReleaseAborted`, `AirflowDagRunFailed`, `ModelApiHighErrorRate` and `ModelApiHighLatency` fired is shown by the collected alert series (`collected-20261209T063658Z/alerts/`); that their e-mails arrived is not shown for this run.
- Verification: `scripts/cluster_smoke.py smoke --expect-version 1` passed (32 checks) at 06:34Z; all eleven parts of `replay collect` ended with the state `ok` (`reports/replay/m3-loop-20261208/collected-20261209T063658Z/manifest.json`).

### The console log of the load test was not committed: Git ignores `*.log`
- Stage: experiment E9 / scripts/load_test.py (trial of the tool path, 9 December 2026)
- Detected: after the first trial (`reports/load-test-trial-20261209T074436Z/`), `git status` did not list `console.log`, although `result.json` lists it among the files the run wrote.
- Cause: `.gitignore` ignores `*.log` in the whole repository; the script named its console file `console.log`.
- Resolution: the file is now `console.txt`, as in the other report folders; a test checks that Git ignores only `raw/` of a result folder. The first trial's `console.log` was added with `git add -f`, so its folder is complete as written. The trial was run a second time with the fix.
- Verification: `tests/deploy/test_load_test.py::test_git_ignores_only_the_raw_folder_of_a_result` passes; the second trial `reports/load-test-trial-20261209T075103Z/` wrote `console.txt`, which `git status` lists.

### The model API failed from 100 requests per second in the load test of record
- Stage: experiment E9 / `scripts/load_test.py`, run of record (10 December 2026, 03:44:04Z to 04:10:20Z, commit `ee59c3e`, model version 9)
- Detected: `reports/load-test-20261210T034404Z/result.json`: up to 50 requests/s every request was answered (p95 0.03463813 s at 50/s, `pr1_met: true`). From 100 requests/s most requests ended with the client time-out of 10 s (status 0): error share 0.991 at 100/s (162 answers with status 200 of 18,000), 0.999916667 at 200/s (3 of 36,000), 0.997944444 at 300/s (111 of 54,000; 11,282 answers with status 503). `pr2_met: false`. Pod restarts (sum over the API pods): 0 up to the start of the 200/s level, 8 at its end, 18 at the end of the 300/s level; ready replicas 4 at the start of the 200/s level, 3 at its end, 0 at the end of the 300/s level.
- Cause: as far as the files show it. The events of namespace `serving` saved after the run (`reports/cluster/load-test-events-20261210T041056Z.json`) show, from 03:56:35Z in the 200/s level, liveness and readiness probes of the four model-API pods that timed out ("context deadline exceeded"), later also "connection refused", and 22 events "Container model-api failed liveness probe, will be restarted" between 03:56:55Z and 04:02:46Z. The saved events hold no probe failure during the 100/s level. Why the API stopped answering from 100 requests/s (in the API process, the node or the client on the same workstation) was not examined.
- Resolution: none. Recorded as a limit: PR2 is not met; the service carried 50 requests/s without an error and failed at 100 requests/s, and no rate between them was measured in this run (the supplementary run of the same day, block "The model API did not recover by itself after the supplementary load test", started at 60 requests/s from one pod and does not close that gap).
- Verification: the numbers above are those of `result.json` (`levels[].whole_level`, `levels[].replicas`, `pr2_basis`) and of the saved events; after the run the autoscaler was back at one replica 462.366 s after the last level (`return_to_minimum`), and the latency check that followed found the Rollout `Healthy` with one ready replica (`reports/cluster/latency-check-20261210T041057Z.json`, `preconditions`).

### The autoscaler added replicas during the latency check
- Stage: latency check of the alert `ModelApiHighLatency` (10 December 2026, 04:10:57Z to 04:12:45Z, model version 9)
- Detected: `reports/cluster/latency-check-20261210T041057Z.json`: the check started with one ready replica (`preconditions`) and ended with `ready_replicas_at_end` 4; the server-side values are available only for the first two of the eight blocks (`up-1`, `up-10`), the six others have `server_side.available: false` with "not exactly one ready pod before and after the block".
- Cause: the events of namespace `serving` in `reports/replay/final-20261209/collected-20261210T042205Z/cluster/events-serving.json` show the autoscaler's rescales to 3 replicas (first at 04:11:28Z) and to 4 (last at 04:11:43Z), with the reason "cpu resource utilization (percentage of request) above target", during the blocks of 50 and 100 trips per request. The check sends its requests one after the other, and the autoscaler is active (1 to 4 replicas, target 70 %).
- Resolution: reported as it is. The outcome of the stored rule (`size_explains_alert`) uses only the client latency, which exists for all eight blocks without an error; the server-side values are reported for the two blocks that had one pod.
- Verification: `blocks[].server_side.available` is `true` for `up-1` and `up-10` and `false` for the other six; the outcome and the pooled client p95 by size are in the same file (docs/final-replay.md, section 8).

### The model API did not recover by itself after the supplementary load test
- Stage: experiment E9 / `scripts/load_test.py`, supplementary run (10 December 2026, 07:19:52Z to 07:47:40Z, commit `cb00710`, model version 9, levels 60, 70, 80 and 90 requests/s from one ready pod; docs/load-test.md, "Supplementary run of 2026-12-10")
- Detected: `reports/load-test-20261210T071952Z/result.json`: 26 of 10,800 requests answered at 60/s (none in the last 60 s), 0 of 12,600, 14,400 and 16,200 at 70, 80 and 90/s; every other request ended with the client time-out of 10 s (status 0). In all samples of the return phase the CPU reading of the autoscaler was 399 or 400 % with 4 ready replicas, and the minimum was not reached within 900 s (`return_to_minimum.limit_reached: true`). `reports/cluster/overload-state-20261210T075522Z.json`, 22 min 43 s after the last level: two pods (`model-api-6c8b5756d6-6vjnd`, `model-api-6c8b5756d6-pdm2g`) at their CPU limit (1000m, 1001m) with 9,810 and 9,670 requests in flight, still answering requests of the 70/s level with access-log durations of 1,859.2 to 1,872.7 s, while all four pods were ready and the Rollout `Healthy`. A smoke check at about 07:51Z failed in `api_predict` and `prediction_log` with a read time-out of 10 s; its output was not kept as a result file.
- Cause: as far as the files show it: the service accepts every request and works through its queue after the clients have given up; no request was refused (no status 503) and nothing shed load. For the failures during the levels themselves see the block of the run of record ("The model API failed from 100 requests per second in the load test of record"); in this run no pod restarted. The cause was not examined further.
- Resolution: at 07:55:34Z the two busy pods were deleted by hand (`kubectl -n serving delete pod model-api-6c8b5756d6-6vjnd model-api-6c8b5756d6-pdm2g`; the operator's record, not a result file), and the Rollout created two new pods. No change to the code or the chart. Recorded as a limit: after an overload the service needed this hand action. A lasting correction (a bounded queue or load shedding, a time-out on the server side) is not built.
- Verification: `reports/cluster/smoke-after-overload-recovery-20261210T075626Z.json` (07:56:26Z to 07:57:50Z): `ok: true`, 32 of 32 checks; `api_pods` lists the new pods `model-api-6c8b5756d6-pcxtm` and `model-api-6c8b5756d6-tbrv9` (created 07:55:35Z, ready 5 s later, 0 restarts) next to the two pods added in the run; `api_predict` answered in 150.09 ms; `prediction_log` found the records of both new pods in the bucket; Rollout `Healthy` with 4 ready replicas; autoscaler reading 0 % (2m).
