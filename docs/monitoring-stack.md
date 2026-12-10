# Monitoring stack of the kind cluster — operator notes

Milestone M3 adds monitoring to the kind cluster `mlops` (`docs/cluster.md`): Prometheus,
Alertmanager, Grafana, kube-state-metrics, the Pushgateway, metrics-server and a local mailbox
for alert e-mails (Mailpit). Everything is deployed by Argo CD from Git; nothing is installed by
hand. This file says what runs, where the configuration lives, which alerts exist and how to
check the chain from alert to e-mail.

## What is deployed

| Argo CD Application (`deploy/argocd/apps`) | Chart (pinned) | Values (`deploy/kind`) | Namespace |
|---|---|---|---|
| `metrics-server` | `metrics-server` 3.14.0 (kubernetes-sigs) | `metrics-server-values.yaml` | `kube-system` |
| `kube-prometheus-stack` | `kube-prometheus-stack` 94.4.0 (prometheus-community) | `kube-prometheus-stack-values.yaml` | `monitoring` |
| `pushgateway` | `prometheus-pushgateway` 3.11.2 (prometheus-community) | `pushgateway-values.yaml` | `monitoring` |
| `mailpit` | `deploy/charts/mailpit` (this repository; image `axllent/mailpit:v1.34.1` pinned by digest) | `mailpit-values.yaml` | `monitoring` |
| `monitoring-config` | `monitoring/` (kustomize: alert rules and dashboards) | – | `monitoring` |
| `model-api` | `deploy/charts/model-api` (ServiceMonitor on in the kind values) | `model-api-values.yaml` | `serving` |

The three charts from other Helm repositories are multi-source Applications: the chart comes
from its repository at the exact version, the values file from this repository (`ref: values`,
`$values/deploy/kind/<name>-values.yaml`). Every Application tracks `main` with automated sync,
`prune` and `selfHeal`; `scripts/cluster_bootstrap.py --revision <branch>` changes only the
Application objects in the cluster, never the files. kube-prometheus-stack syncs with
`ServerSideApply=true` (its CRDs are too large for the annotation of a client-side apply).

kube-prometheus-stack is trimmed to what the project uses:

- **On:** Prometheus Operator (admission webhooks and their TLS off, so no Helm hook Jobs run
  under Argo CD), Prometheus (1 replica, scrape and rule interval 30 s, retention 15 days or
  2 GB, 3 Gi PVC, WAL compression), Alertmanager (1 replica), Grafana (1 replica),
  kube-state-metrics, the kubelet and cAdvisor scrape (pod CPU and memory).
- **Off:** node-exporter, the scrapes of etcd, API server, controller manager, scheduler, proxy
  and CoreDNS, every default rule and every default dashboard, the Grafana test pod.
- Prometheus selects ServiceMonitors, PodMonitors, PrometheusRules, Probes and ScrapeConfigs of
  every namespace without a label filter (`*SelectorNilUsesHelmValues: false`).
- Every container has CPU and memory requests and limits (values files; checked by
  `tests/deploy/test_monitoring.py`).

## Access

| | Host | In the cluster | Login |
|---|---|---|---|
| Grafana | http://127.0.0.1:13000 | `kube-prometheus-stack-grafana.monitoring:80` | `GRAFANA_ADMIN_USER` / `GRAFANA_ADMIN_PASSWORD` of `deploy/.env` (Secret `monitoring/grafana-admin`); anonymous access and sign-up off |
| Prometheus | http://127.0.0.1:19090 | `kube-prometheus-stack-prometheus.monitoring:9090` | none |
| Alertmanager | none (API server proxy or `port-forward`) | `kube-prometheus-stack-alertmanager.monitoring:9093` | none |
| Pushgateway | none (API server proxy or `port-forward`) | `pushgateway.monitoring:9091` | none |
| Mailpit | http://127.0.0.1:18025 (web UI and API) | SMTP `mailpit.monitoring:1025`, web `mailpit.monitoring:8025` | none |

```sh
kubectl --context kind-mlops -n monitoring port-forward svc/kube-prometheus-stack-alertmanager 9093
kubectl --context kind-mlops get --raw /api/v1/namespaces/monitoring/services/http:pushgateway:9091/proxy/-/ready
```

## Scrape targets

- `model-api` (namespace `serving`): ServiceMonitor of the model-api chart
  (`serviceMonitor.enabled`, on in `deploy/kind/model-api-values.yaml`), `GET /metrics` every
  15 s, `honorLabels: true` (the API's own label `endpoint`, the route template such as
  `/v1/predict`, wins over the target label of the same name), and the pod labels
  `rollouts-pod-template-hash` and `mlops-framework/model-version` copied onto every series
  (`podTargetLabels`), so a later canary can compare versions.
- `pushgateway`: ServiceMonitor of the Pushgateway chart, `honorLabels: true` (the `job` and
  `instance` of a pushed group are kept).
- The stack itself (Prometheus, Alertmanager, Grafana, operator, kube-state-metrics, kubelet
  with cAdvisor).

## Alert rules (`monitoring/rules`)

| Alert | Expression (short) | For | Severity |
|---|---|---|---|
| `ModelApiDown` | no model API pod that is both scraped (`up == 1`) and ready (kube-state-metrics) | 2m | critical |
| `ModelApiHighErrorRate` | share of 5xx answers on `/v1/predict` over 5 min >= 1 % | – | critical |
| `ModelApiHighLatency` | p95 of `/v1/predict` over 5 min > 100 ms | – | warning |
| `ModelApiModelNotLoaded` | `model_api_model_loaded == 0` | 2m | warning |
| `PredictionLogUploadFailing` | `increase(model_api_prediction_log_upload_failures_total[10m]) > 0` | – | warning |
| `PushgatewayDown` | no Pushgateway target with `up == 1` | 2m | warning |
| `MonitoringTargetDown` | any target with `up == 0` | 5m | warning |
| `ModelInputDriftSignificant` | `max(mlops_drift_significant) == 1`: the last daily drift run reported significant input drift | – | warning |

`ModelInputDriftSignificant` (`monitoring/rules/drift.yaml`, requirement FR13) reads the gauge
that `mlops monitoring drift` pushes as job `mlops_monitoring_drift` (`docs/monitoring.md`,
"Metrics and tracking"); `max()` drops the labels of the Pushgateway group and of the scrape
target. The Pushgateway keeps the last pushed value, so the alert stays until a later daily run
reports no significant drift; without any drift push the series is absent and the rule stays
silent. The rule was added on 9 December 2026, after the M3 closed-loop run, so that run has
no e-mail of this alert.

`PredictionLogUploadFailing` uses the model API's counter
`model_api_prediction_log_upload_failures_total` (failed upload attempts of prediction-log
objects to the object store; `services/model-api/src/model_api/metrics.py`). The alert fires when
the counter rose in the last 10 minutes; while it stays flat or is absent, the expression returns
nothing and the alert stays silent; the promtool test covers these cases.
Every rule has a `summary` and a `description`.

**Tests.** `monitoring/tests/<rules>.test.yaml` are `promtool test rules` files (for each alert
at least one case where it fires and one where it does not). They refer to
`<rules>.rules.yaml`, the `spec` of the PrometheusRule: `tests/deploy/test_monitoring.py::
test_promtool_rules` (integration, needs Docker) writes these files to a temporary folder and
runs `promtool check rules` and `promtool test rules` in the Prometheus image of the chart
(`quay.io/prometheus/prometheus:v3.16.0-distroless`, pinned by digest). The offline tests of the
same file (part of `pytest -q`, no Docker, no cluster) check that every YAML and JSON file
parses, that every rule file is a valid PrometheusRule with severity, summary and description,
that every rule file has a test file covering all its alerts, and that every dashboard has a
title and a unique uid.

## Alert e-mail

Alertmanager has one route: every alert, grouped by `alertname`, goes to the receiver
`operator-email` (group_wait 10 s, group_interval 1 min, repeat_interval 4 h, `send_resolved:
true`), which sends an e-mail through `mailpit.monitoring.svc:1025` without TLS and without
login, from `alertmanager@mlops.local` to `operator@mlops.local`. Mailpit keeps at most 500
messages (oldest deleted first); it runs as user 65534 with a read-only root file system and an
`emptyDir` for `/tmp`, so the mailbox is empty after a pod restart. It is a local sink: nothing
leaves the cluster.

`uv run python scripts/cluster_smoke.py alert-mail` checks the chain (see `docs/cluster.md`,
"Drills").

## Dashboards (`monitoring/dashboards`)

The kustomization turns each JSON file into a ConfigMap with the label `grafana_dashboard: "1"`;
the Grafana sidecar loads them from every namespace. Both use the Prometheus data source with
uid `prometheus`.

- **Model API** (uid `mlops-model-api`): request rate by endpoint and status, 5xx share, latency
  p50/p95/p99, requests in flight, prediction errors by stage, predictions and clipped
  predictions, batch size, served model version, pods with the model loaded, ready pods
  (kube-state-metrics), scraped targets by model version, dropped prediction-log lines.
- **Cluster resources** (uid `mlops-cluster-resources`): working set and CPU of all pods against
  the budget of 12 GiB and 4 cores, per namespace (with the budget lines) and per pod, and the
  limits per namespace (kube-state-metrics).

## Pushgateway

Batch steps (later work packages) push their metrics to `http://pushgateway.monitoring:9091`
(group `job/<name>/instance/<id>`); Prometheus scrapes them with `honorLabels`. A group stays
until it is deleted or the Pushgateway restarts (no persistence). The smoke check pushes and
deletes one test group.

## Measured on 2026-12-08 (rebuild from nothing, shared machine)

Details and raw files: `docs/cluster.md`, "Rebuild with the monitoring stack".

- Seconds from "applied" to "Synced and Healthy": metrics-server 37.43, kube-prometheus-stack
  77.99, pushgateway 22.4, mailpit 6.98, monitoring-config 2.61 (`platform-apps` step 149.22 s).
- Smoke: all 20 checks passed (model API target `up`; Grafana 401 without login; both
  dashboards loaded; Pushgateway metric seen in Prometheus after 14.09 s).
- Alert to e-mail: 10.2 s for the firing e-mail, 60.06 s from resolve to the resolved e-mail
  (`reports/cluster/alert-mail-m3p1a-20261208.json`).
- Idle working set of namespace `monitoring`: 563.8 MiB and 1.88 % of one core in 13 containers
  (Grafana with sidecars 389.7 MiB, Prometheus 81.7 MiB;
  `reports/cluster/footprint-idle-m3p1a-20261208.json`).
