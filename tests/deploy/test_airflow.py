"""Airflow on the kind cluster (work package P2a): values file, Application, database job,
Secrets of the bootstrap and the RBAC of the pipeline pods (offline)."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
import urllib.parse
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
DEPLOY = REPO / "deploy"
VALUES = DEPLOY / "kind" / "airflow-values.yaml"
APP = DEPLOY / "argocd" / "apps" / "airflow.yaml"
CORE = DEPLOY / "core"
DIGEST_TAG = re.compile(r"^[^@\s]+@sha256:[0-9a-f]{64}$")


def _load(name: str) -> ModuleType:
    path = REPO / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_airflow_{name}", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def boot() -> ModuleType:
    return _load("cluster_bootstrap")


@pytest.fixture(scope="module")
def values() -> dict[str, Any]:
    return yaml.safe_load(VALUES.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def app() -> dict[str, Any]:
    return yaml.safe_load(APP.read_text(encoding="utf-8"))


def _env() -> dict[str, str]:
    return _load("cluster_bootstrap").read_env_file(DEPLOY / ".env.example")


# --------------------------------------------------------------------------- values file
def test_images_are_pinned_by_tag_and_digest(values: dict[str, Any]) -> None:
    assert values["airflowVersion"] == "3.3.2"
    assert values["defaultAirflowRepository"] == "apache/airflow"
    assert re.fullmatch(r"3\.3\.2-python3\.13@sha256:[0-9a-f]{64}", values["defaultAirflowTag"])
    for name in ("statsd", "gitSync"):
        image = values["images"][name]
        assert DIGEST_TAG.fullmatch(f"{image['repository']}:{image['tag']}"), name


def test_executor_and_switched_off_parts(values: dict[str, Any]) -> None:
    assert values["executor"] == "LocalExecutor"
    for part in ("postgresql", "redis", "pgbouncer", "triggerer", "flower", "cleanup"):
        assert values[part]["enabled"] is False, part
    assert values["logs"]["persistence"]["enabled"] is False
    assert values["workers"]["persistence"]["enabled"] is False


def test_secrets_are_named_not_generated(values: dict[str, Any], boot: ModuleType) -> None:
    assert values["data"]["metadataSecretName"] == boot.AIRFLOW_METADATA_SECRET
    assert values["data"]["brokerUrlSecretName"] == boot.AIRFLOW_METADATA_SECRET
    names = {name for _, name in boot.MAPPED_SECRETS}
    for key in ("fernetKeySecretName", "apiSecretKeySecretName", "jwtSecretName"):
        assert values[key] in names, key


def test_jobs_run_without_helm_hooks_as_argo_hooks(values: dict[str, Any]) -> None:
    for job, hook in (("migrateDatabaseJob", "Sync"), ("createUserJob", "PostSync")):
        cfg = values[job]
        assert cfg["useHelmHooks"] is False
        assert cfg["jobAnnotations"]["argocd.argoproj.io/hook"] == hook
        assert cfg["ttlSecondsAfterFinished"] is None  # Argo CD deletes them, not the TTL


def test_admin_password_never_appears_in_a_manifest(values: dict[str, Any]) -> None:
    job = values["createUserJob"]
    text = json.dumps(job)
    assert "$AIRFLOW_ADMIN_PASSWORD" in text  # read from the environment at run time
    refs = {e["name"]: e["valueFrom"]["secretKeyRef"] for e in job["env"]}
    assert refs["AIRFLOW_ADMIN_PASSWORD"] == {"name": "airflow-admin", "key": "password"}


def test_api_server_node_port_and_login(values: dict[str, Any]) -> None:
    svc = values["apiServer"]["service"]
    assert svc["type"] == "NodePort"
    assert svc["ports"][0]["nodePort"] == 30881
    kind = yaml.safe_load((DEPLOY / "kind" / "cluster.yaml").read_text(encoding="utf-8"))
    mappings = {
        m["containerPort"]: m["hostPort"]
        for node in kind["nodes"]
        for m in node.get("extraPortMappings", [])
    }
    assert mappings[30881] == 18081
    assert values["apiServer"]["allowPodLogReading"] is False


def test_every_container_has_requests_and_limits(values: dict[str, Any]) -> None:
    sections = [
        values["scheduler"],
        values["scheduler"]["logGroomerSidecar"],
        values["dagProcessor"],
        values["dagProcessor"]["logGroomerSidecar"],
        values["apiServer"],
        values["statsd"],
        values["migrateDatabaseJob"],
        values["createUserJob"],
        values["dags"]["gitSync"],
    ]
    for section in sections:
        res = section["resources"]
        assert set(res["requests"]) == set(res["limits"]) == {"cpu", "memory"}, section


def test_git_sync_reads_dags_every_minute(values: dict[str, Any], app: dict[str, Any]) -> None:
    sync = values["dags"]["gitSync"]
    assert sync["enabled"] is True
    assert sync["subPath"] == "dags"
    assert sync["period"] == "60s"
    (repo_source,) = [s for s in app["spec"]["sources"] if s.get("ref") == "values"]
    assert sync["repo"] == repo_source["repoURL"]


def test_statsd_mapping_has_run_states_and_task_failures(values: dict[str, Any]) -> None:
    names = {m["name"] for m in values["statsd"]["extraMappings"]}
    assert names == {"airflow_ti_finish"}
    assert values["config"]["metrics"]["statsd_on"] == "True"


# --------------------------------------------------------------------------- Application
def test_git_sync_follows_the_application_revision(app: dict[str, Any], boot: ModuleType) -> None:
    (chart,) = [s for s in app["spec"]["sources"] if s.get("chart") == "airflow"]
    assert chart["targetRevision"] == "1.22.0"
    params = {p["name"]: p["value"] for p in chart["helm"]["parameters"]}
    assert set(params) == set(boot.REVISION_PARAMETERS)
    assert set(params.values()) == {"main"}
    out = boot.platform_application_manifest(app, "m3-airflow-platform")
    assert boot.revision_parameters(out) == dict.fromkeys(
        boot.REVISION_PARAMETERS, "m3-airflow-platform"
    )
    own = [s for s in out["spec"]["sources"] if s["repoURL"] == boot.REPO_URL]
    assert {s["targetRevision"] for s in own} == {"m3-airflow-platform"}
    assert boot.application_versions(out)["revision_parameters"] == boot.revision_parameters(out)
    assert boot.revision_parameters(app) == dict.fromkeys(boot.REVISION_PARAMETERS, "main")


def test_airflow_comes_after_pushgateway_and_before_mailpit(boot: ModuleType) -> None:
    order = list(boot.PLATFORM_APPS)
    assert order.index("pushgateway") < order.index("airflow") < order.index("mailpit")


# --------------------------------------------------------------------------- Secrets
HOSTILE = "p@ss:w/rd%41#x'y\"z?&=$HOME ü"


def test_metadata_uri_escapes_every_special_character(boot: ModuleType) -> None:
    env = _env()
    env["AIRFLOW_DB_PASSWORD"] = HOSTILE
    uri = boot.airflow_metadata_uri(env)
    parsed = urllib.parse.urlsplit(uri)
    assert parsed.scheme == "postgresql"
    assert parsed.hostname == "postgres.mlops-core.svc.cluster.local"
    assert parsed.port == 5432
    assert parsed.path == "/airflow"
    assert urllib.parse.unquote(parsed.username or "") == "airflow"
    assert urllib.parse.unquote(parsed.password or "") == HOSTILE
    userinfo = uri.split("://", 1)[1].rsplit("@", 1)[0]
    assert not set(userinfo.split(":", 1)[1]) & set("@:/#'\"?&=$ ")


def test_metadata_uri_round_trips_through_sqlalchemy(boot: ModuleType) -> None:
    sqlalchemy = pytest.importorskip("sqlalchemy")
    env = _env()
    env["AIRFLOW_DB_PASSWORD"] = HOSTILE
    url = sqlalchemy.engine.make_url(boot.airflow_metadata_uri(env))
    assert url.password == HOSTILE
    assert (url.username, url.host, url.port, url.database) == (
        "airflow",
        "postgres.mlops-core.svc.cluster.local",
        5432,
        "airflow",
    )


def test_metadata_secret_holds_only_the_uri(boot: ModuleType) -> None:
    env = _env()
    env["AIRFLOW_DB_PASSWORD"] = HOSTILE
    (secret,) = [s for s in boot.build_secrets(env) if s["metadata"]["name"] == "airflow-metadata"]
    assert secret["metadata"]["namespace"] == "mlops-core"
    assert set(secret["stringData"]) == {"connection"}
    assert HOSTILE not in json.dumps(secret)  # stored escaped


def test_db_password_reaches_the_init_job_through_a_secret(boot: ModuleType) -> None:
    assert "AIRFLOW_DB_PASSWORD" in boot.SECRET_KEYS["postgres-credentials"]
    job = yaml.safe_load((CORE / "mlops-core" / "airflow-db-init.yaml").read_text("utf-8"))
    (container,) = job["spec"]["template"]["spec"]["containers"]
    env = {e["name"]: e for e in container["env"]}
    ref = env["AIRFLOW_DB_PASSWORD"]["valueFrom"]["secretKeyRef"]
    assert ref == {"name": "postgres-credentials", "key": "AIRFLOW_DB_PASSWORD"}
    assert container["command"][0] == "psql"  # no shell: the password is never in shell text
    sql = (CORE / "mlops-core" / "airflow-db.sql").read_text(encoding="utf-8")
    assert "\\getenv db_password AIRFLOW_DB_PASSWORD" in sql
    assert "PASSWORD %L" in sql  # quoted by format(), not pasted


@pytest.mark.parametrize(
    "key",
    [
        "AIRFLOW_DB_PASSWORD",
        "AIRFLOW_ADMIN_USER",
        "AIRFLOW_ADMIN_PASSWORD",
        "AIRFLOW_FERNET_KEY",
        "AIRFLOW_API_SECRET_KEY",
        "AIRFLOW_JWT_SECRET",
    ],
)
def test_missing_airflow_key_stops_with_its_name(boot: ModuleType, key: str) -> None:
    env = _env()
    del env[key]
    with pytest.raises(boot.StepError, match=key):
        boot.build_secrets(env)


def test_bad_fernet_key_is_refused_without_showing_it(boot: ModuleType) -> None:
    env = _env()
    env["AIRFLOW_FERNET_KEY"] = "not-a-fernet-key-secret-value"
    with pytest.raises(boot.StepError, match="AIRFLOW_FERNET_KEY") as info:
        boot.build_secrets(env)
    assert "not-a-fernet-key-secret-value" not in str(info.value)


# --------------------------------------------------------------------------- GitHub App
def _pem(tmp_path: Path) -> Path:
    """A private key generated for this test only."""
    rsa = pytest.importorskip("cryptography.hazmat.primitives.asymmetric.rsa")
    serialization = pytest.importorskip("cryptography.hazmat.primitives.serialization")
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.TraditionalOpenSSL,
        serialization.NoEncryption(),
    )
    path = tmp_path / "app.pem"
    path.write_bytes(pem)
    return path


def test_github_app_disabled_without_keys(boot: ModuleType) -> None:
    secret, state = boot.github_app_secret(_env())
    assert secret is None
    assert state.startswith("disabled")


def test_github_app_secret_with_a_generated_key(boot: ModuleType, tmp_path: Path) -> None:
    pem = _pem(tmp_path)
    env = {**_env(), "GITHUB_APP_CLIENT_ID": "Iv1.test", "GITHUB_APP_PRIVATE_KEY_FILE": str(pem)}
    secret, state = boot.github_app_secret(env)
    assert state == "enabled"
    assert (secret["metadata"]["name"], secret["metadata"]["namespace"]) == (
        "github-app",
        "mlops-core",
    )
    data = secret["stringData"]
    assert set(data) == set(boot.GITHUB_APP_KEYS)
    assert data["client-id"] == "Iv1.test"
    assert data["private-key-file"] == boot.GITHUB_APP_KEY_PATH
    assert data["private-key.pem"] == pem.read_text(encoding="ascii")


def test_github_app_relative_path_is_from_the_repository(boot: ModuleType, tmp_path: Path) -> None:
    _pem(tmp_path)
    env = {**_env(), "GITHUB_APP_CLIENT_ID": "Iv1.test", "GITHUB_APP_PRIVATE_KEY_FILE": "app.pem"}
    secret, _ = boot.github_app_secret(env, base=tmp_path)
    assert "PRIVATE KEY" in secret["stringData"]["private-key.pem"]


def test_github_app_half_configured_or_bad_file_is_an_error(
    boot: ModuleType, tmp_path: Path
) -> None:
    with pytest.raises(boot.StepError, match="GITHUB_APP_PRIVATE_KEY_FILE"):
        boot.github_app_secret({**_env(), "GITHUB_APP_CLIENT_ID": "Iv1.test"})
    with pytest.raises(boot.StepError, match="names no file"):
        boot.github_app_secret(
            {
                **_env(),
                "GITHUB_APP_CLIENT_ID": "Iv1.test",
                "GITHUB_APP_PRIVATE_KEY_FILE": str(tmp_path / "missing.pem"),
            }
        )
    bad = tmp_path / "bad.pem"
    bad.write_text("secret-content-not-a-key", encoding="ascii")
    with pytest.raises(boot.StepError, match="not a PEM") as info:
        boot.github_app_secret(
            {**_env(), "GITHUB_APP_CLIENT_ID": "x", "GITHUB_APP_PRIVATE_KEY_FILE": str(bad)}
        )
    assert "secret-content-not-a-key" not in str(info.value)


# --------------------------------------------------------------------------- RBAC
def _core_docs() -> list[dict[str, Any]]:
    docs: list[dict[str, Any]] = []
    for path in (CORE / "mlops-core" / "pipeline.yaml", CORE / "pipeline-serving-rbac.yaml"):
        docs += [d for d in yaml.safe_load_all(path.read_text(encoding="utf-8")) if d]
    return docs


def test_pipeline_role_is_exactly_rollout_get_and_replicaset_list() -> None:
    docs = _core_docs()
    (role,) = [d for d in docs if d["kind"] == "Role"]
    assert role["metadata"]["namespace"] == "serving"
    rules = sorted(
        (
            tuple(r["apiGroups"]),
            tuple(r["resources"]),
            tuple(r["verbs"]),
            tuple(r.get("resourceNames", [])),
        )
        for r in role["rules"]
    )
    assert rules == [
        (("apps",), ("replicasets",), ("list",), ()),
        (("argoproj.io",), ("rollouts",), ("get",), ("model-api",)),
    ]
    (binding,) = [d for d in docs if d["kind"] == "RoleBinding"]
    assert binding["roleRef"]["name"] == role["metadata"]["name"]
    assert binding["subjects"] == [
        {"kind": "ServiceAccount", "name": "pipeline", "namespace": "mlops-core"}
    ]
    (sa,) = [d for d in docs if d["kind"] == "ServiceAccount"]
    assert sa["metadata"]["name"] == "pipeline"
    assert not [d for d in docs if d["kind"] in ("ClusterRole", "ClusterRoleBinding")]


def test_scheduler_may_run_pods_only_in_mlops_core(values: dict[str, Any]) -> None:
    assert values["multiNamespaceMode"] is False
    assert values["rbac"]["create"] is True


# --------------------------------------------------------------------------- smoke helpers
@pytest.fixture(scope="module")
def smoke() -> ModuleType:
    return _load("cluster_smoke")


IMAGE = "ghcr.io/x/mlops-training@sha256:" + "b" * 64


def _pod(task_id: str, image: str = IMAGE, image_id: str | None = None) -> dict[str, Any]:
    return {
        "metadata": {
            "name": f"cluster-smoke-{task_id}-abc",
            "uid": task_id,
            "creationTimestamp": "2026-12-08T10:00:00Z",
            "labels": {"task_id": task_id, "try_number": "1", "dag_id": "cluster_smoke"},
        },
        "spec": {
            "containers": [{"name": "base", "image": image}, {"name": "airflow-xcom-sidecar"}]
        },
        "status": {
            "phase": "Succeeded",
            "conditions": [{"type": "PodScheduled", "lastTransitionTime": "2026-12-08T10:00:00Z"}],
            "containerStatuses": [
                {
                    "name": "base",
                    "imageID": image_id or IMAGE,
                    "state": {
                        "terminated": {
                            "startedAt": "2026-12-08T10:00:04Z",
                            "finishedAt": "2026-12-08T10:00:07Z",
                            "exitCode": 0,
                        }
                    },
                }
            ],
        },
    }


def test_pod_task_timings(smoke: ModuleType) -> None:
    t = smoke.pod_task_timings(_pod("mlops_info"))
    assert t["task_id"] == "mlops_info"
    assert t["created_to_base_started_s"] == 4.0
    assert t["base_run_s"] == 3.0
    assert t["exit_code"] == 0
    assert t["image"] == IMAGE
    running = _pod("x")
    running["status"]["containerStatuses"][0]["state"] = {}
    assert smoke.pod_task_timings(running)["created_to_base_started_s"] is None


def test_check_pod_run(smoke: ModuleType) -> None:
    info = {
        "mlops_framework": "0.2.0",
        "storage": {"kind": "s3", "location": f"DataStore(s3:{smoke.S3_IN_CLUSTER})"},
        "mlflow_tracking_uri": smoke.MLFLOW_IN_CLUSTER,
    }
    good = {"pods": [smoke.pod_task_timings(_pod(t)) for t in smoke.POD_TASKS]}
    assert smoke.check_pod_run(good, IMAGE, info) == []
    other = "ghcr.io/x/mlops-training@sha256:" + "c" * 64
    bad = {"pods": [smoke.pod_task_timings(_pod("mlops_info", image=other, image_id=other))]}
    problems = smoke.check_pod_run(bad, IMAGE, {"storage": {"kind": "file"}})
    text = "; ".join(problems)
    assert "no mlops_framework" in text
    assert "storage" in text
    assert "pods ran" in text
    assert "image IDs" in text
    assert "pods seen" in text
    assert smoke.info_problems("not json") == ["XCom is not a JSON object: str"]


def test_image_digest(smoke: ModuleType) -> None:
    assert smoke.image_digest(IMAGE) == "sha256:" + "b" * 64
    assert smoke.image_digest("docker.io/library/x@sha256:" + "d" * 64) == "sha256:" + "d" * 64
    with pytest.raises(ValueError, match="no digest"):
        smoke.image_digest("x:latest")


def test_revision_helpers(smoke: ModuleType, app: dict[str, Any]) -> None:
    assert smoke.own_revision(app, smoke.REPO_URL) == "main"
    assert smoke.chart_parameters(app) == dict.fromkeys(smoke.GIT_SYNC_PARAMETERS, "main")
    split = json.loads(json.dumps(app))
    split["spec"]["sources"].append(
        {"repoURL": smoke.REPO_URL, "targetRevision": "other", "path": "x"}
    )
    with pytest.raises(AssertionError, match="different revisions"):
        smoke.own_revision(split, smoke.REPO_URL)
    assert (
        smoke.own_revision({"spec": {"source": {"repoURL": "https://e.org"}}}, smoke.REPO_URL)
        is None
    )


def test_git_sync_env(smoke: ModuleType) -> None:
    spec = {
        "initContainers": [
            {"name": "git-sync-init", "env": [{"name": "GITSYNC_REF", "value": "b"}]}
        ],
        "containers": [
            {"name": "scheduler", "env": [{"name": "GITSYNC_REF", "value": "ignored"}]},
            {
                "name": "git-sync",
                "env": [
                    {"name": "GIT_SYNC_BRANCH", "value": "b"},
                    {"name": "GIT_SYNC_REV", "value": "HEAD"},
                    {"name": "GITSYNC_PASSWORD", "valueFrom": {}},
                ],
            },
        ],
    }
    assert smoke.git_sync_env(spec) == {
        "git-sync-init.GITSYNC_REF": "b",
        "git-sync.GIT_SYNC_BRANCH": "b",
        "git-sync.GIT_SYNC_REV": "HEAD",
    }


def test_task_instance_summary(smoke: ModuleType) -> None:
    items = [
        {"task_id": "b", "state": "success", "start_date": "2", "duration": 1.234, "try_number": 1},
        {"task_id": "a", "state": "failed", "start_date": "1", "duration": None, "try_number": 3},
    ]
    out = smoke.task_instance_summary(items)
    assert list(out) == ["a", "b"]
    assert out["b"]["duration_s"] == 1.23
    assert out["a"]["try_number"] == 3


def test_airflow_containers_footprint(smoke: ModuleType) -> None:
    containers = [
        {
            "namespace": "mlops-core",
            "pod": "airflow-scheduler-1",
            "mem_mib": {"mean": 300.0},
            "cpu_pct": {"mean": 2.0},
        },
        {
            "namespace": "mlops-core",
            "pod": "airflow-scheduler-1",
            "mem_mib": {"mean": 20.0},
            "cpu_pct": {"mean": 0.5},
        },
        {
            "namespace": "mlops-core",
            "pod": "mlflow-1",
            "mem_mib": {"mean": 500.0},
            "cpu_pct": {"mean": 1.0},
        },
        {
            "namespace": "serving",
            "pod": "airflow-lookalike",
            "mem_mib": {"mean": 1.0},
            "cpu_pct": {"mean": 1.0},
        },
    ]
    out = smoke.airflow_containers(containers)
    assert list(out["pods"]) == ["airflow-scheduler-1"]
    assert out["pods"]["airflow-scheduler-1"]["containers"] == 2
    assert out["mem_mib_mean"] == 320.0
    assert out["cpu_pct_mean"] == 2.5


def test_rbac_expectations_match_the_manifests(smoke: ModuleType) -> None:
    expected = smoke.RBAC_EXPECTED
    assert all(len(k.split(" ")) == 4 for k in expected)
    assert expected["pipeline list secrets mlops-core"] is False
    assert expected["pipeline create pods mlops-core"] is False
    assert expected["pipeline get rollouts.argoproj.io/model-api serving"] is True
    assert expected["pipeline list replicasets.apps serving"] is True
    assert expected["scheduler create pods serving"] is False
    assert smoke.SCHEDULER_SA == "airflow-scheduler"


def test_airflow_sub_commands_parse(smoke: ModuleType) -> None:
    assert smoke.parse_args(["airflow"]).command == "airflow"
    args = smoke.parse_args(["airflow-alert", "--dag-id", "x", "--limit", "5"])
    assert (args.dag_id, args.limit) == ("x", 5.0)
    assert smoke.parse_args(["airflow-alert"]).dag_id == smoke.ALERT_DRILL_DAG
    assert "mlops-airflow" in smoke.DASHBOARD_UIDS
    boot = _load("cluster_bootstrap")
    assert smoke.REPO_URL == boot.REPO_URL
    assert smoke.GIT_SYNC_PARAMETERS == boot.REVISION_PARAMETERS
    assert smoke.AIRFLOW_URI == boot.AIRFLOW_HOST_URI


def test_test_cluster_switches_off_time_schedules_and_creates_dags_unpaused(
    values: dict[str, Any],
) -> None:
    # decision D44: one setting for every Airflow component that parses DAG files (the global
    # env list reaches scheduler, DAG processor and API server)
    env = {e["name"]: e.get("value") for e in values["env"]}
    assert env["MLOPS_DAG_TIME_SCHEDULES"] == "off"
    for component in ("scheduler", "dagProcessor", "apiServer"):
        names = {e["name"] for e in values.get(component, {}).get("env", [])}
        assert "MLOPS_DAG_TIME_SCHEDULES" not in names  # no component overrides it
    assert values["config"]["core"]["dags_are_paused_at_creation"] == "False"


def test_task_logs_are_fetched_from_the_pod_ip(values: dict[str, Any]) -> None:
    # the API server reads logs from the scheduler's log server by the recorded host name
    assert values["config"]["core"]["hostname_callable"] == "airflow.utils.net.get_host_ip_address"
