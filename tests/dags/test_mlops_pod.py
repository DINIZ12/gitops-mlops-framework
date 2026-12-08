"""Unit tests of the pod helper ``dags/mlops_pod.py`` without Airflow (plain-data functions).

The operator itself is built in the pinned Airflow image by the CI stage "dag-integrity"
(``dags/cluster_smoke.py`` uses it) and run in the cluster by
``scripts/cluster_smoke.py``.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
DAGS = REPO / "dags"
PIPELINE_YAML = REPO / "deploy" / "core" / "mlops-core" / "pipeline.yaml"
AIRFLOW_VALUES = REPO / "deploy" / "kind" / "airflow-values.yaml"
DIGEST = "sha256:" + "a" * 64


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_dags_mlops_pod", DAGS / "mlops_pod.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


mp = _load()


# --------------------------------------------------------------------------- image
def test_pipeline_image_is_the_training_digest_of_the_json_file() -> None:
    images = json.loads((DAGS / "pipeline_images.json").read_text(encoding="utf-8"))
    assert mp.pipeline_image() == images["training"]
    assert re.fullmatch(
        r"ghcr\.io/[a-z0-9-]+/mlops-training@sha256:[0-9a-f]{64}", images["training"]
    )


@pytest.mark.parametrize(
    "content",
    [
        {"training": "ghcr.io/x/mlops-training:latest"},
        {"training": "ghcr.io/x/mlops-training:1.0@sha256:short"},
        {"training": 42},
        [],
        {},
    ],
)
def test_a_reference_without_a_digest_is_refused(tmp_path: Path, content: object) -> None:
    path = tmp_path / "pipeline_images.json"
    path.write_text(json.dumps(content), encoding="utf-8")
    with pytest.raises(ValueError, match=r"pipeline_images.json"):
        mp.pipeline_image(path)


def test_missing_training_key_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "pipeline_images.json"
    path.write_text(json.dumps({"other": f"ghcr.io/x/y@{DIGEST}"}), encoding="utf-8")
    with pytest.raises(ValueError, match="training"):
        mp.pipeline_image(path)


def test_registry_with_port_and_tag_plus_digest_are_accepted(tmp_path: Path) -> None:
    path = tmp_path / "pipeline_images.json"
    ref = f"registry.local:5000/mlops-training@{DIGEST}"
    path.write_text(json.dumps({"training": ref}), encoding="utf-8")
    assert mp.pipeline_image(path) == ref


# --------------------------------------------------------------------------- command and shell
def test_arguments_are_separate_items_after_the_script_name() -> None:
    args = mp.pod_arguments(["validation", "run", "--month", "{{ params.month }}"])
    assert args == ["mlops-pod", "validation", "run", "--month", "{{ params.month }}"]


@pytest.mark.parametrize("bad", ["info --json", [], ["mlops", "info"], ["info", 3]])
def test_bad_commands_are_refused(bad: object) -> None:
    with pytest.raises(ValueError, match=r"command|argument|mlops"):
        mp.pod_arguments(bad)


def test_pod_script_is_constant_and_takes_the_command_as_arguments() -> None:
    script = mp.POD_SCRIPT
    assert 'mlops "$@" > /airflow/xcom/return.json' in script
    assert "{{" not in script
    assert "}}" not in script
    kwargs = mp.operator_kwargs("t", ["info", "--json"])
    assert kwargs["cmds"] == ["/bin/sh", "-c", script]
    assert kwargs["arguments"] == ["mlops-pod", "info", "--json"]


@pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX /bin/sh")
def test_pod_script_writes_stdout_to_the_xcom_file_and_keeps_the_exit_code(tmp_path: Path) -> None:
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "mlops").write_text(
        '#!/bin/sh\nprintf \'{"args": "%s"}\' "$*"\necho "log line" >&2\nexit "${RC:-0}"\n'
    )
    (fake / "mlops").chmod(0o755)
    xcom = tmp_path / "return.json"
    script = mp.POD_SCRIPT.replace(mp.XCOM_FILE, str(xcom))
    hostile = "x'; touch pwned; echo '$(id)`id`"
    for rc in ("0", "3"):
        proc = subprocess.run(
            ["/bin/sh", "-c", script, "mlops-pod", "info", hostile],
            env={"PATH": f"{fake}:/usr/bin:/bin", "RC": rc},
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == int(rc)
        assert json.loads(xcom.read_text()) == {"args": f"info {hostile}"}
        assert not (tmp_path / "pwned").exists()


def test_pod_script_is_valid_posix_shell() -> None:
    assert shlex.split(mp.POD_SCRIPT)  # balanced quotes


# --------------------------------------------------------------------------- environment
def test_environment_comes_from_secrets_and_the_configmap() -> None:
    env = {e["name"]: e for e in mp.env_vars()}
    for name in ("MLOPS_S3_ACCESS_KEY_ID", "MLOPS_S3_SECRET_ACCESS_KEY", "AWS_SECRET_ACCESS_KEY"):
        ref = env[name]["valueFrom"]["secretKeyRef"]
        assert ref["name"] == "s3-credentials"
        assert "value" not in env[name]
    app = env["MLOPS_GITHUB_APP_PRIVATE_KEY_FILE"]["valueFrom"]["secretKeyRef"]
    assert app == {"name": "github-app", "key": "private-key-file", "optional": True}
    assert env["MLOPS_GITHUB_APP_CLIENT_ID"]["valueFrom"]["secretKeyRef"]["optional"] is True
    assert mp.env_from() == [{"configMapRef": {"name": "pipeline-env"}}]


def test_secret_keys_exist_in_the_bootstrap_secret() -> None:
    spec = importlib.util.spec_from_file_location(
        "_boot_for_pod", REPO / "scripts" / "cluster_bootstrap.py"
    )
    assert spec is not None
    assert spec.loader is not None
    boot = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = boot
    spec.loader.exec_module(boot)
    assert set(mp.S3_ENV.values()) <= set(boot.SECRET_KEYS["s3-credentials"])
    assert set(mp.GITHUB_APP_ENV.values()) | {mp.GITHUB_APP_KEY_ITEM} == set(boot.GITHUB_APP_KEYS)
    assert boot.GITHUB_APP_SECRET == mp.GITHUB_APP_SECRET
    assert f"{mp.GITHUB_APP_DIR}/{mp.GITHUB_APP_KEY_ITEM}" == boot.GITHUB_APP_KEY_PATH


def test_extra_environment_is_plain_and_cannot_shadow_secrets() -> None:
    env = mp.env_vars({"MLOPS_MONTH": "{{ params.month }}"})
    assert env[-1] == {"name": "MLOPS_MONTH", "value": "{{ params.month }}"}
    with pytest.raises(ValueError, match="set by the pod helper"):
        mp.env_vars({"MLOPS_S3_SECRET_ACCESS_KEY": "x"})
    with pytest.raises(ValueError, match="invalid"):
        mp.env_vars({"bad-name": "x"})


def test_configmap_keys_are_framework_settings() -> None:
    docs = list(yaml.safe_load_all(PIPELINE_YAML.read_text(encoding="utf-8")))
    (cm,) = [d for d in docs if d["kind"] == "ConfigMap"]
    assert cm["metadata"]["name"] == mp.ENV_CONFIGMAP
    data = cm["data"]
    assert data["MLOPS_STORAGE_KIND"] == "s3"
    assert data["MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD"] == "false"
    for key in data:
        assert not re.search(r"PASSWORD|SECRET|ACCESS_KEY", key), key
    # every MLOPS_ key is a field of EnvOverrides (or the log level of common/logging.py)
    from mlops_framework.common.config import EnvOverrides
    from mlops_framework.common.logging import LOG_LEVEL_ENV

    fields = {f"MLOPS_{name.upper()}" for name in EnvOverrides.model_fields} | {LOG_LEVEL_ENV}
    assert {k for k in data if k.startswith("MLOPS_")} <= fields


def test_smoke_dag_expects_the_configmap_values() -> None:
    source = (DAGS / "cluster_smoke.py").read_text(encoding="utf-8")
    docs = list(yaml.safe_load_all(PIPELINE_YAML.read_text(encoding="utf-8")))
    (cm,) = [d for d in docs if d["kind"] == "ConfigMap"]
    consts = {
        t.id: n.value.value
        for n in ast.parse(source).body
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)
        for t in n.targets
        if isinstance(t, ast.Name)
    }
    assert consts["CLUSTER_S3_ENDPOINT"] == cm["data"]["MLOPS_S3_ENDPOINT_URL"]
    assert consts["CLUSTER_MLFLOW_URI"] == cm["data"]["MLOPS_MLFLOW_TRACKING_URI"]


# --------------------------------------------------------------------------- pod settings
def test_resource_classes() -> None:
    small, training = mp.resources("small"), mp.resources("training")
    assert small["limits"]["cpu"] == "1"
    assert training["limits"]["cpu"] == "4"
    for res in (small, training):
        assert set(res["requests"]) == set(res["limits"]) == {"cpu", "memory"}
    with pytest.raises(ValueError, match="unknown resource class"):
        mp.resources("huge")


def test_operator_settings() -> None:
    kw = mp.operator_kwargs("list_raw_months", ["ingestion", "list"], resource_class="training")
    assert kw["namespace"] == "mlops-core"
    assert kw["service_account_name"] == "pipeline"
    assert kw["in_cluster"] is True
    assert kw["kubernetes_conn_id"] == "mlops_kubernetes"
    assert kw["retries"] == 2
    assert kw["do_xcom_push"] is True
    assert kw["on_finish_action"] == "delete_succeeded_pod"  # kept after a failure
    assert kw["image"] == mp.pipeline_image()
    assert kw["container_resources"] == mp.resources("training")
    assert kw["labels"]["mlops-framework/resource-class"] == "training"
    assert kw["name"] == "list-raw-months"
    pod = kw["security_context"]
    assert pod["runAsNonRoot"] is True
    assert pod["runAsUser"] == 10001
    assert pod["seccompProfile"] == {"type": "RuntimeDefault"}
    for ctx in (kw["container_security_context"], kw["xcom_sidecar_container_security_context"]):
        assert ctx["allowPrivilegeEscalation"] is False
        assert ctx["capabilities"] == {"drop": ["ALL"]}


def test_training_image_user_is_the_pod_user() -> None:
    dockerfile = (REPO / "docker" / "training" / "Dockerfile").read_text(encoding="utf-8")
    assert f"--uid {mp.RUN_AS_USER} mlops" in dockerfile
    assert 'ENTRYPOINT ["mlops"]' in dockerfile


def test_github_app_key_is_an_optional_read_only_file() -> None:
    (vol,) = mp.volumes()
    assert vol["secret"]["secretName"] == "github-app"
    assert vol["secret"]["optional"] is True
    assert vol["secret"]["items"] == [{"key": "private-key.pem", "path": "private-key.pem"}]
    (mount,) = mp.volume_mounts()
    assert mount["readOnly"] is True
    assert mount["mountPath"] == mp.GITHUB_APP_DIR


def test_xcom_sidecar_image_is_pinned_in_the_connection() -> None:
    values = yaml.safe_load(AIRFLOW_VALUES.read_text(encoding="utf-8"))
    (env,) = [e for e in values["env"] if e["name"] == "AIRFLOW_CONN_MLOPS_KUBERNETES"]
    conn = json.loads(env["value"])
    assert conn["conn_type"] == "kubernetes"
    extra = conn["extra"]
    assert extra["in_cluster"] is True
    assert extra["namespace"] == mp.NAMESPACE
    assert re.fullmatch(
        r"alpine:3\.\d+\.\d+@sha256:[0-9a-f]{64}", extra["xcom_sidecar_container_image"]
    )
    res = json.loads(extra["xcom_sidecar_container_resources"])
    assert set(res["requests"]) == set(res["limits"]) == {"cpu", "memory"}
    assert mp.KUBERNETES_CONN_ID == "mlops_kubernetes"


def test_overrides_cannot_change_the_pod_settings() -> None:
    kw = mp.operator_kwargs("t", ["info"])
    with pytest.raises(ValueError, match="cannot override"):
        mp.merge_overrides(kw, {"image": "evil:latest"})
    merged = mp.merge_overrides(kw, {"retries": 0, "trigger_rule": "all_done"})
    assert merged["retries"] == 0
    assert merged["trigger_rule"] == "all_done"
    assert merged["image"] == kw["image"]
