"""Pipeline pods for DAG tasks: one ``mlops`` command per pod (brief D1, D27, D30 (7)).

``mlops_task(task_id, ["validation", "run", "--month", "{{ params.month }}"])`` returns a
KubernetesPodOperator that runs the command in the released training image and returns the
command's JSON result (its stdout) as XCom ``return_value``:

* image: ``training`` of ``pipeline_images.json`` next to this file (git-sync delivers it with
  the DAGs; read when the DAG file is parsed), always ``<repository>@sha256:<digest>``;
* namespace ``mlops-core``, service account ``pipeline``, in-cluster configuration through the
  Airflow connection ``mlops_kubernetes`` (deploy/kind/airflow-values.yaml; it also pins the
  XCom sidecar image by tag and digest);
* environment: the ConfigMap ``pipeline-env`` and the keys of the Secret ``s3-credentials``;
  with the GitHub App (Secret ``github-app``, optional) also ``MLOPS_GITHUB_APP_CLIENT_ID`` and
  the private key as a file named by ``MLOPS_GITHUB_APP_PRIVATE_KEY_FILE``;
* the shell text of the pod is the constant :data:`POD_SCRIPT`; the command and every templated
  value arrive as arguments (``"$@"``) or environment variables, never inside shell text;
* resource classes ``small`` (1 CPU) and ``training`` (4 CPUs), two retries, non-root
  (user 10001 of docker/training/Dockerfile), pod deleted after success and kept after a
  failure.

Only the standard library is imported at module level (the scheduler parses every DAG file
often); Airflow and the Kubernetes client are imported inside :func:`mlops_task`. The other
functions are plain data and are unit-tested without Airflow (tests/dags/test_mlops_pod.py).
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any

DAG_FOLDER = Path(__file__).resolve().parent
IMAGES_FILE = DAG_FOLDER / "pipeline_images.json"
IMAGE_KEY = "training"
IMAGE_RE = re.compile(r"^[a-z0-9][a-z0-9._/-]*(?::[0-9]+)?[a-z0-9._/-]*@sha256:[0-9a-f]{64}$")

NAMESPACE = "mlops-core"
SERVICE_ACCOUNT = "pipeline"
KUBERNETES_CONN_ID = "mlops_kubernetes"
ENV_CONFIGMAP = "pipeline-env"
S3_SECRET = "s3-credentials"
GITHUB_APP_SECRET = "github-app"
GITHUB_APP_DIR = "/var/run/secrets/mlops/github-app"
GITHUB_APP_KEY_ITEM = "private-key.pem"
RUN_AS_USER = 10001  # user "mlops" of docker/training/Dockerfile
RETRIES = 2  # SR1.7
RETRY_DELAY = timedelta(minutes=1)
STARTUP_TIMEOUT_S = 600  # the first pull of the training image by the node
XCOM_FILE = "/airflow/xcom/return.json"  # emptyDir shared with the XCom sidecar

#: The pod's shell text, constant. ``mlops "$@"`` writes its JSON result to the XCom file;
#: the result is echoed to the log as well; the exit code of ``mlops`` is the pod's.
POD_SCRIPT = (
    f'mlops "$@" > {XCOM_FILE}; rc=$?; '
    f'cat {XCOM_FILE}; echo; echo "mlops exited with $rc" >&2; exit "$rc"'
)
POD_SCRIPT_NAME = "mlops-pod"  # $0 of the script

#: Resource classes (D30 (7)). Training: 4 CPUs like the measured container trainings, memory
#: from their peak RSS of 811-855 MB (docs/e2e.md, "Cost, batch 2023-12 in the container")
#: with head room, the same 1.5 GiB limit as the Compose trainer (docs/platform.md). Small:
#: 1 CPU; the request covers the measured peak RSS of the smoke-DAG commands, 152-181 MiB
#: (docs/airflow.md); the 1 GiB limit is head room for the monthly validation and feature
#: steps, whose memory in a pod has not been measured yet.
RESOURCE_CLASSES: dict[str, dict[str, dict[str, str]]] = {
    "small": {
        "requests": {"cpu": "250m", "memory": "256Mi"},
        "limits": {"cpu": "1", "memory": "1Gi"},
    },
    "training": {
        "requests": {"cpu": "1", "memory": "1Gi"},
        "limits": {"cpu": "4", "memory": "1536Mi"},
    },
}

#: Environment taken from the Secret ``s3-credentials``: framework keys and the AWS names that
#: DVC and boto3 read (``name -> key in the Secret``).
S3_ENV: dict[str, str] = {
    "MLOPS_S3_ACCESS_KEY_ID": "S3_ACCESS_KEY_ID",
    "MLOPS_S3_SECRET_ACCESS_KEY": "S3_SECRET_ACCESS_KEY",
    "MLOPS_S3_REGION": "S3_REGION",
    "AWS_ACCESS_KEY_ID": "S3_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY": "S3_SECRET_ACCESS_KEY",
    "AWS_DEFAULT_REGION": "S3_REGION",
}
#: Environment from the optional Secret ``github-app`` (absent: the variables are not set and
#: the promotion commands report the App as not configured).
GITHUB_APP_ENV: dict[str, str] = {
    "MLOPS_GITHUB_APP_CLIENT_ID": "client-id",
    "MLOPS_GITHUB_APP_PRIVATE_KEY_FILE": "private-key-file",
}
ENV_NAME_RE = re.compile(r"^[A-Z_][A-Z0-9_]*$")


# --------------------------------------------------------------------------- plain data
def read_images(path: Path = IMAGES_FILE) -> dict[str, str]:
    """``pipeline_images.json`` as a dict; every value must be a digest reference."""
    images = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(images, dict) or not images:
        raise ValueError(f"{path.name}: expected a JSON object of image references")
    for name, ref in images.items():
        if not isinstance(ref, str) or not IMAGE_RE.fullmatch(ref):
            raise ValueError(f"{path.name}: {name!r} is not '<repository>@sha256:<digest>'")
    return images


def pipeline_image(path: Path = IMAGES_FILE, key: str = IMAGE_KEY) -> str:
    """The image every pipeline pod runs (``training`` of ``pipeline_images.json``)."""
    images = read_images(path)
    if key not in images:
        raise ValueError(f"{path.name} has no {key!r} image")
    return images[key]


def resources(resource_class: str) -> dict[str, dict[str, str]]:
    """Requests and limits of a resource class (``small`` or ``training``)."""
    try:
        return {k: dict(v) for k, v in RESOURCE_CLASSES[resource_class].items()}
    except KeyError:
        raise ValueError(
            f"unknown resource class {resource_class!r}; use one of {sorted(RESOURCE_CLASSES)}"
        ) from None


def pod_arguments(command: Sequence[str]) -> list[str]:
    """``sh -c POD_SCRIPT mlops-pod <command...>``: the command as separate arguments.

    ``command`` is the ``mlops`` sub-command and its options, e.g. ``["info", "--json"]``;
    each item may be a Jinja template (KubernetesPodOperator renders ``arguments``).
    """
    if isinstance(command, str) or not command:
        raise ValueError("command must be a non-empty list of arguments, not one string")
    items = list(command)
    if not all(isinstance(a, str) for a in items):
        raise ValueError(f"every argument must be a string: {items!r}")
    if items[0] == "mlops":
        raise ValueError("leave out 'mlops': the pod script runs it")
    return [POD_SCRIPT_NAME, *items]


def env_vars(extra: Mapping[str, str] | None = None) -> list[dict[str, Any]]:
    """Environment of the container (besides ``pipeline-env``) as Kubernetes ``EnvVar`` dicts.

    ``extra`` are plain values (templates allowed) for the command; they may not shadow the
    secret-backed variables.
    """
    out: list[dict[str, Any]] = [
        {"name": name, "valueFrom": {"secretKeyRef": {"name": S3_SECRET, "key": key}}}
        for name, key in S3_ENV.items()
    ]
    out += [
        {
            "name": name,
            "valueFrom": {
                "secretKeyRef": {"name": GITHUB_APP_SECRET, "key": key, "optional": True}
            },
        }
        for name, key in GITHUB_APP_ENV.items()
    ]
    reserved = {e["name"] for e in out}
    for name, value in (extra or {}).items():
        if not ENV_NAME_RE.fullmatch(name):
            raise ValueError(f"invalid environment variable name {name!r}")
        if name in reserved:
            raise ValueError(f"{name} is set by the pod helper")
        out.append({"name": name, "value": str(value)})
    return out


def env_from() -> list[dict[str, Any]]:
    """``envFrom`` of the container: the ConfigMap ``pipeline-env``."""
    return [{"configMapRef": {"name": ENV_CONFIGMAP}}]


def volumes() -> list[dict[str, Any]]:
    """The optional GitHub App key as a read-only file (``private-key.pem``)."""
    return [
        {
            "name": "github-app",
            "secret": {
                "secretName": GITHUB_APP_SECRET,
                "optional": True,
                "defaultMode": 0o440,
                "items": [{"key": GITHUB_APP_KEY_ITEM, "path": GITHUB_APP_KEY_ITEM}],
            },
        }
    ]


def volume_mounts() -> list[dict[str, Any]]:
    """Mount of :func:`volumes` at ``GITHUB_APP_DIR``."""
    return [{"name": "github-app", "mountPath": GITHUB_APP_DIR, "readOnly": True}]


def pod_security_context() -> dict[str, Any]:
    """Pod level: non-root user of the training image, RuntimeDefault seccomp."""
    return {
        "runAsNonRoot": True,
        "runAsUser": RUN_AS_USER,
        "runAsGroup": RUN_AS_USER,
        "fsGroup": RUN_AS_USER,
        "seccompProfile": {"type": "RuntimeDefault"},
    }


def container_security_context() -> dict[str, Any]:
    """Base container and XCom sidecar: no privilege escalation, every capability dropped."""
    return {
        "allowPrivilegeEscalation": False,
        "capabilities": {"drop": ["ALL"]},
        "runAsNonRoot": True,
    }


def labels(resource_class: str) -> dict[str, str]:
    """Labels of a pipeline pod (KubernetesPodOperator adds dag_id, task_id, run_id, ...)."""
    return {
        "app.kubernetes.io/part-of": "mlops-framework",
        "app.kubernetes.io/component": "pipeline-task",
        "mlops-framework/resource-class": resource_class,
    }


def operator_kwargs(
    task_id: str,
    command: Sequence[str],
    *,
    resource_class: str = "small",
    env: Mapping[str, str] | None = None,
    images_file: Path = IMAGES_FILE,
) -> dict[str, Any]:
    """Every argument of the KubernetesPodOperator as plain data (models built later)."""
    return {
        "task_id": task_id,
        "name": task_id.replace("_", "-"),
        "namespace": NAMESPACE,
        "in_cluster": True,
        "kubernetes_conn_id": KUBERNETES_CONN_ID,
        "service_account_name": SERVICE_ACCOUNT,
        "automount_service_account_token": True,
        "image": pipeline_image(images_file),
        "image_pull_policy": "IfNotPresent",
        "cmds": ["/bin/sh", "-c", POD_SCRIPT],
        "arguments": pod_arguments(command),
        "env_vars": env_vars(env),
        "env_from": env_from(),
        "volumes": volumes(),
        "volume_mounts": volume_mounts(),
        "container_resources": resources(resource_class),
        "security_context": pod_security_context(),
        "container_security_context": container_security_context(),
        "xcom_sidecar_container_security_context": container_security_context(),
        "labels": labels(resource_class),
        "do_xcom_push": True,
        "get_logs": True,
        "log_events_on_failure": True,
        "on_finish_action": "delete_succeeded_pod",
        "startup_timeout_seconds": STARTUP_TIMEOUT_S,
        "retries": RETRIES,
        "retry_delay": RETRY_DELAY,
    }


#: Operator arguments a caller may still change through ``overrides``.
OVERRIDABLE = frozenset({"retries", "retry_delay", "startup_timeout_seconds"})


def merge_overrides(kwargs: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    """``kwargs`` updated with ``overrides``; the pod settings of this module stay fixed."""
    clash = (set(kwargs) - OVERRIDABLE) & set(overrides)
    if clash:
        raise ValueError(f"set by the pod helper, cannot override: {sorted(clash)}")
    return {**kwargs, **overrides}


# --------------------------------------------------------------------------- operator
def mlops_task(
    task_id: str,
    command: Sequence[str],
    *,
    resource_class: str = "small",
    env: Mapping[str, str] | None = None,
    **overrides: Any,
) -> Any:
    """A KubernetesPodOperator that runs ``mlops <command>`` in a pipeline pod.

    ``overrides`` go to the operator unchanged (e.g. ``trigger_rule``, ``retries``); the pod
    settings of this module cannot be overridden this way.
    """
    from airflow.providers.cncf.kubernetes.operators.pod import KubernetesPodOperator
    from kubernetes.client import ApiClient
    from kubernetes.client import models as k8s

    kwargs = merge_overrides(
        operator_kwargs(task_id, command, resource_class=resource_class, env=env), overrides
    )
    api = ApiClient()

    def model(data: Any, kind: str) -> Any:
        # dict -> Kubernetes model; the provider converts its own dict inputs the same way
        # (backcompat.backwards_compat_converters._convert_from_dict)
        return api._ApiClient__deserialize(data, kind)

    kwargs["env_vars"] = [model(e, "V1EnvVar") for e in kwargs["env_vars"]]
    kwargs["env_from"] = [model(e, "V1EnvFromSource") for e in kwargs["env_from"]]
    kwargs["volumes"] = [model(v, "V1Volume") for v in kwargs["volumes"]]
    kwargs["volume_mounts"] = [model(m, "V1VolumeMount") for m in kwargs["volume_mounts"]]
    kwargs["container_resources"] = k8s.V1ResourceRequirements(**kwargs["container_resources"])
    kwargs["security_context"] = model(kwargs["security_context"], "V1PodSecurityContext")
    for key in ("container_security_context", "xcom_sidecar_container_security_context"):
        kwargs[key] = model(kwargs[key], "V1SecurityContext")
    return KubernetesPodOperator(**kwargs)
