"""Faulty model versions for the rollback tests (decision D28).

``register_faulty_version`` copies a registered version into a NEW version whose ``predict``
fails (``failing``) or waits first (``slow``). The wrapper class lives in a plain file
(``harness/model_code/faulty_duration_model.py``); an instance of it is logged like the
framework logs ``DurationModel``, with the file's module pickled by value, so the version loads
in the model API (also in a Linux pod when registered from Windows) without ``harness``.
Nothing here is part of the framework or of an image.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
import tempfile
from pathlib import Path
from typing import Any

log = logging.getLogger("harness.faults")

KINDS = ("failing", "slow")
TAG_FAULT = "harness_fault"
TAG_SOURCE = "fault_source_version"
TAG_DELAY = "fault_delay_ms"
TAG_REGISTERED_BY = "registered_by"
EXPERIMENT_SUFFIX = "-harness-faults"
MODEL_CODE = Path(__file__).resolve().parent / "model_code" / "faulty_duration_model.py"
ARTEFACT_KEYS = ("booster", "category_state", "feature_spec")


def load_model_code() -> Any:
    """The module of ``MODEL_CODE`` (a plain file, not part of an installed package)."""
    name = "_mlops_harness_faulty_duration_model"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, MODEL_CODE)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class FaultError(RuntimeError):
    """A faults command cannot be carried out (message for the operator)."""


def _client() -> Any:
    from mlops_framework.common.mlflow_env import prepare_mlflow_client_env

    prepare_mlflow_client_env()
    import mlflow
    from mlflow import MlflowClient

    from mlops_framework.common.config import Settings

    mlflow.set_tracking_uri(Settings().base.mlflow.tracking_uri)
    return MlflowClient()


def _experiment_id(client: Any, base_name: str) -> str:
    import os

    name = base_name + EXPERIMENT_SUFFIX
    experiment = client.get_experiment_by_name(name)
    if experiment is not None:
        return str(experiment.experiment_id)
    location = os.environ.get("MLOPS_MLFLOW_ARTIFACT_LOCATION") or None
    if location and "://" not in location:
        location = Path(location).resolve().as_uri()
    return str(client.create_experiment(name, artifact_location=location))


def register_faulty_version(
    *,
    kind: str,
    from_version: int,
    delay_ms: int = 300,
    alias: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Register a faulty copy of ``from_version``; return the JSON result."""
    if kind not in KINDS:
        raise FaultError(f"kind must be one of {KINDS}, got {kind!r}")
    if delay_ms < 0:
        raise FaultError("delay-ms must not be negative")
    client = _client()
    import cloudpickle
    import mlflow
    from mlflow.exceptions import MlflowException
    from mlflow.models import Model

    from mlops_framework.common.config import Settings
    from mlops_framework.training.tracking import MODEL_NAME_IN_RUN

    names = Settings().base.mlflow
    name = model or names.registered_model_name
    try:
        source = client.get_model_version(name, str(from_version))
    except MlflowException as exc:
        raise FaultError(f"model {name!r} has no version {from_version}: {exc}") from exc
    experiment_id = _experiment_id(client, names.experiment_name)

    with tempfile.TemporaryDirectory(prefix="faulty-model-") as tmp:
        local = Path(
            mlflow.artifacts.download_artifacts(
                artifact_uri=f"models:/{name}/{from_version}", dst_path=tmp
            )
        )
        meta = Model.load(str(local))
        artefacts = {
            key: str(local / "artifacts" / _find(local / "artifacts", key)) for key in ARTEFACT_KEYS
        }
        requirements = [
            line.strip()
            for line in (local / "requirements.txt").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
        ]
        config: dict[str, Any] = {"fault_kind": kind}
        if kind == "slow":
            config["fault_delay_ms"] = delay_ms
        tags = {
            TAG_FAULT: kind,
            TAG_SOURCE: str(from_version),
            TAG_REGISTERED_BY: "harness",
        }
        if kind == "slow":
            tags[TAG_DELAY] = str(delay_ms)
        with mlflow.start_run(
            experiment_id=experiment_id, run_name=f"faulty-{kind}-from-v{from_version}"
        ) as run:
            mlflow.set_tags({**tags, "role": "harness-fault"})
            code = load_model_code()
            cloudpickle.register_pickle_by_value(code)  # the class goes into python_model.pkl
            try:
                info = mlflow.pyfunc.log_model(
                    name=MODEL_NAME_IN_RUN,
                    python_model=code.FaultyDurationModel(kind, delay_ms if kind == "slow" else 0),
                    artifacts=artefacts,
                    signature=meta.signature,
                    pip_requirements=requirements,
                    model_config=config,
                )
            finally:
                cloudpickle.unregister_pickle_by_value(code)
        run_id = run.info.run_id
        version = mlflow.register_model(info.model_uri, name, tags=tags)
    client.update_model_version(
        name,
        str(version.version),
        description=f"Harness fault ({kind}) copied from v{from_version}",
    )
    alias_set = False
    if alias:
        client.set_registered_model_alias(name, alias, str(version.version))
        alias_set = True
    log.info(
        "registered %s version %s of %s (source v%s)", kind, version.version, name, from_version
    )
    return {
        "model": name,
        "version": int(version.version),
        "kind": kind,
        "source_version": int(from_version),
        "source_run_id": source.run_id,
        "delay_ms": delay_ms if kind == "slow" else None,
        "run_id": run_id,
        "experiment": experiment_id,
        "alias": alias if alias_set else None,
        "alias_set": alias_set,
    }


def _find(folder: Path, key: str) -> str:
    """Name of the file or folder in ``folder`` stored for the artefact ``key``."""
    candidates = sorted(p.name for p in folder.iterdir() if p.name.split(".")[0] == key)
    if not candidates:
        raise FaultError(
            f"source model has no artefact {key!r} (found {[p.name for p in folder.iterdir()]})"
        )
    return candidates[0]


def list_faulty_versions(model: str | None = None) -> list[dict[str, Any]]:
    """All versions of the model that carry the tag ``harness_fault``."""
    client = _client()
    from mlops_framework.common.config import Settings

    name = model or Settings().base.mlflow.registered_model_name
    aliases: dict[str, list[str]] = {}
    for alias, number in client.get_registered_model(name).aliases.items():
        aliases.setdefault(str(number), []).append(alias)
    out = []
    for mv in client.search_model_versions(f"name = '{name}'"):
        tags = dict(mv.tags)
        if TAG_FAULT not in tags:
            continue
        out.append(
            {
                "model": name,
                "version": int(mv.version),
                "kind": tags[TAG_FAULT],
                "source_version": int(tags[TAG_SOURCE]) if TAG_SOURCE in tags else None,
                "delay_ms": int(tags[TAG_DELAY]) if TAG_DELAY in tags else None,
                "aliases": sorted(aliases.get(str(mv.version), [])),
            }
        )
    return sorted(out, key=lambda row: row["version"])


def remove_faulty_version(version: int, model: str | None = None) -> dict[str, Any]:
    """Delete a faulty version; refuse a version without the tag or the champion."""
    client = _client()
    from mlflow.exceptions import MlflowException

    from mlops_framework.common.config import Settings

    names = Settings().base.mlflow
    name = model or names.registered_model_name
    try:
        mv = client.get_model_version(name, str(version))
    except MlflowException as exc:
        raise FaultError(f"model {name!r} has no version {version}") from exc
    if TAG_FAULT not in dict(mv.tags):
        raise FaultError(f"version {version} has no tag {TAG_FAULT!r}: it is not a faulty version")
    held = [
        a for a, n in client.get_registered_model(name).aliases.items() if str(n) == str(version)
    ]
    if names.champion_alias in held:
        raise FaultError(f"version {version} is the {names.champion_alias}: refusing to delete it")
    for alias in held:
        client.delete_registered_model_alias(name, alias)
    client.delete_model_version(name, str(version))
    return {
        "model": name,
        "version": int(version),
        "removed": True,
        "aliases_removed": sorted(held),
    }
