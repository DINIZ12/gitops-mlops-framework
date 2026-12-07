"""MLflow helpers: experiment setup, model logging, registration, aliases and lineage.

Model logging: :class:`~mlops_framework.model.pyfunc.DurationModel` with the three model
files as artefacts, the variant's signature (14 inputs -> double) and an input example.
In MLflow 3 ``log_model`` creates a *logged model* (``models:/m-...``) linked to the active
run; ``register_model`` turns it into a numbered version of the registered model, whose
``run_id`` points back to the training run.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from mlops_framework.common.mlflow_env import prepare_mlflow_client_env
from mlops_framework.model.predictor import DurationPredictor
from mlops_framework.model.spec import FeatureSpec, input_example, model_signature

#: Optional artefact root for experiments this code creates (e.g. ``file:///.../mlartifacts``).
ARTIFACT_LOCATION_ENV = "MLOPS_MLFLOW_ARTIFACT_LOCATION"
MODEL_NAME_IN_RUN = "model"


def configure(tracking_uri: str, experiment_name: str) -> str:
    """Point MLflow at ``tracking_uri`` and make sure the experiment exists; return its id.

    A new experiment gets ``$MLOPS_MLFLOW_ARTIFACT_LOCATION`` as artefact location when set
    (a local path is turned into a ``file://`` URI).
    """
    prepare_mlflow_client_env()
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is not None:
        mlflow.set_experiment(experiment_id=experiment.experiment_id)
        return str(experiment.experiment_id)
    location = os.environ.get(ARTIFACT_LOCATION_ENV) or None
    if location and "://" not in location:
        location = Path(location).resolve().as_uri()
    experiment_id = mlflow.create_experiment(experiment_name, artifact_location=location)
    mlflow.set_experiment(experiment_id=experiment_id)
    return str(experiment_id)


def pip_requirements() -> list[str]:
    """Pinned requirements recorded with the model (the serving image installs its own)."""
    from importlib.metadata import PackageNotFoundError, version

    pins = []
    for dist, name in (
        ("mlflow", "mlflow-skinny"),
        ("lightgbm", "lightgbm"),
        ("pandas", "pandas"),
        ("numpy", "numpy"),
        ("mlops-framework", "mlops-framework"),
    ):
        try:
            pins.append(f"{name}=={version(dist)}")
        except PackageNotFoundError:
            pins.append(name)
    return pins


@dataclass(frozen=True)
class LoggedDurationModel:
    """Result of :func:`log_duration_model`."""

    model_uri: str
    model_id: str | None
    booster_sha256: str  # over LF-normalised text, see model_text_sha256
    size_bytes: int


def log_duration_model(
    predictor: DurationPredictor,
    example_frame: pd.DataFrame,
    *,
    name: str = MODEL_NAME_IN_RUN,
    tags: Mapping[str, str] | None = None,
) -> LoggedDurationModel:
    """Log ``predictor`` as a ``DurationModel`` pyfunc in the active run."""
    import mlflow

    from mlops_framework.common.lineage import model_text_sha256
    from mlops_framework.model.pyfunc import DurationModel

    spec: FeatureSpec = predictor.spec
    with tempfile.TemporaryDirectory(prefix="duration-model-") as tmp:
        paths = predictor.save(tmp)
        size = sum(p.stat().st_size for p in paths.values())
        info = mlflow.pyfunc.log_model(
            name=name,
            python_model=DurationModel(),
            artifacts={key: str(path) for key, path in paths.items()},
            signature=model_signature(spec),
            input_example=input_example(example_frame, spec),
            pip_requirements=pip_requirements(),
            tags=dict(tags or {}),
        )
        booster_sha = model_text_sha256(paths["booster"])
    return LoggedDurationModel(
        model_uri=info.model_uri,
        model_id=getattr(info, "model_id", None),
        booster_sha256=booster_sha,
        size_bytes=size,
    )


def log_json(obj: Any, artifact_file: str) -> None:
    """Log a JSON artefact in the active run."""
    import mlflow

    mlflow.log_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), artifact_file)


def log_frame(frame: pd.DataFrame, artifact_path: str, filename: str) -> None:
    """Log a DataFrame as a Parquet artefact in the active run."""
    import mlflow

    with tempfile.TemporaryDirectory(prefix="artefact-") as tmp:
        path = Path(tmp) / filename
        frame.to_parquet(path, index=False)
        mlflow.log_artifact(str(path), artifact_path=artifact_path)


def log_dataset(frame: pd.DataFrame, *, name: str, source: str, context: str) -> None:
    """Record a feature table as an MLflow dataset input of the active run."""
    import warnings

    import mlflow
    import mlflow.data
    from mlflow.data.dataset_source_registry import get_registered_sources, resolve_dataset_source

    origin: Any = source
    if "://" not in source and Path(source).exists():
        # A bare local path matches several registered sources (MLflow warns); pick the
        # local-artifact source explicitly.
        local = [s for s in get_registered_sources() if s.__name__ == "LocalArtifactDatasetSource"]
        origin = resolve_dataset_source(Path(source).resolve().as_uri(), local[:1] or None)
    with warnings.catch_warnings():
        # MLflow's hint about integer columns and missing values concerns schema inference
        # for serving; datasets here are only recorded as lineage.
        # The schema is inferred lazily, inside log_input, so both calls are covered.
        warnings.filterwarnings("ignore", message=".*integer column.*")
        dataset = mlflow.data.from_pandas(frame, source=origin, name=name, targets="duration_min")
        mlflow.log_input(dataset, context=context)


def register(
    model_uri: str,
    name: str,
    tags: Mapping[str, str],
    *,
    alias: str | None = None,
) -> Any:
    """Register ``model_uri`` under ``name`` with ``tags``; optionally set ``alias``."""
    import mlflow
    from mlflow import MlflowClient

    version = mlflow.register_model(model_uri, name, tags=dict(tags))
    if alias:
        MlflowClient().set_registered_model_alias(name, alias, version.version)
    return version


def version_by_alias(name: str, alias: str) -> Any | None:
    """Model version holding ``alias``, or ``None`` when the registry says it does not exist.

    Only "no registered model" and "model without this alias" mean ``None`` (no champion yet).
    Every other registry error (server unreachable, HTTP 5xx, authentication, timeout, locked
    store) propagates, so a caller never mistakes a failure for "no champion".
    """
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    client = MlflowClient()
    try:
        model = client.get_registered_model(name)
    except MlflowException as exc:
        if exc.error_code == "RESOURCE_DOES_NOT_EXIST":
            return None
        raise
    number = model.aliases.get(alias)
    if number is None:
        return None
    try:
        return client.get_model_version(name, str(number))
    except MlflowException as exc:
        if exc.error_code == "RESOURCE_DOES_NOT_EXIST":  # alias removed between the two calls
            return None
        raise
