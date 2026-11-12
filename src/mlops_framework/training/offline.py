"""Offline scoring of a registered model version on any month (out-of-time test months).

Scores the version (through its MLflow pyfunc, i.e. the serving code path) and the B0
table of its training run on a month's feature table: MAE, RMSE, per-slice MAE and the
behaviour tests on the raw predictions.
"""

from __future__ import annotations

from typing import Any

from mlops_framework.common.config import TrainingConfig
from mlops_framework.common.months import Month
from mlops_framework.common.storage import DataStore
from mlops_framework.features.columns import TARGET
from mlops_framework.training.baseline import ZonePairMedian
from mlops_framework.training.data import load_features
from mlops_framework.training.evaluation import evaluate
from mlops_framework.training.gate import behaviour_tests
from mlops_framework.training.pipeline import load_registered_model

B0_ARTIFACT = "b0/b0_table.parquet"


def load_run_baseline(run_id: str) -> ZonePairMedian:
    """The B0 table logged by a training run."""
    import mlflow.artifacts
    import pandas as pd

    path = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=B0_ARTIFACT)
    return ZonePairMedian.from_frame(pd.read_parquet(path))


def evaluate_version(
    name: str,
    version: str | int,
    month: str | Month,
    *,
    store: DataStore,
    config: TrainingConfig,
) -> dict[str, Any]:
    """Metrics of model ``name`` version ``version`` and of its B0 on ``month``."""
    from mlflow import MlflowClient

    m = Month.parse(month)
    model_version = MlflowClient().get_model_version(name, str(version))
    model = load_registered_model(name, str(version))
    frame = load_features(store, m)
    y = frame[TARGET].to_numpy(dtype="float64")
    slices, min_size = config.evaluation.slices, config.evaluation.min_slice_size
    pred = model.predict(frame)
    result: dict[str, Any] = {
        "model": name,
        "version": str(model_version.version),
        "aliases": list(model_version.aliases),
        "variant": model.variant,
        "train_window": model_version.tags.get("train_window"),
        "validation_month": model_version.tags.get("validation_month"),
        "month": str(m),
        "rows": len(frame),
        "metrics": evaluate(y, pred, frame, slices, min_size).to_dict(),
        "behaviour": behaviour_tests(
            pred, frame["trip_distance"].to_numpy(), config.gate.behaviour
        ).to_dict(),
    }
    if model_version.run_id:
        b0 = load_run_baseline(model_version.run_id)
        result["b0_metrics"] = evaluate(y, b0.predict(frame), frame, slices, min_size).to_dict()
        result["b0_pair_coverage"] = b0.coverage(frame)
        mae, b0_mae = result["metrics"]["mae"], result["b0_metrics"]["mae"]
        result["relative_improvement_over_b0"] = 1 - mae / b0_mae
    return result
