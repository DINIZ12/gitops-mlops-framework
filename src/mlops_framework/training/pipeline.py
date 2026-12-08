"""Training batch computation: data -> B0 -> search -> refit -> evaluation -> gate.

The compute functions (:func:`fit_baseline`, :func:`fit_variant`, :func:`evaluate_variant`,
:func:`evaluate_champion`, :func:`apply_gate`) are the one code path for every number.
:func:`fit_and_evaluate` chains them without MLflow (determinism tests, harness); the
stages of :mod:`mlops_framework.training.stages` call them with MLflow logging, one stage
per process; :func:`train_batch` runs those stages in one process.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mlops_framework.common.config import Settings, TrainingConfig
from mlops_framework.common.lineage import GitInfo
from mlops_framework.common.logging import get_logger
from mlops_framework.common.months import Month
from mlops_framework.common.storage import DataStore
from mlops_framework.features.columns import FEATURE_SET_VERSION, TARGET
from mlops_framework.model.predictor import DurationPredictor
from mlops_framework.model.spec import FeatureSpec, Variant
from mlops_framework.training.baseline import ZonePairMedian
from mlops_framework.training.cost import CostTracker
from mlops_framework.training.data import (
    BatchPlan,
    concat_months,
    features_metadata,
    load_months,
    plan_batch,
)
from mlops_framework.training.evaluation import Metrics, evaluate
from mlops_framework.training.gate import (
    BehaviourResult,
    GateReport,
    behaviour_tests,
    evaluate_gate,
)
from mlops_framework.training.search import SearchResult, refit, run_search

log = get_logger(__name__)

VARIANTS: tuple[Variant, ...] = ("a", "b")
#: Variant registered as challenger; variant (b) is only logged (report Table 19).
PRODUCTION_VARIANT: Variant = "a"


# --------------------------------------------------------------------------- champion
@dataclass(frozen=True)
class ChampionModel:
    """A model already in the registry, scored on the validation month."""

    version: str
    variant: str
    predict: Callable[[pd.DataFrame], np.ndarray]
    run_id: str | None = None


def load_registered_model(name: str, version: str) -> ChampionModel:
    """Load version ``version`` of registered model ``name`` as a pyfunc model."""
    import mlflow
    import mlflow.pyfunc
    from mlflow import MlflowClient

    model_version = MlflowClient().get_model_version(name, str(version))
    pyfunc = mlflow.pyfunc.load_model(f"models:/{name}/{model_version.version}")
    inputs = pyfunc.metadata.get_input_schema().input_names()

    def predict(frame: pd.DataFrame) -> np.ndarray:
        return np.asarray(pyfunc.predict(frame.loc[:, inputs]), dtype="float64")

    return ChampionModel(
        version=str(model_version.version),
        variant=str(model_version.tags.get("variant", "a")),
        predict=predict,
        run_id=model_version.run_id,
    )


def load_champion(name: str, alias: str) -> ChampionModel | None:
    """The model version holding ``alias``, or ``None`` when there is no champion yet."""
    from mlops_framework.training.tracking import version_by_alias

    model_version = version_by_alias(name, alias)
    if model_version is None:
        return None
    return load_registered_model(name, str(model_version.version))


# --------------------------------------------------------------------------- compute
@dataclass
class VariantResult:
    """Search, final model and month-t evaluation of one variant."""

    variant: Variant
    search: SearchResult
    predictor: DurationPredictor
    metrics: Metrics
    behaviour: BehaviourResult

    @property
    def n_trees(self) -> int:
        """K*: number of trees of the final model."""
        return self.search.best.best_iteration

    @property
    def theta(self) -> dict[str, Any]:
        """theta*: the selected hyper-parameters."""
        return dict(self.search.best.theta)


@dataclass
class BatchResult:
    """Everything computed for one batch, before logging."""

    plan: BatchPlan
    seed: int
    rows: dict[str, int]
    b0: ZonePairMedian
    b0_metrics: Metrics
    variants: dict[str, VariantResult]
    gate: GateReport
    champion_version: str | None = None
    champion_metrics: Metrics | None = None
    b0_coverage: float = 0.0
    unseen_validation: dict[str, int] = field(default_factory=dict)

    @property
    def challenger(self) -> VariantResult:
        """The production-variant result (the challenger)."""
        return self.variants[PRODUCTION_VARIANT]


@dataclass(frozen=True)
class BaselineResult:
    """B0 fitted on the window and its evaluation on month ``t``."""

    b0: ZonePairMedian
    metrics: Metrics
    coverage: float
    """Share of validation rows whose zone pair occurs in the window."""


@dataclass(frozen=True)
class FittedVariant:
    """Search and final model of one variant (before evaluation on month ``t``)."""

    variant: Variant
    search: SearchResult
    predictor: DurationPredictor


# The functions below are the computation of a training batch. fit_and_evaluate (one
# process, no MLflow) and the stages of training.stages (one MLflow run, one process per
# stage) both call them, so there is one code path for every number.
def evaluate_predictions(
    validation: pd.DataFrame, predictions: np.ndarray, config: TrainingConfig
) -> Metrics:
    """MAE, RMSE and slice MAE of ``predictions`` on the validation month."""
    return evaluate(
        validation[TARGET].to_numpy(dtype="float64"),
        predictions,
        validation,
        config.evaluation.slices,
        config.evaluation.min_slice_size,
    )


def fit_baseline(
    plan: BatchPlan, frames: Mapping[Month, pd.DataFrame], config: TrainingConfig
) -> BaselineResult:
    """Fit B0 on the window and evaluate it on month ``t``."""
    validation = frames[plan.validation_month]
    b0 = ZonePairMedian.fit(concat_months(frames, plan.window))
    return BaselineResult(
        b0=b0,
        metrics=evaluate_predictions(validation, b0.predict(validation), config),
        coverage=b0.coverage(validation),
    )


def fit_variant(
    plan: BatchPlan,
    frames: Mapping[Month, pd.DataFrame],
    config: TrainingConfig,
    seed: int,
    variant: Variant,
) -> FittedVariant:
    """Seeded search on the inner split, then the refit on the whole window."""
    window = concat_months(frames, plan.window)
    fit_frame = concat_months(frames, plan.fit_months)
    stop_frame = concat_months(frames, plan.stop_months)
    spec = FeatureSpec.for_variant(variant)
    log.info(
        "batch %s variant %s: search (%d configs)", plan.batch, variant, config.search.n_configs
    )
    search = run_search(fit_frame, stop_frame, spec, config, seed)
    log.info(
        "batch %s variant %s: theta*=%s K*=%d inner MAE %.4f; refit on %d rows",
        plan.batch,
        variant,
        search.best.theta,
        search.best.best_iteration,
        search.best.inner_mae,
        len(window),
    )
    predictor = refit(window, spec, config, search.best.theta, search.best.best_iteration, seed)
    return FittedVariant(variant=variant, search=search, predictor=predictor)


def evaluate_variant(
    predictor: DurationPredictor, validation: pd.DataFrame, config: TrainingConfig
) -> tuple[Metrics, BehaviourResult]:
    """Metrics and behaviour tests (raw predictions) of a fitted model on month ``t``."""
    pred = predictor.predict(validation)
    behaviour = behaviour_tests(pred, validation["trip_distance"].to_numpy(), config.gate.behaviour)
    return evaluate_predictions(validation, pred, config), behaviour


def evaluate_champion(
    champion: ChampionModel, validation: pd.DataFrame, config: TrainingConfig
) -> Metrics:
    """Metrics of the champion on month ``t``."""
    return evaluate_predictions(validation, champion.predict(validation), config)


def apply_gate(
    *,
    challenger: Metrics,
    behaviour: BehaviourResult,
    b0: Metrics,
    champion: Metrics | None,
    config: TrainingConfig,
) -> GateReport:
    """The promotion gate of Eq. (8) with the configured margins."""
    return evaluate_gate(
        challenger=challenger,
        b0=b0,
        behaviour=behaviour,
        champion=champion,
        champion_margin=config.gate.champion_margin,
        slice_tolerance=config.gate.slice_tolerance,
    )


def fit_and_evaluate(
    plan: BatchPlan,
    frames: Mapping[Month, pd.DataFrame],
    config: TrainingConfig,
    seed: int,
    *,
    champion: ChampionModel | None = None,
    variants: Sequence[Variant] = VARIANTS,
) -> BatchResult:
    """Fit B0 and every variant on the window, evaluate on month ``t`` and apply the gate."""
    if PRODUCTION_VARIANT not in variants:
        raise ValueError("variant (a) is required: it is the challenger")
    validation = frames[plan.validation_month]
    baseline = fit_baseline(plan, frames, config)

    results: dict[str, VariantResult] = {}
    for variant in variants:
        fitted = fit_variant(plan, frames, config, seed, variant)
        metrics, behaviour = evaluate_variant(fitted.predictor, validation, config)
        results[variant] = VariantResult(
            variant=variant,
            search=fitted.search,
            predictor=fitted.predictor,
            metrics=metrics,
            behaviour=behaviour,
        )

    champion_metrics = None
    if champion is not None:
        champion_metrics = evaluate_champion(champion, validation, config)

    challenger = results[PRODUCTION_VARIANT]
    gate = apply_gate(
        challenger=challenger.metrics,
        behaviour=challenger.behaviour,
        b0=baseline.metrics,
        champion=champion_metrics,
        config=config,
    )
    rows = {str(m): len(frames[m]) for m in plan.months_used}
    return BatchResult(
        plan=plan,
        seed=seed,
        rows=rows,
        b0=baseline.b0,
        b0_metrics=baseline.metrics,
        variants=results,
        gate=gate,
        champion_version=champion.version if champion else None,
        champion_metrics=champion_metrics,
        b0_coverage=baseline.coverage,
        unseen_validation=challenger.predictor.state.unseen_counts(validation),
    )


# --------------------------------------------------------------------------- lineage
def config_hash(config: TrainingConfig) -> str:
    """SHA-256 of the canonical JSON of the training configuration."""
    text = json.dumps(config.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def source_tree_hash() -> str:
    """SHA-256 over the ``mlops_framework`` package sources (relative path + bytes, sorted).

    ``git_dirty`` ignores untracked files, so this hash pins the code that actually ran
    even when new modules are not committed yet.
    """
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix in {".py", ".csv", ".json"}:
            digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\x00")
            digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\x00")
    return digest.hexdigest()


def lineage_tags(
    *,
    plan: BatchPlan,
    variant: str,
    seed: int,
    data_hashes: Mapping[str, Any],
    contract_version: str,
    git: GitInfo,
    lock: str,
    training_config_sha256: str,
    source_sha256: str,
    feature_set_version: str = FEATURE_SET_VERSION,
) -> dict[str, str]:
    """Lineage tags of brief section 7 (all values are strings)."""
    return {
        **git.as_tags(),
        "data_hashes": json.dumps(data_hashes, sort_keys=True, separators=(",", ":")),
        "train_window": plan.train_window,
        "validation_month": str(plan.validation_month),
        "contract_version": contract_version,
        "lock_hash": lock,
        "variant": variant,
        "seed": str(seed),
        "feature_set_version": feature_set_version,
        "batch": str(plan.batch),
        "training_config_sha256": training_config_sha256,
        "source_sha256": source_sha256,
    }


def _contract_version(store: DataStore, months: Sequence[Month], fallback: str) -> str:
    versions = set()
    for m in months:
        meta = features_metadata(store, m)
        if meta and meta.get("contract_version"):
            versions.add(str(meta["contract_version"]))
    if not versions:
        return fallback
    return versions.pop() if len(versions) == 1 else "mixed:" + ",".join(sorted(versions))


# --------------------------------------------------------------------------- summary
@dataclass
class TrainingSummary:
    """Typed result of :func:`train_batch`."""

    batch: str
    seed: int
    run_id: str
    variant_b_run_id: str
    model_uri: str
    variant_b_model_uri: str
    registered_version: str | None
    gate: dict[str, Any]
    metrics: dict[str, Any]
    n_trees: dict[str, int]
    theta: dict[str, dict[str, Any]]
    rows: dict[str, int]
    cost: dict[str, Any]
    lineage: dict[str, str]
    booster_sha256: dict[str, str]
    model_size_bytes: dict[str, int]
    champion_version: str | None
    search: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    @property
    def gate_passed(self) -> bool:
        return bool(self.gate["passed"])

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable representation."""
        return {
            "batch": self.batch,
            "seed": self.seed,
            "run_id": self.run_id,
            "variant_b_run_id": self.variant_b_run_id,
            "model_uri": self.model_uri,
            "variant_b_model_uri": self.variant_b_model_uri,
            "registered_version": self.registered_version,
            "champion_version": self.champion_version,
            "gate": self.gate,
            "metrics": self.metrics,
            "n_trees": self.n_trees,
            "theta": self.theta,
            "rows": self.rows,
            "cost": self.cost,
            "lineage": self.lineage,
            "booster_sha256": self.booster_sha256,
            "model_size_bytes": self.model_size_bytes,
            "search": self.search,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TrainingSummary:
        """Inverse of :meth:`to_dict`."""
        return cls(**{name: data[name] for name in cls.__dataclass_fields__})


# --------------------------------------------------------------------------- orchestration
def train_batch(
    batch_month: str | Month,
    *,
    settings: Settings | None = None,
    config: TrainingConfig | None = None,
    store: DataStore | None = None,
    tracking_uri: str | None = None,
    seed: int | None = None,
    register: bool = True,
    energy: bool = True,
    run_tags: Mapping[str, str] | None = None,
) -> TrainingSummary:
    """Train, evaluate, gate, log and (if the gate passes and ``register``) register batch t.

    Runs the stages of :mod:`mlops_framework.training.stages` one after the other in this
    process, on one MLflow run: the same functions as the stage commands, so the numbers
    are the same. The feature tables are read once and passed from stage to stage, and the
    cost is one measurement from the data loading to the gate (the stage commands measure
    each stage). If a stage fails, the run is marked FAILED (nothing retries it).

    ``config`` overrides ``settings.training`` (tests use a tiny search budget); the seed
    defaults to ``config.seed``. The registered model name, aliases, experiment and
    tracking URI come from ``settings.base.mlflow`` unless ``tracking_uri`` is given.

    Raises:
        DataLineageError: a month of the window or the validation month has a broken chain
            raw file -> validated batch -> feature table (checked before anything is fitted
            or logged; see :func:`~mlops_framework.training.data.verify_data_chain`).
    """
    from mlops_framework.training import stages

    env = stages.StageEnv.build(
        settings=settings, config=config, store=store, tracking_uri=tracking_uri
    )
    split = stages.run_split(
        batch_month, env=env, seed=seed, energy=energy, run_tags=run_tags, measure=False
    )
    run_id = split["run_id"]
    try:
        plan = plan_batch(split["batch"], env.config)
        country = env.config.cost.country_iso_code
        with CostTracker(energy=energy, country_iso_code=country) as tracker:
            frames = load_months(env.store, plan.months_used)
            stages.run_baseline(run_id, env=env, frames=frames, measure=False)
            stages.run_fit(run_id, env=env, frames=frames, measure=False)
            stages.run_evaluate_challenger(run_id, env=env, frames=frames, measure=False)
            stages.run_gate(run_id, env=env, measure=False)
        summary = stages.run_register(run_id, env=env, register=register, cost=tracker.report)
    except BaseException:
        stages.mark_failed(run_id)
        raise
    return TrainingSummary.from_dict(summary)
