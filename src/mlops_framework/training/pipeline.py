"""Training batch orchestration: data -> B0 -> search -> refit -> evaluation -> gate -> MLflow.

:func:`fit_and_evaluate` is the pure compute step (no MLflow), used by
:func:`train_batch` and by the determinism tests; :func:`train_batch` adds data loading,
champion lookup, cost tracking, MLflow logging and registration.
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
from mlops_framework.common.lineage import GitInfo, git_info, lock_hash
from mlops_framework.common.logging import get_logger
from mlops_framework.common.mlflow_env import run_url
from mlops_framework.common.months import Month
from mlops_framework.common.storage import DataStore
from mlops_framework.features.columns import FEATURE_SET_VERSION, TARGET
from mlops_framework.features.pipeline import features_key
from mlops_framework.model.predictor import DurationPredictor
from mlops_framework.model.spec import FeatureSpec, Variant
from mlops_framework.training.baseline import ZonePairMedian
from mlops_framework.training.cost import CostReport, CostTracker
from mlops_framework.training.data import (
    BatchPlan,
    concat_months,
    features_metadata,
    load_months,
    plan_batch,
    verify_data_chain,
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
    window = concat_months(frames, plan.window)
    fit_frame = concat_months(frames, plan.fit_months)
    stop_frame = concat_months(frames, plan.stop_months)
    validation = frames[plan.validation_month]
    slices = config.evaluation.slices
    min_size = config.evaluation.min_slice_size
    y_val = validation[TARGET].to_numpy(dtype="float64")

    b0 = ZonePairMedian.fit(window)
    b0_metrics = evaluate(y_val, b0.predict(validation), validation, slices, min_size)

    results: dict[str, VariantResult] = {}
    for variant in variants:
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
        pred = predictor.predict(validation)
        results[variant] = VariantResult(
            variant=variant,
            search=search,
            predictor=predictor,
            metrics=evaluate(y_val, pred, validation, slices, min_size),
            behaviour=behaviour_tests(
                pred, validation["trip_distance"].to_numpy(), config.gate.behaviour
            ),
        )

    champion_metrics = None
    if champion is not None:
        champion_pred = champion.predict(validation)
        champion_metrics = evaluate(y_val, champion_pred, validation, slices, min_size)

    challenger = results[PRODUCTION_VARIANT]
    gate = evaluate_gate(
        challenger=challenger.metrics,
        b0=b0_metrics,
        behaviour=challenger.behaviour,
        champion=champion_metrics,
        champion_margin=config.gate.champion_margin,
        slice_tolerance=config.gate.slice_tolerance,
    )
    rows = {str(m): len(frames[m]) for m in plan.months_used}
    return BatchResult(
        plan=plan,
        seed=seed,
        rows=rows,
        b0=b0,
        b0_metrics=b0_metrics,
        variants=results,
        gate=gate,
        champion_version=champion.version if champion else None,
        champion_metrics=champion_metrics,
        b0_coverage=b0.coverage(validation),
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

    ``config`` overrides ``settings.training`` (tests use a tiny search budget); the seed
    defaults to ``config.seed``. The registered model name, aliases, experiment and
    tracking URI come from ``settings.base.mlflow`` unless ``tracking_uri`` is given.

    Raises:
        DataLineageError: a month of the window or the validation month has a broken chain
            raw file -> validated batch -> feature table (checked before anything is fitted
            or logged; see :func:`~mlops_framework.training.data.verify_data_chain`).
    """
    import mlflow

    from mlops_framework.training import tracking

    settings = settings or Settings()
    config = config or settings.training
    base = settings.base
    store = store or DataStore.from_settings(base.storage)
    seed = config.seed if seed is None else seed
    plan = plan_batch(batch_month, config)
    # Before any fitting and before MLflow is touched: every month used must have an
    # unbroken chain raw file -> validated batch -> feature table.
    data_hashes = verify_data_chain(store, plan.months_used)
    names = base.mlflow
    tracking.configure(tracking_uri or names.tracking_uri, names.experiment_name)

    git = git_info()
    lock = lock_hash()
    cfg_sha = config_hash(config)
    source_sha = source_tree_hash()
    contract_version = _contract_version(
        store, plan.months_used, settings.contract.contract_version
    )
    champion = load_champion(names.registered_model_name, names.champion_alias)

    with CostTracker(energy=energy, country_iso_code=config.cost.country_iso_code) as tracker:
        frames = load_months(store, plan.months_used)
        result = fit_and_evaluate(plan, frames, config, seed, champion=champion)
    cost = tracker.report
    log.info("batch %s: gate %s", plan.batch, result.gate.verdict)

    def tags_for(variant: str) -> dict[str, str]:
        return lineage_tags(
            plan=plan,
            variant=variant,
            seed=seed,
            data_hashes=data_hashes,
            contract_version=contract_version,
            git=git,
            lock=lock,
            training_config_sha256=cfg_sha,
            source_sha256=source_sha,
        )

    challenger = result.challenger
    variant_b = result.variants["b"]
    with mlflow.start_run(run_name=f"batch-{plan.batch}-seed{seed}") as parent:
        parent_tags = {
            **tags_for(PRODUCTION_VARIANT),
            "role": "challenger",
            "gate_verdict": result.gate.verdict,
            "champion_version": result.champion_version or "none",
            **dict(run_tags or {}),
        }
        mlflow.set_tags(parent_tags)
        _log_common(result, config, seed, cost, frames, store, plan)
        _log_variant(challenger)
        mlflow.log_metrics(result.b0_metrics.flat("b0_val_"))
        if result.champion_metrics is not None:
            mlflow.log_metrics(result.champion_metrics.flat("champion_val_"))
        mlflow.log_metrics(
            {
                "variant_b_val_mae": variant_b.metrics.mae,
                "variant_b_val_rmse": variant_b.metrics.rmse,
            }
        )
        mlflow.log_metric("gate_passed", float(result.gate.passed))
        tracking.log_json(result.gate.to_dict(), "gate/gate_report.json")
        logged_a = tracking.log_duration_model(
            challenger.predictor, frames[plan.validation_month], tags={"variant": "a"}
        )
        with mlflow.start_run(
            run_name=f"batch-{plan.batch}-seed{seed}-variant-b", nested=True
        ) as child:
            mlflow.set_tags({**tags_for("b"), "role": "comparison", **dict(run_tags or {})})
            _log_variant(variant_b)
            mlflow.log_metrics(result.b0_metrics.flat("b0_val_"))
            logged_b = tracking.log_duration_model(
                variant_b.predictor, frames[plan.validation_month], tags={"variant": "b"}
            )
        registered = None
        if result.gate.passed and register:
            version_tags = {
                **tags_for(PRODUCTION_VARIANT),
                "run_id": parent.info.run_id,
                "val_mae": repr(challenger.metrics.mae),
                "b0_val_mae": repr(result.b0_metrics.mae),
                "gate_verdict": result.gate.verdict,
            }
            mv = tracking.register(
                logged_a.model_uri,
                names.registered_model_name,
                version_tags,
                alias=names.challenger_alias,
            )
            registered = str(mv.version)
            mlflow.set_tag("registered_version", registered)
            log.info(
                "registered %s version %s as @%s",
                names.registered_model_name,
                registered,
                names.challenger_alias,
            )
        elif not result.gate.passed:
            mlflow.set_tag("rejection_reasons", " | ".join(result.gate.reasons)[:5000])
            log.info("challenger rejected: %s", result.gate.reasons)

    url = run_url(mlflow.get_tracking_uri(), parent.info.experiment_id, parent.info.run_id)
    if url is not None:
        log.info("MLflow run: %s", url)

    metrics: dict[str, Any] = {
        "challenger": challenger.metrics.to_dict(),
        "variant_b": variant_b.metrics.to_dict(),
        "b0": result.b0_metrics.to_dict(),
        "champion": None if result.champion_metrics is None else result.champion_metrics.to_dict(),
        "inner_val_mae": {v: r.search.best.inner_mae for v, r in result.variants.items()},
        "behaviour": {v: r.behaviour.to_dict() for v, r in result.variants.items()},
        "b0_pair_coverage_validation": result.b0_coverage,
        "unseen_categories_validation": result.unseen_validation,
    }
    return TrainingSummary(
        batch=str(plan.batch),
        seed=seed,
        run_id=parent.info.run_id,
        variant_b_run_id=child.info.run_id,
        model_uri=logged_a.model_uri,
        variant_b_model_uri=logged_b.model_uri,
        registered_version=registered,
        gate=result.gate.to_dict(),
        metrics=metrics,
        n_trees={v: r.n_trees for v, r in result.variants.items()},
        theta={v: r.theta for v, r in result.variants.items()},
        rows=result.rows,
        cost=cost.to_dict(),
        lineage=tags_for(PRODUCTION_VARIANT),
        booster_sha256={"a": logged_a.booster_sha256, "b": logged_b.booster_sha256},
        model_size_bytes={"a": logged_a.size_bytes, "b": logged_b.size_bytes},
        champion_version=result.champion_version,
        search={v: r.search.table().to_dict(orient="records") for v, r in result.variants.items()},
    )


def _log_common(
    result: BatchResult,
    config: TrainingConfig,
    seed: int,
    cost: CostReport,
    frames: Mapping[Month, pd.DataFrame],
    store: DataStore,
    plan: BatchPlan,
) -> None:
    """Params, rows, datasets, B0, cost and plan artefacts of the parent run."""
    import mlflow

    from mlops_framework.training import tracking

    mlflow.log_params(
        {
            "batch": str(plan.batch),
            "seed": seed,
            "num_threads": config.num_threads,
            "n_configs": config.search.n_configs,
            "max_trees": config.search.max_trees,
            "early_stopping_rounds": config.search.early_stopping_rounds,
            "rare_pair_min_count": config.features.rare_pair_min_count,
            "train_window": plan.train_window,
            "inner_fit_months": ",".join(str(m) for m in plan.fit_months),
            "inner_stop_months": ",".join(str(m) for m in plan.stop_months),
            "validation_month": str(plan.validation_month),
            **{f"lgb_{k}": v for k, v in config.lightgbm.fixed_params.items()},
        }
    )
    mlflow.log_metrics({f"rows_{m.replace('-', '_')}": float(n) for m, n in result.rows.items()})
    mlflow.log_metrics(cost.metrics())
    mlflow.log_metric("b0_pair_coverage_validation", result.b0_coverage)
    for m, frame in frames.items():
        context = "validation" if m == plan.validation_month else "training"
        tracking.log_dataset(
            frame,
            name=f"features-{m}",
            source=store.path("features", features_key(m)),
            context=context,
        )
    tracking.log_json(plan.to_dict(), "plan.json")
    tracking.log_json(config.model_dump(mode="json"), "config/training.json")
    tracking.log_json(cost.to_dict(), "cost/cost_report.json")
    tracking.log_frame(result.b0.to_frame(), "b0", "b0_table.parquet")
    tracking.log_json(
        {
            "global_median": result.b0.global_median,
            "n_pairs": len(result.b0.medians),
            "n_rows": result.b0.n_rows,
            "metrics": result.b0_metrics.to_dict(),
        },
        "b0/b0_summary.json",
    )
    tracking.log_json(
        {
            "unseen_categories_validation": result.unseen_validation,
            "b0_pair_coverage_validation": result.b0_coverage,
        },
        "evaluation/validation_coverage.json",
    )
    if result.champion_metrics is not None:
        tracking.log_json(result.champion_metrics.to_dict(), "evaluation/champion_metrics.json")


def _log_variant(result: VariantResult) -> None:
    """Params, metrics and artefacts of one variant in the active run."""
    import mlflow

    from mlops_framework.training import tracking

    mlflow.log_params(
        {
            "variant": result.variant,
            "num_trees": result.n_trees,
            **{f"theta_{k}": v for k, v in result.theta.items()},
        }
    )
    mlflow.log_metrics(result.metrics.flat("val_"))
    mlflow.log_metric("inner_val_mae", result.search.best.inner_mae)
    mlflow.log_metrics(
        {
            "behaviour_share_within_range": result.behaviour.share_within_range,
            "behaviour_min_prediction": result.behaviour.min_prediction,
            "behaviour_min_decile_step": result.behaviour.min_decile_step,
            "behaviour_passed": float(result.behaviour.passed),
        }
    )
    v = result.variant
    mlflow.log_text(result.search.table().to_csv(index=False), f"search/search_{v}.csv")
    tracking.log_json(result.predictor.state.to_dict(), f"model_state/category_state_{v}.json")
    tracking.log_json(
        result.search.inner_state.to_dict(), f"model_state/category_state_{v}_inner.json"
    )
    tracking.log_json(result.metrics.to_dict(), f"evaluation/metrics_{v}.json")
    tracking.log_json(result.behaviour.to_dict(), f"evaluation/behaviour_{v}.json")
