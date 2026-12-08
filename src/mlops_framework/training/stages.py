"""Training as a chain of stages on one MLflow run (report Section 3.1.3, M3 decision D11).

``split`` -> (``baseline`` | ``fit``) -> ``evaluate-challenger`` -> ``gate`` -> ``register``.
Each stage can run in its own process (later: one Kubernetes pod per stage). State travels
only through the MLflow run created by ``split`` (parameters, tags, metrics, artefacts,
logged models) and the object store; no local file is shared between stages. The
computation is the one of :mod:`mlops_framework.training.pipeline` (``fit_baseline``,
``fit_variant``, ``evaluate_variant``, ``evaluate_champion``, ``apply_gate``), and
:func:`~mlops_framework.training.pipeline.train_batch` runs these same stage functions in
one process, so both paths give the same numbers.

Stage state (tags of the parent run):

* ``stage.<name>``: ``running`` while the stage works, then ``completed`` or ``failed``;
  ``stage.<name>.error`` holds the error of a failed attempt (removed when a retry succeeds).
* ``stages/<name>.json``: the stage record (its outputs and its cost), written before the
  tag becomes ``completed``. The commands print it.

Run status: the parent run (and the variant-(b) child) stay RUNNING between stages and
become FINISHED only at the end of ``register``. A stage that fails leaves the run RUNNING
with ``stage.<name>=failed``, so a retry of that stage on the same run works (Airflow
retries the task). Exceptions: a ``split`` that fails after creating its run marks that run
FAILED (its id was never returned, so nothing can retry it), and ``train_batch`` marks the
run FAILED when a stage fails (nothing retries it either). A stage that has completed
returns its stored record without changing anything when it is run again.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, fields
from typing import Any

import pandas as pd

from mlops_framework.common.config import Settings, TrainingConfig
from mlops_framework.common.lineage import git_info, lock_hash
from mlops_framework.common.logging import get_logger
from mlops_framework.common.mlflow_env import prepare_mlflow_client_env, run_url
from mlops_framework.common.months import Month
from mlops_framework.common.storage import DataStore
from mlops_framework.features.pipeline import features_key
from mlops_framework.model.predictor import DurationPredictor
from mlops_framework.training.cost import CostReport, CostTracker, combine_reports
from mlops_framework.training.data import (
    BatchPlan,
    load_months,
    plan_batch,
    verify_data_chain,
)
from mlops_framework.training.evaluation import Metrics
from mlops_framework.training.gate import BehaviourResult
from mlops_framework.training.pipeline import (
    PRODUCTION_VARIANT,
    VARIANTS,
    FittedVariant,
    TrainingSummary,
    _contract_version,
    apply_gate,
    config_hash,
    evaluate_champion,
    evaluate_variant,
    fit_baseline,
    fit_variant,
    lineage_tags,
    load_registered_model,
    source_tree_hash,
)

log = get_logger(__name__)

#: Stage names in run order (``baseline`` and ``fit`` may run at the same time).
STAGES: tuple[str, ...] = ("split", "baseline", "fit", "evaluate-challenger", "gate", "register")
#: Stages that must have completed before a stage may start.
REQUIRES: dict[str, tuple[str, ...]] = {
    "split": (),
    "baseline": ("split",),
    "fit": ("split",),
    "evaluate-challenger": ("split", "baseline", "fit"),
    "gate": ("split", "evaluate-challenger"),
    "register": ("split", "gate"),
}
RUNNING = "running"
COMPLETED = "completed"
FAILED = "failed"
_RUN_RUNNING = "RUNNING"
_RUN_FINISHED = "FINISHED"
_RUN_FAILED = "FAILED"
_CONFIG_TAG = "training_config_sha256"
_ERROR_LIMIT = 5000


class StageError(RuntimeError):
    """A stage cannot run on this run (unknown run, missing earlier stage, changed inputs)."""


def stage_tag(stage: str) -> str:
    """Tag of the parent run that holds the state of ``stage``."""
    return f"stage.{stage}"


def record_path(stage: str) -> str:
    """Artefact path of the record of ``stage``."""
    return f"stages/{stage}.json"


def cost_prefix(stage: str) -> str:
    """Metric prefix of the cost of one stage, e.g. ``cost_evaluate_challenger_``."""
    return f"cost_{stage.replace('-', '_')}_"


def stage_states(tags: Mapping[str, str]) -> dict[str, str]:
    """State of every stage of a run from its tags (``pending`` when never started)."""
    return {s: tags.get(stage_tag(s), "pending") for s in STAGES}


# --------------------------------------------------------------------------- environment
@dataclass(frozen=True)
class StageEnv:
    """Settings, training configuration, data store and tracking URI of a stage."""

    settings: Settings
    config: TrainingConfig
    store: DataStore
    tracking_uri: str

    @classmethod
    def build(
        cls,
        *,
        settings: Settings | None = None,
        config: TrainingConfig | None = None,
        store: DataStore | None = None,
        tracking_uri: str | None = None,
    ) -> StageEnv:
        """Defaults: ``Settings()``, its training config, its store and tracking URI."""
        settings = settings or Settings()
        return cls(
            settings=settings,
            config=config or settings.training,
            store=store or DataStore.from_settings(settings.base.storage),
            tracking_uri=tracking_uri or settings.base.mlflow.tracking_uri,
        )


@dataclass
class _Context:
    """What a stage knows about its run."""

    env: StageEnv
    client: Any
    run_id: str
    experiment_id: str
    split: dict[str, Any]
    plan: BatchPlan
    previous_state: str | None
    given_frames: Mapping[Month, pd.DataFrame] | None

    @property
    def seed(self) -> int:
        return int(self.split["seed"])

    def record(self, stage: str) -> dict[str, Any]:
        return read_record(self.run_id, stage)

    def frames(self, months: Iterable[Month]) -> dict[Month, pd.DataFrame]:
        """Feature tables of ``months``; read from the store after the data check.

        The raw -> validated -> features chain of each month is checked again, and its
        hashes must be the ones ``split`` recorded: a month re-published between the stages
        stops the stage.
        """
        months = list(months)
        if self.given_frames is not None:
            return {m: self.given_frames[m] for m in months}
        current = verify_data_chain(self.env.store, months)
        recorded = json.loads(self.split["lineage"]["data_hashes"])
        changed = [str(m) for m in months if current[str(m)] != recorded.get(str(m))]
        if changed:
            raise StageError(
                f"the data of {', '.join(changed)} changed after split of run {self.run_id}; "
                "start a new run with `mlops training split`"
            )
        return load_months(self.env.store, months)


# --------------------------------------------------------------------------- MLflow helpers
def _client(env: StageEnv) -> Any:
    prepare_mlflow_client_env()
    import mlflow
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(env.tracking_uri)
    return MlflowClient()


def _get_run(client: Any, run_id: str) -> Any:
    from mlflow.exceptions import MlflowException

    try:
        run = client.get_run(run_id)
    except MlflowException as exc:
        if exc.error_code in {"RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"}:
            raise StageError(f"unknown run id {run_id!r}: {exc.message}") from exc
        raise
    if run.info.lifecycle_stage == "deleted":
        raise StageError(f"run {run_id} is deleted")
    return run


def read_record(run_id: str, stage: str) -> dict[str, Any]:
    """The stored record of ``stage`` of run ``run_id``."""
    import mlflow.artifacts

    return dict(mlflow.artifacts.load_dict(f"runs:/{run_id}/{record_path(stage)}"))


def _record_text(record: Mapping[str, Any]) -> str:
    # No default=str: a value that is not plain JSON is a bug, not something to stringify.
    return json.dumps(record, indent=2, ensure_ascii=False)


@contextmanager
def _active(
    run_id: str | None = None,
    *,
    nested: bool = False,
    run_name: str | None = None,
    tags: Mapping[str, str] | None = None,
    success_status: str = _RUN_RUNNING,
) -> Iterator[str]:
    """Make a run (an existing one, or a new one) the active MLflow run for a block.

    MLflow's own ``with start_run()`` ends the run FINISHED or FAILED; a stage must leave
    it RUNNING for the next stage, so the block ends with ``success_status`` when it
    succeeds and with RUNNING when it raises.
    """
    import mlflow

    if run_id is None:
        run = mlflow.start_run(run_name=run_name, nested=nested, tags=dict(tags or {}))
    else:
        run = mlflow.start_run(run_id=run_id, nested=nested)
    status = _RUN_RUNNING
    try:
        yield run.info.run_id
        status = success_status
    finally:
        mlflow.end_run(status=status)


def _child_run_id(client: Any, experiment_id: str, run_id: str) -> str | None:
    """The variant-(b) child run of ``run_id``, if a ``fit`` attempt created it."""
    runs = client.search_runs(
        [experiment_id],
        filter_string=f"tags.mlflow.parentRunId = '{run_id}' and tags.role = 'comparison'",
        order_by=["attributes.start_time ASC"],
    )
    return runs[0].info.run_id if runs else None


def mark_failed(run_id: str) -> None:
    """Mark ``run_id`` and its child runs FAILED (one-command run that cannot continue)."""
    from mlflow import MlflowClient

    client = MlflowClient()
    try:
        run = client.get_run(run_id)
        if run.info.status == _RUN_FINISHED:
            return
        child = _child_run_id(client, run.info.experiment_id, run_id)
        if child is not None:
            client.set_terminated(child, _RUN_FAILED)
        client.set_terminated(run_id, _RUN_FAILED)
    except Exception as exc:  # the original error matters more than this one
        log.warning("could not mark run %s FAILED: %s", run_id, exc)


def abort_run(
    run_id: str, *, reason: str = "manual", env: StageEnv | None = None
) -> dict[str, Any]:
    """Mark an unfinished staged run and its variant (b) run FAILED, with ``aborted`` tags.

    A FINISHED run is left as it is (``status: "finished"``). A run that ``split`` did not
    create is refused. Running it again on an aborted run sets the same tags again.

    Raises:
        StageError: unknown run id, or a run without the ``stage.split`` tag.
    """
    env = env or StageEnv.build()
    client = _client(env)
    run = _get_run(client, run_id)
    tags = run.data.tags
    if stage_tag("split") not in tags:
        raise StageError(f"run {run_id} was not created by `mlops training split`")
    child = _child_run_id(client, run.info.experiment_id, run_id)
    result: dict[str, Any] = {
        "run_id": run_id,
        "variant_b_run_id": child,
        "previous_status": run.info.status,
        "stages": stage_states(tags),
        "reason": reason,
    }
    if run.info.status == _RUN_FINISHED:
        log.info("run %s is FINISHED; nothing to abort", run_id)
        return {**result, "status": "finished"}
    client.set_tag(run_id, "aborted", "true")
    client.set_tag(run_id, "aborted_reason", reason[:_ERROR_LIMIT])
    if child is not None:
        client.set_terminated(child, _RUN_FAILED)
    client.set_terminated(run_id, _RUN_FAILED)
    log.info("run %s aborted: %s", run_id, reason)
    return {**result, "status": "aborted"}


def _log_run_url(experiment_id: str, run_id: str) -> None:
    import mlflow

    url = run_url(mlflow.get_tracking_uri(), experiment_id, run_id)
    if url is not None:
        log.info("MLflow run: %s", url)


# --------------------------------------------------------------------------- stage runner
def _run_stage(
    stage: str,
    run_id: str,
    env: StageEnv | None,
    work: Callable[[_Context], dict[str, Any]],
    *,
    measure: bool,
    frames: Mapping[Month, pd.DataFrame] | None = None,
    finish: Callable[[_Context, dict[str, Any], CostReport | None], dict[str, Any]] | None = None,
    success_status: str = _RUN_RUNNING,
) -> dict[str, Any]:
    """Checks, the measured work, the stage record and the stage tags of one stage."""
    import mlflow

    env = env or StageEnv.build()
    client = _client(env)
    run = _get_run(client, run_id)
    tags = run.data.tags
    if tags.get(stage_tag(stage)) == COMPLETED:
        log.info("run %s: stage %s has already completed; nothing to do", run_id, stage)
        return read_record(run_id, stage)
    if tags.get(stage_tag("split")) != COMPLETED:
        raise StageError(
            f"run {run_id} was not created by a completed `mlops training split` "
            f"(stage states: {stage_states(tags)})"
        )
    missing = [s for s in REQUIRES[stage] if tags.get(stage_tag(s)) != COMPLETED]
    if missing:
        raise StageError(
            f"stage {stage} needs {', '.join(missing)} to have completed on run {run_id} "
            f"(stage states: {stage_states(tags)})"
        )
    if tags.get(_CONFIG_TAG) != config_hash(env.config):
        raise StageError(
            f"the training configuration differs from the one split recorded on run {run_id} "
            f"({_CONFIG_TAG} {tags.get(_CONFIG_TAG)} != {config_hash(env.config)})"
        )
    split = read_record(run_id, "split")
    ctx = _Context(
        env=env,
        client=client,
        run_id=run_id,
        experiment_id=run.info.experiment_id,
        split=split,
        plan=plan_batch(split["batch"], env.config),
        previous_state=tags.get(stage_tag(stage)),
        given_frames=frames,
    )
    mlflow.set_experiment(experiment_id=run.info.experiment_id)
    client.set_tag(run_id, stage_tag(stage), RUNNING)
    log.info("run %s: stage %s starts", run_id, stage)
    try:
        with _active(run_id, success_status=success_status):
            cost: CostReport | None = None
            if measure:
                with CostTracker(
                    energy=bool(split["energy"]),
                    country_iso_code=env.config.cost.country_iso_code,
                ) as tracker:
                    body = work(ctx)
                cost = tracker.report
                mlflow.log_metrics(cost.metrics(prefix=cost_prefix(stage)))
            else:
                body = work(ctx)
            record = {
                "stage": stage,
                "run_id": run_id,
                "batch": split["batch"],
                **body,
                "cost": None if cost is None else cost.to_dict(),
            }
            if finish is not None:
                record = finish(ctx, record, cost)
            text = _record_text(record)
            mlflow.log_text(text, record_path(stage))
    except BaseException as exc:
        client.set_tag(run_id, stage_tag(stage), FAILED)
        client.set_tag(
            run_id, f"{stage_tag(stage)}.error", f"{type(exc).__name__}: {exc}"[:_ERROR_LIMIT]
        )
        raise
    client.set_tag(run_id, stage_tag(stage), COMPLETED)
    if f"{stage_tag(stage)}.error" in tags:
        client.delete_tag(run_id, f"{stage_tag(stage)}.error")
    log.info("run %s: stage %s completed", run_id, stage)
    return dict(json.loads(text))


# --------------------------------------------------------------------------- split
def run_split(
    batch: str | Month,
    *,
    env: StageEnv | None = None,
    seed: int | None = None,
    energy: bool = True,
    run_tags: Mapping[str, str] | None = None,
    measure: bool = True,
) -> dict[str, Any]:
    """Plan batch t, check its data chain, create the parent run and store the plan in it.

    Raises:
        DataLineageError: a month's chain raw file -> validated batch -> feature table is
            broken (before MLflow is touched).
    """
    import mlflow

    from mlops_framework.training import tracking

    env = env or StageEnv.build()
    config = env.config
    seed = config.seed if seed is None else seed
    names = env.settings.base.mlflow
    tracker = (
        CostTracker(energy=energy, country_iso_code=config.cost.country_iso_code)
        if measure
        else None
    )
    run_id: str | None = None
    client: Any = None
    try:
        with tracker or nullcontext():
            plan = plan_batch(batch, config)
            # Before MLflow is touched: every month used must have an unbroken chain
            # raw file -> validated batch -> feature table.
            data_hashes = verify_data_chain(env.store, plan.months_used)
            experiment_id = tracking.configure(env.tracking_uri, names.experiment_name)
            client = _client(env)
            git = git_info()
            lock = lock_hash()
            cfg_sha = config_hash(config)
            source_sha = source_tree_hash()
            contract_version = _contract_version(
                env.store, plan.months_used, env.settings.contract.contract_version
            )
            # Resolved once, here: evaluate-challenger scores this version even if the
            # alias moves while the run is in progress. A registry error stops the run.
            champion = tracking.version_by_alias(names.registered_model_name, names.champion_alias)
            champion_version = None if champion is None else str(champion.version)
            lineage = {
                v: lineage_tags(
                    plan=plan,
                    variant=v,
                    seed=seed,
                    data_hashes=data_hashes,
                    contract_version=contract_version,
                    git=git,
                    lock=lock,
                    training_config_sha256=cfg_sha,
                    source_sha256=source_sha,
                )
                for v in VARIANTS
            }
            run_name = f"batch-{plan.batch}-seed{seed}"
            parent_tags = {
                **lineage[PRODUCTION_VARIANT],
                "role": "challenger",
                "champion_version": champion_version or "none",
                **dict(run_tags or {}),
                stage_tag("split"): RUNNING,
            }
            run = mlflow.start_run(run_name=run_name, tags=parent_tags)
            run_id = run.info.run_id
            _log_params(plan, config, seed)
            tracking.log_json(plan.to_dict(), "plan.json")
            tracking.log_json(config.model_dump(mode="json"), "config/training.json")
        cost = None if tracker is None else tracker.report
        if cost is not None:
            mlflow.log_metrics(cost.metrics(prefix=cost_prefix("split")))
        record = {
            "stage": "split",
            "run_id": run_id,
            "batch": str(plan.batch),
            "seed": seed,
            "run_name": run_name,
            "experiment_id": experiment_id,
            "months": [str(m) for m in plan.months_used],
            "train_window": [str(m) for m in plan.window],
            "validation_month": str(plan.validation_month),
            "plan": plan.to_dict(),
            "champion_version": champion_version,
            "energy": energy,
            "run_tags": dict(run_tags or {}),
            "lineage": lineage[PRODUCTION_VARIANT],
            "lineage_b": lineage["b"],
            "cost": None if cost is None else cost.to_dict(),
        }
        text = _record_text(record)
        mlflow.log_text(text, record_path("split"))
    except BaseException as exc:
        if run_id is not None:
            client.set_tag(run_id, stage_tag("split"), FAILED)
            client.set_tag(
                run_id, "stage.split.error", f"{type(exc).__name__}: {exc}"[:_ERROR_LIMIT]
            )
            mlflow.end_run(status=_RUN_FAILED)
        raise
    mlflow.end_run(status=_RUN_RUNNING)
    client.set_tag(run_id, stage_tag("split"), COMPLETED)
    log.info("run %s: split of batch %s completed (champion %s)", run_id, batch, champion_version)
    _log_run_url(experiment_id, run_id)
    return dict(json.loads(text))


def _log_params(plan: BatchPlan, config: TrainingConfig, seed: int) -> None:
    import mlflow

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


# --------------------------------------------------------------------------- baseline
def run_baseline(
    run_id: str,
    *,
    env: StageEnv | None = None,
    frames: Mapping[Month, pd.DataFrame] | None = None,
    measure: bool = True,
) -> dict[str, Any]:
    """Fit B0 on the window, evaluate it on month t, log metrics and artefacts to the run."""
    return _run_stage("baseline", run_id, env, _baseline_work, measure=measure, frames=frames)


def _baseline_work(ctx: _Context) -> dict[str, Any]:
    import mlflow

    from mlops_framework.training import tracking

    plan = ctx.plan
    result = fit_baseline(plan, ctx.frames(plan.months_used), ctx.env.config)
    mlflow.log_metrics(result.metrics.flat("b0_val_"))
    mlflow.log_metric("b0_pair_coverage_validation", result.coverage)
    tracking.log_frame(result.b0.to_frame(), "b0", "b0_table.parquet")
    tracking.log_json(
        {
            "global_median": result.b0.global_median,
            "n_pairs": len(result.b0.medians),
            "n_rows": result.b0.n_rows,
            "metrics": result.metrics.to_dict(),
        },
        "b0/b0_summary.json",
    )
    return {
        "b0_metrics": result.metrics.to_dict(),
        "b0_pair_coverage_validation": result.coverage,
    }


# --------------------------------------------------------------------------- fit
def run_fit(
    run_id: str,
    *,
    env: StageEnv | None = None,
    frames: Mapping[Month, pd.DataFrame] | None = None,
    measure: bool = True,
) -> dict[str, Any]:
    """Search and refit of variant (a) (parent run) and variant (b) (nested child run)."""
    return _run_stage("fit", run_id, env, _fit_work, measure=measure, frames=frames)


def _discard_partial_models(ctx: _Context, run_ids: Iterable[str]) -> None:
    """Delete the logged models that an earlier, failed ``fit`` attempt left on the runs."""
    for rid in run_ids:
        models = ctx.client.search_logged_models(
            experiment_ids=[ctx.experiment_id], filter_string=f"source_run_id = '{rid}'"
        )
        for model in models:
            log.info("run %s: deleting logged model %s of a failed fit", rid, model.model_id)
            ctx.client.delete_logged_model(model.model_id)


def _log_fitted(fitted: FittedVariant) -> None:
    """Parameters, inner MAE, search table and category states of a fitted variant."""
    import mlflow

    from mlops_framework.training import tracking

    best = fitted.search.best
    v = fitted.variant
    mlflow.log_params(
        {
            "variant": v,
            "num_trees": best.best_iteration,
            **{f"theta_{k}": val for k, val in best.theta.items()},
        }
    )
    mlflow.log_metric("inner_val_mae", best.inner_mae)
    mlflow.log_text(fitted.search.table().to_csv(index=False), f"search/search_{v}.csv")
    tracking.log_json(fitted.predictor.state.to_dict(), f"model_state/category_state_{v}.json")
    tracking.log_json(
        fitted.search.inner_state.to_dict(), f"model_state/category_state_{v}_inner.json"
    )


def _fit_one(ctx: _Context, frames: Mapping[Month, pd.DataFrame], variant: str) -> dict[str, Any]:
    from mlops_framework.training import tracking

    plan = ctx.plan
    fitted = fit_variant(plan, frames, ctx.env.config, ctx.seed, variant)  # type: ignore[arg-type]
    _log_fitted(fitted)
    logged = tracking.log_duration_model(
        fitted.predictor, frames[plan.validation_month], tags={"variant": variant}
    )
    best = fitted.search.best
    return {
        "model_uri": logged.model_uri,
        "model_id": logged.model_id,
        "booster_sha256": logged.booster_sha256,
        "model_size_bytes": logged.size_bytes,
        "n_trees": int(best.best_iteration),
        "theta": dict(best.theta),
        "inner_val_mae": float(best.inner_mae),
        "search": fitted.search.table().to_dict(orient="records"),
    }


def _fit_work(ctx: _Context) -> dict[str, Any]:
    import mlflow

    from mlops_framework.training import tracking

    plan = ctx.plan
    frames = ctx.frames(plan.months_used)
    child_id = _child_run_id(ctx.client, ctx.experiment_id, ctx.run_id)
    if ctx.previous_state is not None:  # an earlier attempt did not complete
        _discard_partial_models(ctx, [ctx.run_id, *([child_id] if child_id else [])])
    rows = {str(m): len(frames[m]) for m in plan.months_used}
    mlflow.log_metrics({f"rows_{m.replace('-', '_')}": float(n) for m, n in rows.items()})
    for m, frame in frames.items():
        tracking.log_dataset(
            frame,
            name=f"features-{m}",
            source=ctx.env.store.path("features", features_key(m)),
            context="validation" if m == plan.validation_month else "training",
        )
    variants = {PRODUCTION_VARIANT: _fit_one(ctx, frames, PRODUCTION_VARIANT)}
    child_tags = {**ctx.split["lineage_b"], "role": "comparison", **ctx.split["run_tags"]}
    with _active(
        child_id,
        nested=True,
        run_name=f"{ctx.split['run_name']}-variant-b",
        tags=child_tags,
    ) as child:
        variants["b"] = _fit_one(ctx, frames, "b")
    return {"rows": rows, "variant_b_run_id": child, "variants": variants}


# --------------------------------------------------------------------------- evaluate
def run_evaluate_challenger(
    run_id: str,
    *,
    env: StageEnv | None = None,
    frames: Mapping[Month, pd.DataFrame] | None = None,
    measure: bool = True,
) -> dict[str, Any]:
    """Score the fitted models and the champion (pinned at split) on month t; behaviour tests."""
    return _run_stage(
        "evaluate-challenger", run_id, env, _evaluate_work, measure=measure, frames=frames
    )


def load_run_predictor(model_uri: str, num_threads: int) -> DurationPredictor:
    """The :class:`DurationPredictor` of a logged ``DurationModel`` (``models:/m-...``)."""
    import mlflow.pyfunc

    inner = mlflow.pyfunc.load_model(model_uri).unwrap_python_model().predictor
    return DurationPredictor(
        booster=inner.booster, state=inner.state, spec=inner.spec, num_threads=num_threads
    )


def _log_evaluation(variant: str, metrics: Metrics, behaviour: BehaviourResult) -> None:
    """Month-t metrics, behaviour metrics and evaluation artefacts of one variant."""
    import mlflow

    from mlops_framework.training import tracking

    mlflow.log_metrics(metrics.flat("val_"))
    mlflow.log_metrics(
        {
            "behaviour_share_within_range": behaviour.share_within_range,
            "behaviour_min_prediction": behaviour.min_prediction,
            "behaviour_min_decile_step": behaviour.min_decile_step,
            "behaviour_passed": float(behaviour.passed),
        }
    )
    tracking.log_json(metrics.to_dict(), f"evaluation/metrics_{variant}.json")
    tracking.log_json(behaviour.to_dict(), f"evaluation/behaviour_{variant}.json")


def _evaluate_work(ctx: _Context) -> dict[str, Any]:
    import mlflow

    from mlops_framework.training import tracking

    config = ctx.env.config
    month = ctx.plan.validation_month
    validation = ctx.frames([month])[month]
    fit = ctx.record("fit")
    baseline = ctx.record("baseline")
    predictors = {
        v: load_run_predictor(fit["variants"][v]["model_uri"], config.num_threads) for v in VARIANTS
    }
    results = {v: evaluate_variant(p, validation, config) for v, p in predictors.items()}
    champion_metrics = None
    version = ctx.split["champion_version"]
    if version is not None:
        names = ctx.env.settings.base.mlflow
        champion = load_registered_model(names.registered_model_name, version)
        champion_metrics = evaluate_champion(champion, validation, config)
    unseen = predictors[PRODUCTION_VARIANT].state.unseen_counts(validation)

    metrics_a, behaviour_a = results[PRODUCTION_VARIANT]
    metrics_b, behaviour_b = results["b"]
    _log_evaluation(PRODUCTION_VARIANT, metrics_a, behaviour_a)
    if champion_metrics is not None:
        mlflow.log_metrics(champion_metrics.flat("champion_val_"))
        tracking.log_json(champion_metrics.to_dict(), "evaluation/champion_metrics.json")
    mlflow.log_metrics({"variant_b_val_mae": metrics_b.mae, "variant_b_val_rmse": metrics_b.rmse})
    tracking.log_json(
        {
            "unseen_categories_validation": unseen,
            "b0_pair_coverage_validation": baseline["b0_pair_coverage_validation"],
        },
        "evaluation/validation_coverage.json",
    )
    with _active(fit["variant_b_run_id"], nested=True):
        _log_evaluation("b", metrics_b, behaviour_b)
        mlflow.log_metrics(Metrics.from_dict(baseline["b0_metrics"]).flat("b0_val_"))
    return {
        "champion_version": version,
        "metrics": {v: m.to_dict() for v, (m, _) in results.items()},
        "behaviour": {v: b.to_dict() for v, (_, b) in results.items()},
        "champion_metrics": None if champion_metrics is None else champion_metrics.to_dict(),
        "unseen_categories_validation": unseen,
    }


# --------------------------------------------------------------------------- gate
def run_gate(run_id: str, *, env: StageEnv | None = None, measure: bool = True) -> dict[str, Any]:
    """Apply the gate of Eq. (8) to the stored evaluation results; log report and verdict."""
    return _run_stage("gate", run_id, env, _gate_work, measure=measure)


def behaviour_from_dict(data: Mapping[str, Any]) -> BehaviourResult:
    """Inverse of :meth:`BehaviourResult.to_dict` (every dataclass field is in the dict)."""
    values: dict[str, Any] = {}
    for f in fields(BehaviourResult):
        value = data[f.name]
        kind = str(f.type)
        if kind.startswith("tuple"):
            value = tuple(value)
        elif kind.startswith("list[tuple"):
            value = [tuple(item) for item in value]
        elif kind.startswith("list"):
            value = list(value)
        values[f.name] = value
    return BehaviourResult(**values)


def _gate_work(ctx: _Context) -> dict[str, Any]:
    import mlflow

    from mlops_framework.training import tracking

    evaluation = ctx.record("evaluate-challenger")
    baseline = ctx.record("baseline")
    champion = evaluation["champion_metrics"]
    gate = apply_gate(
        challenger=Metrics.from_dict(evaluation["metrics"][PRODUCTION_VARIANT]),
        behaviour=behaviour_from_dict(evaluation["behaviour"][PRODUCTION_VARIANT]),
        b0=Metrics.from_dict(baseline["b0_metrics"]),
        champion=None if champion is None else Metrics.from_dict(champion),
        config=ctx.env.config,
    )
    log.info("batch %s: gate %s", ctx.plan.batch, gate.verdict)
    mlflow.set_tag("gate_verdict", gate.verdict)
    mlflow.log_metric("gate_passed", float(gate.passed))
    tracking.log_json(gate.to_dict(), "gate/gate_report.json")
    return {"gate": gate.to_dict()}


# --------------------------------------------------------------------------- register
def run_register(
    run_id: str,
    *,
    env: StageEnv | None = None,
    register: bool = True,
    cost: CostReport | None = None,
) -> dict[str, Any]:
    """Register variant (a) as ``@challenger`` if the gate passed; end the run FINISHED.

    Returns the :class:`TrainingSummary` document of ``mlops training run``. ``cost`` is the
    single measurement of :func:`~mlops_framework.training.pipeline.train_batch`; without
    it, this stage measures itself and the totals are summed over the stage records.
    ``register=False`` never registers (``mlops training run --no-register``).
    """

    def work(ctx: _Context) -> dict[str, Any]:
        return _register_work(ctx, register)

    def finish(ctx: _Context, record: dict[str, Any], own: CostReport | None) -> dict[str, Any]:
        return _finish_register(ctx, record, own if cost is None else cost, cost is None)

    return _run_stage(
        "register",
        run_id,
        env,
        work,
        measure=cost is None,
        finish=finish,
        success_status=_RUN_FINISHED,
    )


def _register_work(ctx: _Context, register: bool) -> dict[str, Any]:
    import mlflow

    from mlops_framework.training import tracking

    gate = ctx.record("gate")["gate"]
    names = ctx.env.settings.base.mlflow
    registered = None
    if gate["passed"] and register:
        evaluation = ctx.record("evaluate-challenger")
        baseline = ctx.record("baseline")
        fit = ctx.record("fit")
        existing = ctx.client.search_model_versions(
            f"name = '{names.registered_model_name}' and run_id = '{ctx.run_id}'"
        )
        if existing:  # an earlier attempt registered it before failing
            version = str(min(int(v.version) for v in existing))
            ctx.client.set_registered_model_alias(
                names.registered_model_name, names.challenger_alias, version
            )
        else:
            version_tags = {
                **ctx.split["lineage"],
                "run_id": ctx.run_id,
                "val_mae": repr(float(evaluation["metrics"][PRODUCTION_VARIANT]["mae"])),
                "b0_val_mae": repr(float(baseline["b0_metrics"]["mae"])),
                "gate_verdict": gate["verdict"],
            }
            mv = tracking.register(
                fit["variants"][PRODUCTION_VARIANT]["model_uri"],
                names.registered_model_name,
                version_tags,
                alias=names.challenger_alias,
            )
            version = str(mv.version)
        registered = version
        mlflow.set_tag("registered_version", registered)
        log.info(
            "registered %s version %s as @%s",
            names.registered_model_name,
            registered,
            names.challenger_alias,
        )
    elif not gate["passed"]:
        mlflow.set_tag("rejection_reasons", " | ".join(gate["reasons"])[:_ERROR_LIMIT])
        log.info("challenger rejected: %s", gate["reasons"])
    return {"registered_version": registered}


def _total_cost(
    ctx: _Context, own: CostReport | None, per_stage: bool
) -> tuple[CostReport | None, dict[str, Any] | None]:
    """Cost totals of the run and the JSON of ``cost/cost_report.json``."""
    if not per_stage:
        return own, None if own is None else own.to_dict()
    reports: dict[str, CostReport] = {}
    unmeasured = []
    for stage in STAGES[:-1]:
        data = ctx.record(stage).get("cost")
        if data is None:
            unmeasured.append(stage)
        else:
            reports[stage] = CostReport(**data)
    if own is not None:
        reports["register"] = own
    totals = combine_reports(reports)
    document = {
        **totals.to_dict(),
        "stages": {name: r.to_dict() for name, r in reports.items()},
        "unmeasured_stages": unmeasured,
    }
    return totals, document


def _finish_register(
    ctx: _Context, record: dict[str, Any], own: CostReport | None, per_stage: bool
) -> dict[str, Any]:
    import mlflow

    from mlops_framework.training import tracking

    totals, cost_document = _total_cost(ctx, own, per_stage)
    if totals is not None:
        mlflow.log_metrics(totals.metrics())
        tracking.log_json(cost_document, "cost/cost_report.json")
    split = ctx.split
    baseline = ctx.record("baseline")
    fit = ctx.record("fit")
    evaluation = ctx.record("evaluate-challenger")
    gate = ctx.record("gate")["gate"]
    variants = fit["variants"]
    summary = TrainingSummary(
        batch=split["batch"],
        seed=int(split["seed"]),
        run_id=ctx.run_id,
        variant_b_run_id=fit["variant_b_run_id"],
        model_uri=variants[PRODUCTION_VARIANT]["model_uri"],
        variant_b_model_uri=variants["b"]["model_uri"],
        registered_version=record["registered_version"],
        gate=gate,
        metrics={
            "challenger": evaluation["metrics"][PRODUCTION_VARIANT],
            "variant_b": evaluation["metrics"]["b"],
            "b0": baseline["b0_metrics"],
            "champion": evaluation["champion_metrics"],
            "inner_val_mae": {v: variants[v]["inner_val_mae"] for v in VARIANTS},
            "behaviour": {v: evaluation["behaviour"][v] for v in VARIANTS},
            "b0_pair_coverage_validation": baseline["b0_pair_coverage_validation"],
            "unseen_categories_validation": evaluation["unseen_categories_validation"],
        },
        n_trees={v: variants[v]["n_trees"] for v in VARIANTS},
        theta={v: variants[v]["theta"] for v in VARIANTS},
        rows=fit["rows"],
        cost=cost_document or {},
        lineage=split["lineage"],
        booster_sha256={v: variants[v]["booster_sha256"] for v in VARIANTS},
        model_size_bytes={v: variants[v]["model_size_bytes"] for v in VARIANTS},
        champion_version=split["champion_version"],
        search={v: variants[v]["search"] for v in VARIANTS},
    )
    ctx.client.set_terminated(fit["variant_b_run_id"], _RUN_FINISHED)
    _log_run_url(ctx.experiment_id, ctx.run_id)
    return summary.to_dict()
