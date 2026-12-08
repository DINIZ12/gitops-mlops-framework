"""``mlops training ...`` commands."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(help="Train, evaluate and gate trip-duration models.", no_args_is_help=True)


def _emit(data: dict[str, object], output: Path | None) -> None:
    text = json.dumps(data, indent=2, ensure_ascii=False, default=str)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    typer.echo(text)


@app.command()
def run(
    batch: Annotated[str, typer.Option("--batch", help="Validation month t, YYYY-MM.")],
    seed: Annotated[int | None, typer.Option("--seed", help="Override the config seed.")] = None,
    no_register: Annotated[
        bool, typer.Option("--no-register", help="Never register, even if the gate passes.")
    ] = False,
    no_energy: Annotated[
        bool, typer.Option("--no-energy", help="Skip the CodeCarbon energy estimate.")
    ] = False,
    output: Annotated[
        Path | None, typer.Option("--output", help="Also write the summary JSON here.")
    ] = None,
) -> None:
    """Train batch t (window t-3..t-1), evaluate on t, apply the gate, log and register."""
    from mlops_framework.training.pipeline import train_batch

    summary = train_batch(batch, seed=seed, register=not no_register, energy=not no_energy)
    _emit(summary.to_dict(), output)


RunIdOption = Annotated[
    str, typer.Option("--run-id", help="Parent MLflow run created by `mlops training split`.")
]


def _stage(call: Callable[[], dict[str, object]]) -> None:
    """Run one stage; print its record, or ``error: ...`` and exit 1 on a stage refusal."""
    from mlops_framework.training.stages import StageError

    try:
        record = call()
    except StageError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    _emit(record, None)


@app.command()
def split(
    batch: Annotated[str, typer.Option("--batch", help="Validation month t, YYYY-MM.")],
    seed: Annotated[int | None, typer.Option("--seed", help="Override the config seed.")] = None,
    no_energy: Annotated[
        bool,
        typer.Option("--no-energy", help="Skip the CodeCarbon estimate in every stage of the run."),
    ] = False,
) -> None:
    """Stage 1: plan batch t, check its data, create the MLflow run (prints its run_id)."""
    from mlops_framework.training.stages import run_split

    _stage(lambda: run_split(batch, seed=seed, energy=not no_energy))


@app.command()
def baseline(run_id: RunIdOption) -> None:
    """Stage 2a: fit B0 on the window and evaluate it on month t."""
    from mlops_framework.training.stages import run_baseline

    _stage(lambda: run_baseline(run_id))


@app.command()
def fit(run_id: RunIdOption) -> None:
    """Stage 2b: search and refit variants (a) and (b); log the models."""
    from mlops_framework.training.stages import run_fit

    _stage(lambda: run_fit(run_id))


@app.command("evaluate-challenger")
def evaluate_challenger(run_id: RunIdOption) -> None:
    """Stage 3: score the models, the champion and B0 on month t; behaviour tests."""
    from mlops_framework.training.stages import run_evaluate_challenger

    _stage(lambda: run_evaluate_challenger(run_id))


@app.command()
def gate(run_id: RunIdOption) -> None:
    """Stage 4: apply the promotion gate to the stored evaluation; prints the gate report."""
    from mlops_framework.training.stages import run_gate

    _stage(lambda: run_gate(run_id)["gate"])  # type: ignore[no-any-return]


@app.command()
def register(run_id: RunIdOption) -> None:
    """Stage 5: register variant (a) as @challenger if the gate passed; finish the run."""
    from mlops_framework.training.stages import run_register

    _stage(lambda: run_register(run_id))


@app.command()
def abort(
    run_id: RunIdOption,
    reason: Annotated[
        str, typer.Option("--reason", help="Why the run is aborted (tag aborted_reason).")
    ] = "manual",
) -> None:
    """Mark an unfinished staged run (and its variant (b) run) FAILED; FINISHED runs stay."""
    from mlops_framework.training.stages import abort_run

    _stage(lambda: abort_run(run_id, reason=reason))


@app.command()
def decide(
    batch: Annotated[str, typer.Option("--batch", help="Batch t to decide on, YYYY-MM.")],
    as_of: Annotated[
        str | None,
        typer.Option("--as-of", help="Newest drift-report date, YYYY-MM-DD (default: today UTC)."),
    ] = None,
    trigger: Annotated[
        str, typer.Option("--trigger", help="What started the decision (recorded as given).")
    ] = "manual",
) -> None:
    """Retraining decision for batch t from the stored monitoring reports (trains nothing)."""
    from mlops_framework.common.months import Month
    from mlops_framework.monitoring.drift import parse_day
    from mlops_framework.training.decide import run_decision

    try:
        Month.parse(batch)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--batch") from exc
    if as_of is not None:
        try:
            parse_day(as_of)
        except ValueError as exc:
            raise typer.BadParameter(str(exc), param_hint="--as-of") from exc
    _emit(run_decision(batch, as_of=as_of, trigger=trigger), None)


@app.command("evaluate")
def evaluate_cmd(
    version: Annotated[str, typer.Option("--version", help="Registered model version.")],
    month: Annotated[str, typer.Option("--month", help="Month to score, YYYY-MM.")],
    output: Annotated[
        Path | None, typer.Option("--output", help="Also write the result JSON here.")
    ] = None,
) -> None:
    """Score a registered version and its B0 offline on a month's feature table."""
    from mlops_framework.common.mlflow_env import prepare_mlflow_client_env

    prepare_mlflow_client_env()
    import mlflow

    from mlops_framework.common.config import Settings
    from mlops_framework.common.storage import DataStore
    from mlops_framework.training.offline import evaluate_version

    settings = Settings()
    mlflow.set_tracking_uri(settings.base.mlflow.tracking_uri)
    result = evaluate_version(
        settings.base.mlflow.registered_model_name,
        version,
        month,
        store=DataStore.from_settings(settings.base.storage),
        config=settings.training,
    )
    _emit(result, output)
